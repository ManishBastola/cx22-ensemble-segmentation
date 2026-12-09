import re, json
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch
import segmentation_models_pytorch as smp
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
TEST = ROOT / "data" / "patches" / "test"
RUNS = ROOT / "runs" / "imagenet" / "run0"
OUT = ROOT / "results_uncertainty"; OUT.mkdir(exist_ok=True)
MODELS = [("Unet", "resnet34"), ("Unet", "densenet121"),
          ("UnetPlusPlus", "resnet34"), ("UnetPlusPlus", "densenet121")]
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(0)

def best_ckpt(folder):                      # lowest valid loss, ties -> later epoch
    best = None
    for p in folder.glob("*.pth"):
        m = re.search(r"valid_loss_([\d.]+)_epoch(\d+)\.pth", p.name)
        if m:
            key = (float(m.group(1)), -int(m.group(2)))
            if best is None or key < best[0]:
                best = (key, p)
    return best[1]

def load_model(arch, enc, path):
    model = getattr(smp, arch)(encoder_name=enc, encoder_weights=None, in_channels=3, classes=1)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        model = obj
    else:
        if "state_dict" in obj: obj = obj["state_dict"]
        model.load_state_dict({k.replace("module.", "", 1): v for k, v in obj.items()})
    return model.to(dev).eval()

def load_test(task):
    imgs = {int(re.match(r"a(\d+)", p.stem).group(1)): p for p in (TEST / "images").glob("a*.jpg")}
    masks = {}
    for p in (TEST / "masks").glob(f"*{task}*.jpg"):
        m = re.match(r"a(\d+)(?!\d)", p.stem)
        if m: masks[int(m.group(1))] = p
    ids = sorted(imgs)
    assert len(ids) == 100 and all(i in masks for i in ids), (len(ids), len(masks))
    X = np.stack([cv2.imread(str(imgs[i])) for i in ids])                       # BGR, like Ji
    Y = np.stack([cv2.imread(str(masks[i]), cv2.IMREAD_GRAYSCALE) > 100 for i in ids])
    return ids, X, Y

@torch.no_grad()
def predict(model, X, bs=4):
    out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).permute(0, 3, 1, 2).float().div(255).to(dev)
        out.append(torch.sigmoid(model(x)).squeeze(1).cpu().numpy().astype(np.float16))
    return np.concatenate(out)

def scores(pred, gt):
    tp = np.sum(pred & gt); fp = np.sum(pred & ~gt); fn = np.sum(~pred & gt); tn = np.sum(~pred & ~gt)
    return dict(dice=2 * tp / (2 * tp + fp + fn), sens=tp / (tp + fn), spec=tn / (tn + fp))

def dice_per_image(pred, gt):
    tp = (pred & gt).sum((1, 2)); s = pred.sum((1, 2)) + gt.sum((1, 2))
    return np.where(s == 0, 1.0, 2 * tp / np.maximum(s, 1))

def run(task):
    print(f"\n===== {task} =====")
    ids, X, Y = load_test(task)
    P, rows = [], []
    for arch, enc in MODELS:
        ck = best_ckpt(RUNS / task / f"{arch}_{enc}")
        p = predict(load_model(arch, enc, ck), X); P.append(p)
        s = scores(p > 0.5, Y)
        rows.append(dict(model=f"{arch}_{enc}", checkpoint=ck.name, **s))
        print(f"  {arch+'_'+enc:26s} {ck.name:28s} Dice {s['dice']:.4f}")
        torch.cuda.empty_cache()
    P = np.stack(P)
    mean = P.mean(0, dtype=np.float32); unc = P.std(0, dtype=np.float32); del P
    pred = mean > 0.5
    s = scores(pred, Y)
    rows.append(dict(model="ENSEMBLE", checkpoint="mean of 4", **s))
    print(f"  {'ENSEMBLE':26s} {'':28s} Dice {s['dice']:.4f}  Sens {s['sens']:.4f}  Spec {s['spec']:.4f}")

    # --- pixel level: does disagreement point at wrong pixels? ---
    err = pred != Y
    idx = rng.integers(0, err.size, 2_000_000)
    u_s, e_s = unc.ravel()[idx], err.ravel()[idx]
    auroc = roc_auc_score(e_s, u_s)
    order = np.argsort(-u_s); k = len(u_s) // 20
    err_top, err_rest = e_s[order[:k]].mean(), e_s[order[k:]].mean()

    # --- image level ---
    d_img = dice_per_image(pred, Y)
    u_img = unc.mean((1, 2))
    region = pred | Y
    u_cell = np.array([unc[i][region[i]].mean() if region[i].any() else 0.0 for i in range(len(ids))])
    rho_img, p_img = spearmanr(u_img, d_img)[:2]
    rho_cell, p_cell = spearmanr(u_cell, d_img)[:2]

    # --- referral: remove most uncertain images vs random vs best possible ---
    n, ref = len(ids), []
    for frac in [0, .1, .2, .3]:
        keep = n - int(round(frac * n))
        rand = [d_img[rng.choice(n, keep, replace=False)].mean() for _ in range(1000)]
        ref.append(dict(removed=frac, kept=keep,
                        dice_uncertainty=d_img[np.argsort(u_cell)[:keep]].mean(),
                        dice_random=np.mean(rand), random_lo=np.percentile(rand, 2.5),
                        random_hi=np.percentile(rand, 97.5),
                        dice_best_possible=np.sort(d_img)[::-1][:keep].mean()))

    summary = dict(task=task, ensemble_dice=float(s["dice"]), pixel_auroc=float(auroc),
                   error_rate_top5pct=float(err_top), error_rate_other95pct=float(err_rest),
                   spearman_image=float(rho_img), p_image=float(p_img),
                   spearman_cell=float(rho_cell), p_cell=float(p_cell),
                   mean_per_image_dice=float(d_img.mean()))
    pd.DataFrame(rows).to_csv(OUT / f"{task}_dice.csv", index=False)
    pd.DataFrame(ref).to_csv(OUT / f"{task}_referral.csv", index=False)
    pd.DataFrame(dict(image=[f"a{i}" for i in ids], dice=d_img, unc_image=u_img,
                      unc_cell=u_cell)).to_csv(OUT / f"{task}_per_image.csv", index=False)
    json.dump(summary, open(OUT / f"{task}_summary.json", "w"), indent=2)

    print(f"\n  Pixel AUROC (uncertainty -> error): {auroc:.3f}")
    print(f"  Error rate, top 5% most uncertain pixels: {100*err_top:.2f}%   other 95%: {100*err_rest:.3f}%")
    print(f"  Spearman (image uncertainty vs Dice): whole image {rho_img:.2f} (p={p_img:.1e}), "
          f"cell region {rho_cell:.2f} (p={p_cell:.1e})")
    print("  Referral (mean per-image Dice of the images kept):")
    for r in ref:
        print(f"    remove {int(100*r['removed']):2d}%: uncertainty {r['dice_uncertainty']:.4f} | "
              f"random {r['dice_random']:.4f} [{r['random_lo']:.4f}-{r['random_hi']:.4f}] | "
              f"best possible {r['dice_best_possible']:.4f}")

    # --- figure 1: example maps ---
    o = np.argsort(u_cell)
    picks = [("most uncertain", o[-1]), ("middle", o[len(o) // 2]), ("least uncertain", o[0])]
    vmax = float(np.percentile(unc, 99.9))
    fig, ax = plt.subplots(3, 5, figsize=(17, 10.5))
    for r, (label, i) in enumerate(picks):
        panels = [(cv2.cvtColor(X[i], cv2.COLOR_BGR2RGB), f"a{ids[i]} ({label})\nDice {d_img[i]:.3f}", None, None),
                  (Y[i], "Ground truth", "gray", 1), (pred[i], "Ensemble prediction", "gray", 1),
                  (unc[i], "Uncertainty (model disagreement)", "magma", vmax),
                  (err[i], "Wrong pixels (red)", "Reds", 1)]
        for c, (im, title, cmap, vm) in enumerate(panels):
            h = ax[r, c].imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=vm)
            ax[r, c].set_title(title, fontsize=10); ax[r, c].axis("off")
            if c == 3: fig.colorbar(h, ax=ax[r, c], fraction=0.046, pad=0.02)
    fig.suptitle(f"{task}: uncertainty maps", fontsize=13); fig.tight_layout()
    fig.savefig(OUT / f"{task}_fig1_maps.png", dpi=150); plt.close(fig)

    # --- figure 2: uncertainty vs Dice ---
    fig, a = plt.subplots(figsize=(6, 4.5))
    a.scatter(u_cell, d_img, s=20, color="#2a6fdb", edgecolor="white", linewidth=0.5)
    a.set_xlabel("Image uncertainty (mean over cell region)"); a.set_ylabel("Dice of that image")
    a.set_title(f"{task}: Spearman rho = {rho_cell:.2f}"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / f"{task}_fig2_scatter.png", dpi=150); plt.close(fig)

    # --- figure 3: referral curve ---
    x = [100 * r["removed"] for r in ref]
    fig, a = plt.subplots(figsize=(6, 4.5))
    a.fill_between(x, [r["random_lo"] for r in ref], [r["random_hi"] for r in ref],
                   color="#8a8a8a", alpha=.2, label="Random, 95% range")
    a.plot(x, [r["dice_random"] for r in ref], "-o", color="#8a8a8a", lw=2, label="Remove random images")
    a.plot(x, [r["dice_uncertainty"] for r in ref], "-o", color="#2a6fdb", lw=2, label="Remove most uncertain")
    a.plot(x, [r["dice_best_possible"] for r in ref], "--", color="#555555", lw=1.5, label="Best possible")
    a.set_xlabel("% of test images sent to a human"); a.set_ylabel("Mean Dice of images kept")
    a.set_title(f"{task}: referral test"); a.grid(alpha=.3); a.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / f"{task}_fig3_referral.png", dpi=150); plt.close(fig)

for task in ["nuc_ins", "cyto_ins"]:
    run(task)
print("\nDONE - results in", OUT)
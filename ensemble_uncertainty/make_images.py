import glob, h5py, numpy as np, cv2
from pathlib import Path
from PIL import Image

DATA = Path(r"C:\Users\manis\Desktop\USD Fall 2026\CSC 557 (Data Analysis)\Project_v2\data")
SRC = DATA / "CCEDD_png"

def matlab_strings(path):
    """Read the image names stored in ImageDataNames.mat (a MATLAB string array)."""
    with h5py.File(path, "r") as f:
        for ref in f["#subsystem#/MCOS"][0]:
            v = np.array(f[ref]).ravel()
            if v.dtype == np.uint64 and v.size > 4 and v[0] == 1:
                nd = int(v[1]); n = int(np.prod(v[2:2 + nd]))
                lens = v[2 + nd:2 + nd + n].astype(int)
                chars = v[2 + nd + n:].view(np.uint16)
                cuts = np.concatenate([[0], np.cumsum(lens)])
                return ["".join(map(chr, chars[a:b])) for a, b in zip(cuts[:-1], cuts[1:])]

def make_split(split_folder, out_folder):
    """Python version of ImageDataGenerator.m + Ji's my_save_images.py."""
    g = DATA / "Cx22-main" / split_folder / "generator"
    names = matlab_strings(g / "ImageDataNames.mat")
    with h5py.File(g / "ROIs_W_H.mat", "r") as f: wh = np.array(f["ROIs_W_H"]).T.astype(int)
    with h5py.File(g / "ROIs_x_y.mat", "r") as f: xy = np.array(f["ROIs_x_y"]).T.astype(int)
    files = {Path(p).stem: p for p in glob.glob(str(SRC / "**" / "*.png"), recursive=True)}
    missing = [n for n in names if n not in files]
    assert not missing, f"{len(missing)} source images missing, e.g. {missing[:3]}"
    S, mround = 512, lambda v: int(np.floor(v + 0.5))
    for i, name in enumerate(names):
        img = np.array(Image.open(files[name]).convert("RGB"))
        R, C = img.shape[:2]
        (W, H), (x, y) = wh[i], xy[i]
        im = img[y:min(y + H, R), x:min(x + W, C)]
        r, c = im.shape[:2]
        if H >= S or W >= S:
            if H >= W: r, c = S, mround(S / H * c)
            else:      r, c = mround(S / W * r), S
            im = np.array(Image.fromarray(im).resize((c, r), Image.BICUBIC))
        canvas = np.full((S, S, 3), 255, np.uint8)
        canvas[:r, :c] = im
        cv2.imwrite(str(DATA / "patches" / out_folder / "images" / f"a{i}.jpg"),
                    cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    print(split_folder, "->", len(names), "images")

make_split("Cx22-Multi-Train", "training")   # expect 400
make_split("Cx22-Multi-Test", "test")        # expect 100
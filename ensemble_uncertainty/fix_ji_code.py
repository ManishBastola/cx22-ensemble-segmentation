from pathlib import Path

C = Path("cervical_cell_sem_seg")
L = C / "libs/neuralNetworks/semanticSegmentation"
NEW_DATA = "C:/Users/manis/Desktop/USD Fall 2026/CSC 557 (Data Analysis)/Project_v2/data/patches"

def patch(path, old, new):
    b = path.read_bytes()
    if old.encode() in b:
        path.write_bytes(b.replace(old.encode(), new.encode()))
        print("changed:", path)
    else:
        print("already ok:", path)

# 1) split files -> our data folder
for f in (C / "datafiles").rglob("*.csv"):
    patch(f, "/disk_data/data/carvical/Cx22/patches", NEW_DATA)
# 2) cupy not needed
patch(L / "metrics/metrics_numpy.py", "\nimport cupy as cp", "\n# import cupy as cp")
patch(L / "my_predict_helper.py", "\nimport cupy as cp", "\n# import cupy as cp")
# 3) Windows: no worker processes in the evaluation helper
patch(L / "dataset/my_dataset.py", "batch_size=32, num_workers=8", "batch_size=32, num_workers=0")

# checks
print("\nCHECK csv:", (C / "datafiles/nuc_ins/train.csv").read_text().splitlines()[1][:110])
for f in [L / "metrics/metrics_numpy.py", L / "my_predict_helper.py"]:
    print("CHECK cupy:", [l for l in f.read_text(errors="ignore").splitlines() if "import cupy" in l])
print("CHECK workers:", [l for l in (L / "dataset/my_dataset.py").read_text(errors="ignore").splitlines() if "def get_dataset" in l])
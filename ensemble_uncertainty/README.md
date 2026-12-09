# Replication and Ensemble Uncertainty Analysis

Author: Manish Bastola

We re-train the four-model ensemble of Ji et al. with their own code, then test
whether disagreement among the four models shows where the ensemble is wrong.
Pixel uncertainty is the standard deviation of the four models' probabilities.

## Main results (100 test images)

| | Cytoplasm | Nucleus |
|---|---|---|
| Ensemble Dice (ours) | 0.9539 | 0.8059 |
| Ensemble Dice (Ji et al.) | 0.9535 | 0.7863 |
| Pixel AUROC, uncertainty vs. error | 0.957 | 0.992 |
| Spearman ρ, image uncertainty vs. Dice | −0.57 | −0.59 |
| Mean Dice after referring 20% most uncertain images | 0.9505 → 0.9564 | 0.7947 → 0.8123 |

Random referral of 20% gives no gain (0.9505 and 0.7948).

## Environment

- Windows 11, NVIDIA RTX 5060 Laptop GPU (8 GB)
- Python 3.11 (conda env), see `requirements.txt`
- Install PyTorch with CUDA for your GPU from pytorch.org first, then:
  `pip install -r requirements.txt`

## Steps

### 1. Get Ji's code and the data
    git clone https://github.com/linchundan88/cervical_cell_sem_seg
Download Cx22 (Cx22-Multi train/test folders, including the `generator` folders)
and the CCEDD source images (PNG).

### 2. Build the 512×512 images (replaces Ji's MATLAB step)
Ji's repo uses a MATLAB script to crop the source images. `make_images.py` does the
same in Python, reading `ImageDataNames.mat`, `ROIs_W_H.mat` and `ROIs_x_y.mat`.
Edit `DATA` at the top of the file, then:

    python make_images.py

Masks are made with Ji's `my_save_labels.py` (edit its paths first).

### 3. Patch Ji's code for Windows
`fix_ji_code.py` changes the data path in Ji's CSV files, comments out the `cupy`
import (not needed) and sets `num_workers=0` in the dataset file.
Edit `NEW_DATA` at the top, then run it from the folder that contains
`cervical_cell_sem_seg/`:

    python fix_ji_code.py

### 4. Train the 8 models
    train_v2.bat > train_v2_log.txt 2>&1
Trains 4 nucleus models (pos_weight 8) and 4 cytoplasm models (pos_weight 1) with
Ji's `my_train.py`: 18 epochs, ImageNet weights, batch size 8 (Ji used 64; 8 fits
in 8 GB). Finished models are skipped if you rerun it.

Note: the DenseNet-121 ImageNet weights URL used by segmentation-models-pytorch
0.3.3 is dead. Download `densenet121-a639ec97.pth` from download.pytorch.org and
save it as `densenet121-fbdb23505.pth` in `%USERPROFILE%\.cache\torch\hub\checkpoints\`.

### 5. Run the uncertainty test
    python uncertainty_test.py
For each model it loads the checkpoint with the lowest validation loss (later
epoch on ties), scores all models and the ensemble, and runs the uncertainty
analysis. Output goes to `results_uncertainty/`:

- `*_dice.csv`: Dice, sensitivity, specificity per model and ensemble
- `*_summary.json`: AUROC, error rates, Spearman correlations
- `*_per_image.csv`: Dice and uncertainty per test image
- `*_referral.csv`: referral analysis (uncertainty vs. random vs. oracle)
- `*_fig1_maps.png`, `*_fig2_scatter.png`, `*_fig3_referral.png`: figures

The results used in the report are in `results/`.

## Differences from Ji et al.
- Batch size 8 instead of 64, one training run per model
- Python image generator instead of MATLAB
- Small Windows fixes (no cupy, `num_workers=0`)
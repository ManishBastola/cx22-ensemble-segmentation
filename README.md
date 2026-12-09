# Automated Cervical Cell Segmentation Using Deep Ensemble Learning: Model Improvement

CSC 557 (Data Analysis), University of South Dakota, Fall 2026

Team: Anton Fomin, Alex Parkinson, Tiance Yang, Manish Bastola

## About

This project replicates and extends Ji et al. (2023), *Automated cervical cell
segmentation using deep ensemble learning* (BMC Medical Imaging 23:137). Their
ensemble averages four models (U-Net and U-Net++ with ResNet-34 and DenseNet-121
encoders) to segment the cytoplasm and the nucleus of cervical cells in the
Cx22-Multi dataset (400 training and 100 test images, 512×512).

We first reproduced their setup, then ran four experiments: image size, loss
functions, ensemble size, and ensemble uncertainty.

- Original paper: [Ji et al., 2023](LINK)
- Original code: https://github.com/linchundan88/cervical_cell_sem_seg
- Dataset: [Cx22](LINK) (not included in this repo)

## Experiments

| Folder | Experiment | Author |
|---|---|---|
| [`image_size_and_loss/`](image_size_and_loss/) | Training at 256×256, and combined loss functions for the nucleus | Anton Fomin |
| [`ensemble_size/`](ensemble_size/) | Ensembles of 2 to 7 models | Tiance Yang |
| [`ensemble_uncertainty/`](ensemble_uncertainty/) | Replication at 512×512, and model disagreement as an uncertainty signal | Manish Bastola |

Each folder has its own README with setup, run steps, and results.

## Main results (100 test images)

| | Nucleus Dice | Cytoplasm Dice |
|---|---|---|
| Ji et al. ensemble | 0.7863 | 0.9535 |
| Our replication (512×512) | 0.8059 | 0.9539 |
| Image size 256×256 (ensemble) | 0.6559 | 0.9337 |
| Combined loss functions (ensemble) | 0.8234 | – |
| Best ensemble size (2 models nucleus, 3–4 models cytoplasm) | 0.7933 | 0.9348 |

- **Image size:** halving the resolution lowered every score, because nuclei cover
  less than 1% of the pixels and shrink further.
- **Loss functions:** mixing Focal Tversky, Dice, and BCE losses raised nucleus
  Dice to 0.8234, with lower sensitivity.
- **Ensemble size:** adding models beyond two to four did not improve Dice.
- **Uncertainty:** disagreement among the four models finds wrong pixels with an
  AUROC of 0.99 (nucleus) and 0.96 (cytoplasm). Sending the 20% most uncertain
  images to a human raises the nucleus Dice of the rest from 0.795 to 0.812.

Results from different folders come from separate training runs, so small
differences between them are expected.

## Data

The Cx22 images are not included. Download them from the link above and follow
the steps in each folder's README.

## Note

This work was done for study and research purposes in class.

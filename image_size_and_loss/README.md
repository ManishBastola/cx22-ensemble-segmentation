\# Image Size and Loss Function Experiments



Author: Anton Fomin



The initial goal of this project was to recreate the work of Ji et al. on the Cx22

dataset, then test whether the image size and the loss function change the results.

To keep the repository small, we removed all folders that contain the Cx22 dataset.

You can find the dataset and installation instructions here: \[Cx22 Dataset](LINK)



The main paper and the original code repository that our work is based on:

\- \[Automated cervical cell segmentation using deep ensemble learning](LINK)

\- \[Cervical cell segmentation: original code](https://github.com/linchundan88/cervical\_cell\_sem\_seg)



This work was done for study and research purposes in class.



\## Setup



\- Training split: 360 images for training, 40 for validation during training,

&#x20; 100 held-out test images for the final evaluation.

\- Models: U-Net and U-Net++ with ResNet-34 and DenseNet-121 encoders

&#x20; (the four models in Ji et al.'s ensemble).

\- 20 epochs. Batch size 32 at 256×256 and 1 at 512×512 (limited GPU memory).

\- Metrics: Dice, sensitivity, specificity (also accuracy, precision and IoU).

\- Ensemble results include 95% bootstrap confidence intervals.



\## Experiment 1: Image size (256×256)



`counting\_pixels.ipynb` counts how many pixels belong to each class across the 500

Cx22-Multi images: nucleus 0.795%, cytoplasm 21.952%, background 77.253%.

Because nuclei are so small, halving the image size halves the few pixels they cover.



Results at 256×256 (100 test images):



| Model | Nucleus Dice | Cytoplasm Dice |

|---|---|---|

| U-Net / ResNet34 | 0.6323 | 0.9288 |

| U-Net / DenseNet121 | 0.6635 | 0.9288 |

| U-Net++ / ResNet34 | 0.6390 | 0.9289 |

| U-Net++ / DenseNet121 | 0.6379 | 0.9317 |

| Ensemble | 0.6559 | 0.9337 |



All scores were lower than Ji et al.'s at 512×512, so we kept 512×512 for the other

experiments.



\## Experiment 2: Loss functions (nucleus, 512×512)



Each model was trained with a different loss, chosen from Rasheed et al. (2023) and Ma (2020):



| Model | Loss function | Dice | Sensitivity | Specificity |

|---|---|---|---|---|

| U-Net / ResNet34 | Focal Tversky | 0.8077 | 0.8558 | 0.9979 |

| U-Net / DenseNet121 | Focal Tversky + Dice + BCE | 0.8124 | 0.8574 | 0.9980 |

| U-Net++ / ResNet34 | Focal Tversky + Dice + BCE | 0.8107 | 0.8542 | 0.9980 |

| U-Net++ / DenseNet121 | Dice + BCE | 0.8212 | 0.8364 | 0.9984 |

| Ensemble | (mixed) | 0.8234 | 0.8567 | 0.9982 |



The ensemble Dice (0.8234) is higher than Ji et al.'s (0.7863), but sensitivity is lower.



\## Folder structure



&#x20;   cervical\_cell\_sem\_seg-master/

&#x20;   ├── datafiles/

&#x20;   ├── dataProcess/

&#x20;   ├── libs/

&#x20;   ├── test\_images/

&#x20;   ├── .gitignore

&#x20;   ├── counting\_pixels.ipynb

&#x20;   ├── my\_compute\_metrics.sh

&#x20;   ├── my\_compute\_metrics\_basemodel.py

&#x20;   ├── my\_compute\_metrics\_ensemble\_model.py

&#x20;   ├── my\_predict.\_one\_file.py

&#x20;   ├── my\_train2.ipynb

&#x20;   └── project\_folder\_guide.txt

&#x20;   requirements.txt



Most files come from the main paper's code without a detailed explanation of their

purpose, so I describe only the files we created or modified.



\## Files we created or modified



\*\*requirements.txt\*\*

All the packages you need to install before running any code.



\*\*counting\_pixels.ipynb\*\*

A Jupyter notebook that goes through the Cx22 images and counts how many pixels

belong to the nucleus and the cytoplasm. We created it for our research.



\*\*my\_train2.ipynb\*\*

A modified version of the original training script (originally a .py file). We turned

it into a Jupyter notebook so it can hold the needed environment without activating it

with conda commands each time. Use it to train a single model and change its

hyperparameters, including the loss function.



\*\*my\_compute\_metrics\_ensemble\_model.py\*\*

Combines four trained models into an ensemble and evaluates it on the 100 held-out

test images. We also used it to evaluate single trained models.


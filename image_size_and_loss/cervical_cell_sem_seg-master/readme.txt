Automated cervical cell segmentation using deep ensemble: Model Improvement
In this file you will find a detailed guide to what each folder contains in this project.

The initial goal of this project was to recreate the work of Ji et al., based on
Cx-22 Dataset. For the purpose of showing the code and the results of our work
it was decided to remove all the folders related to Cx-22 Dataset, but you can find it
and detailed instructions on how to install it using the following link:
Cx22 Dataset
The main paper and the original code Repo based on which we did our work can be found by these links:
Automated cervical cell segmentation using deep ensemble learning
Cervical cell segmentation - Original code
This work was done only for study and research purposes in class.


cervical_cell_sem_seg-master
	datafiles
	dataProcess
	libs
	test_images
	.gitignore
	counting_pixels.ipynb
	my_compute_metrics.sh
	my_compute_metrics_basemodel.py
	my_compute_metrics_ensemble_model.py
my_predict._one_file.py
	my_train2.ipynb
	project_folder_guide.txt
requirements.txt

Due to most of the files coming from the main paper's work without a detailed explanation
of what each of them are needed for, I will mentioned only the files that we have worked it or modified during our work.

requiremnts.txt
Contains all the packages you will need to install prior to working with any code files.

counting_pixels.ipynb
Is a Jupyter Notebook file with a program that runs through Cx22 dataset images and counts the number of pixels covered by the Nucleus or the Cytoplasm, which we created for
our research.

my_train2.ipynb
Is a modified training file (which originally was a .py file) We turned it into a Jupyter because it can hold the needed environment without manually activating it with conda commands. With this file you can train a single model and change its hyperparameters.

my_compute_metrics_ensemble_model.py
Using this file we were able to train model ensembles of 4 previously trained models. In this file we were also able to validate a single model trained prior to that on a held out test set of 100 samples from Cx22 Dataset.
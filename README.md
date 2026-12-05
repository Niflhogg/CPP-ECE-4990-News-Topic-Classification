**Project Description:**\
This project explores the use of deep learning for classifying historical newspaper articles by topic. It investigates whether models trained on newspaper articles from history can accurately clasify articles and how training on different datasets affects classification performance.\
The project focuses on four topics: crime, labor movement, politics, and education.
Each topic is treated as a binary classification task, predicting whether an article belongs to that topic.\
Note: The project uses keyword-generated labels for some datasets. These labels are automatically assigned based on the presence of predefined topic-related words and are not manually verified ground-truth labels.

**Methodology:**\
The project follows these main steps:\
Data Collection: Obtain historical newspaper articles.\
Data Preparation: Filter and prepare article text and topic labels.\
Dataset Splitting: Divide the data into training, validation, and testing sets.\
Model Training: Train independent transformer-based binary classification models using LinkTransformer.\
Evaluation: Evaluate model performance using accuracy, precision, recall, and F1 score.\
Comparison: Compare the results obtained from the two historical datasets.

**Code Structure:** \
The repository contains the following main components:\
auto_label_dataset.py – Generates topic labels for the dataset. This is set to pick from 10000 random articles in the dataset.\
create_topic_datasets.py – Creates topic-specific training, validation, and testing datasets.\
train_topics.py – Trains the classification models. Code is based on the original code from the Newswire paper: https://github.com/dell-research-harvard/newswire?utm_source=chatgpt.com\
eval_models.py – Evaluates trained classification models. This is also based on the original code in the Newswire paper.\
Predict_topics.py – Applies trained models to other datasets. It is currently programmed to test using the faro_1942_filtered dataset.

**Required Python packages:**\
linktransformer==0.1.18\
pandas\
numpy\
scikit-learn\
iterative-stratification

**Running the Project:**\
Run the scripts in the following general order:\
Prepare the datasets. Datasets used during testing can be found in the "Datasets" folder.\
Run the appropriate labeling scripts. Note: faro_1942_auto_labeled_1000.csv and newswire_1929_education_auto.csv are already prelabelled with education, crime, labor movement, and politics.\
Generate the topic-specific training, validation, and testing datasets.\
Run the training scripts for each dataset.\
Run the evaluation scripts and prediction script.\
Compare the resulting classification metrics.

**Results:**\
Model performance is evaluated using:\
Accuracy\
Precision\
Recall\
F1 Score

**Datasets used:**\
https://huggingface.co/datasets/dell-research-harvard/newswire -- Used Only year 1929 during testing\
https://huggingface.co/datasets/dell-research-harvard/AmericanStories -- Used only year 1942 during testing\
https://huggingface.co/datasets/niflhogg/News_Topic_Classification/tree/main -- All datasets and models created during experimentation.

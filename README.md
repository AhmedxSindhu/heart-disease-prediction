# Heart Disease Risk Prediction

## Problem

This educational project predicts the `heart_disease` label from patient
information. It provides an interactive Streamlit interface and compares
model performance using the held-out test data and five additional
stratified train/validation/test splits. Predictions are not a diagnosis.

## Dataset

The original, unmodified dataset is **Heart Disease Prediction Dataset 2026**
by Mohan Krishna Thalla:

<https://www.kaggle.com/datasets/mohankrishnathalla/heart-disease-prediction-dataset-2026>

It contains 100,000 rows, 25 input features, and the binary `heart_disease`
target.

## Features

The inputs cover age, sex, BMI, region and income, smoking and alcohol use,
physical activity, diet, sleep and stress, diabetes, hypertension, family and
previous heart-event history, resting blood pressure, cholesterol, fasting
blood sugar, maximum heart rate, resting ECG, exercise angina, ST depression
and slope, average resting heart rate, and HRV score.

## Preprocessing

The training pipeline prepares the dataset as follows:

1. Standardize text values by trimming whitespace and lower-casing; treat
   empty strings and common placeholders (`?`, `N/A`, `unknown`, etc.) as
   missing, and remove rows with a missing target.
2. Remove duplicate records and identifier-like columns.
3. Mark out-of-range numeric values and impossible systolic/diastolic
   combinations as missing.
4. Ordinal-map recognized ordered categories, including activity, smoking,
   income, alcohol, and ST-slope values.
5. Add risk features when their source columns are available: heart-rate
   reserve, ST burden, autonomic stress, age interactions, pressure measures,
   lipid ratios, and risk-factor count.
6. Split data into stratified 70% training, 15% validation, and 15% test
   partitions.
7. Fit preprocessing on the training partition only: median imputation,
   IQR-based numeric outlier capping, standard scaling, most-frequent
   categorical imputation, and one-hot encoding.

At inference, the app standardizes the patient's text, applies the same
data-derived ordinal mappings and risk-feature engineering, then passes the
row through the saved fitted preprocessor. Sidebar numeric bounds and
categories are taken from the original CSV.

## Models and selection

The initial model search used stratified 5-fold cross-validation with
`RandomizedSearchCV`. A separate tuning stage applied Optuna's TPE sampler
with 5-fold CV to Logistic Regression, XGBoost, and LightGBM. The neural
network's architecture and learning settings were selected using the
validation set; it was trained epoch-by-epoch with early stopping based on
validation log loss.

Feature selection combined SHAP importance, mutual information, and absolute
Logistic Regression weights. Candidate top-k sets were compared on validation
F1, retaining the smallest set within 0.002 of the best observed score. The
Optuna model bundle contains 24 selected features. Its deployed prediction is
the mean of the three saved models' positive-class probabilities, compared
against the saved ensemble threshold.

## Results

### Original model test results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| SVM (RBF) | 0.7689 | 0.7194 | 0.8173 | 0.7652 | 0.8560 |
| Logistic Regression | 0.7618 | 0.7012 | 0.8419 | 0.7651 | 0.8578 |
| Neural Network | 0.7656 | 0.7112 | 0.8271 | 0.7648 | 0.8562 |
| Ensemble (top 3) | 0.7607 | 0.6992 | 0.8436 | 0.7647 | 0.8574 |
| XGBoost | 0.7571 | 0.6911 | 0.8553 | 0.7645 | 0.8563 |
| LightGBM | 0.7585 | 0.6945 | 0.8495 | 0.7642 | 0.8559 |
| Random Forest | 0.7527 | 0.6927 | 0.8330 | 0.7564 | 0.8460 |

### Selected-features Optuna test results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Optuna) | 0.7616 | 0.7001 | 0.8443 | 0.7655 | 0.8559 |
| LightGBM (Optuna) | 0.7671 | 0.7152 | 0.8220 | 0.7649 | 0.8541 |
| Ensemble (Optuna) | 0.7586 | 0.6938 | 0.8521 | 0.7649 | 0.8555 |
| XGBoost (Optuna) | 0.7680 | 0.7200 | 0.8125 | 0.7635 | 0.8548 |

### Five-run evaluation

Run `evaluate_5_runs.py` to generate `five_runs_results.csv`, the five-run
mean ± standard deviation for each metric, and `figures/five_runs.png`.
Each run uses a new stratified 70/15/15 split with seeds 0 through 4; the
ensemble threshold is selected on that run's validation partition.

| Metric | Mean ± standard deviation |
|---|---:|
| Accuracy | 0.7585 ± 0.0029 |
| Precision | 0.7008 ± 0.0058 |
| Recall | 0.8309 ± 0.0075 |
| F1 | 0.7603 ± 0.0016 |
| ROC-AUC | 0.8508 ± 0.0024 |

## Run locally

Use the project's Python 3.12 virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To run the additional five-split evaluation:

```powershell
.\.venv\Scripts\python.exe evaluate_5_runs.py
```

## Live app

Live link: **(https://heart-risk-prediction-ahmed-sindhu.streamlit.app/)**

> **Disclaimer:** Educational project, not medical advice.

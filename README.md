# Loan Approval Prediction

This project builds a machine learning model to predict whether a loan application will be approved based on various applicant features.

## Overview

Loan approval prediction is a binary classification problem where the goal is to predict whether a loan application will be approved or rejected. This project focuses on handling missing values, encoding categorical features, and evaluating model performance on imbalanced data with a focus on precision, recall, and F1-score.

## Features

- Data exploration and visualization
- Handling missing values
- Encoding categorical features
- Training classification models (Logistic Regression and Decision Tree)
- Evaluating model performance with focus on precision, recall, and F1-score
- Addressing class imbalance using SMOTE (Synthetic Minority Over-sampling Technique)
- Comparing model performance

## Requirements

- Python 3.6+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- imbalanced-learn (for SMOTE)

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

## Usage

Run the main script:

```bash
python loan_approval_prediction.py
```

The script will:
1. Download the Loan Approval Prediction dataset if not already present
2. Perform exploratory data analysis
3. Preprocess the data (handle missing values and encode categorical features)
4. Train and evaluate multiple models:
   - Logistic Regression without SMOTE
   - Logistic Regression with SMOTE
   - Decision Tree without SMOTE
   - Decision Tree with SMOTE
5. Compare model performance and identify the best model

## Dataset

The dataset contains information about loan applicants, including:
- Personal information (age, gender, marital status)
- Financial information (income, loan amount, credit score)
- Other relevant features (education, employment status, etc.)
- Target variable: loan_status (approved or rejected)

## Output

All visualizations will be saved to the `plots` directory, including:
- Data distributions
- Confusion matrices
- ROC curves
- Precision-Recall curves
- Model comparison charts

## Methodology

1. **Data Preprocessing**:
   - Handle missing values using median imputation for numerical features and most frequent value imputation for categorical features
   - Encode categorical features using one-hot encoding
   - Scale numerical features using StandardScaler

2. **Model Training**:
   - Train Logistic Regression and Decision Tree classifiers
   - Use GridSearchCV for hyperparameter tuning

3. **Handling Class Imbalance**:
   - Apply SMOTE to address class imbalance
   - Compare model performance with and without SMOTE

4. **Model Evaluation**:
   - Use classification report (precision, recall, F1-score)
   - Plot confusion matrix
   - Plot ROC curve and calculate AUC
   - Plot Precision-Recall curve and calculate AUC

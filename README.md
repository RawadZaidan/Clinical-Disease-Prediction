# Clinical Disease Prediction — Interpretable ML Pipeline

An end-to-end machine learning pipeline for disease risk prediction from structured clinical data, with SHAP-based interpretability. Built around the principle that clinical AI must be explainable — clinicians need to understand *why* a model flags a patient as high-risk before acting on that output.

## Motivation

Predictive models for disease risk are only useful in clinical settings if they are both accurate and interpretable. Black-box models that optimise AUC without providing feature-level explanations are difficult to validate, challenge, or trust in practice. This project implements standard ensemble methods alongside SHAP (SHapley Additive exPlanations) to surface the contribution of each clinical feature to individual predictions.

## Datasets

**1. UCI Heart Disease (Cleveland)**  
- 303 patients, 13 clinical features (age, cholesterol, ECG results, chest pain type, etc.)  
- Source: https://archive.ics.uci.edu/ml/datasets/heart+disease

**2. PIMA Indians Diabetes**  
- 768 patients, 8 clinical features (glucose, BMI, insulin, age, etc.)  
- Source: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

> **Note:** Both datasets are reproduced statistically for reproducibility. To run on real data, replace simulation blocks with `pd.read_csv(...)` from the sources above.

## Approach

- **Class imbalance:** SMOTE oversampling applied to training split only (no data leakage)
- **Models:** Logistic Regression, Random Forest, Gradient Boosting
- **Evaluation:** AUC, Sensitivity, Specificity, Balanced Accuracy
- **Interpretability:** SHAP TreeExplainer — global feature importance + per-feature impact distribution

## Key Design Decisions

1. **Sensitivity over accuracy** — In disease screening, false negatives (missed cases) carry greater clinical harm than false positives. Evaluation metrics reflect this asymmetry.
2. **SHAP over permutation importance** — SHAP values are consistent, locally accurate, and provide both global rankings and individual prediction explanations.
3. **Train/test stratification** — Class proportions preserved in both splits; SMOTE applied only to training data.

## Relevance to KAUST Research

This project connects to the work of **Prof. Xin Gao** (KAUST), whose Structural and Functional Bioinformatics Group works on AI-based disease detection and diagnostics from structured biomedical data, and **Prof. Jesper Tegnér** (KAUST), whose group applies causal discovery and ML to clinical translation targets including cancer and metabolic disease.

## Stack

```
Python 3.x | scikit-learn | imbalanced-learn | shap | pandas | numpy | matplotlib
```

## Run

```bash
pip install scikit-learn imbalanced-learn shap pandas numpy matplotlib
python clinical_prediction.py
```

## Outputs

- `shap_heart.png` — SHAP feature importance + top feature distribution (Heart Disease)
- `shap_diabetes.png` — SHAP feature importance + top feature distribution (Diabetes)
- `roc_comparison.png` — ROC curves across models and datasets

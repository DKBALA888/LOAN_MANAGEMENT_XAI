# Explainable AI (XAI) for Loan / Credit Approval Prediction

**Case Study:** Predicting Loan Approval with Machine Learning + SHAP + LIME

| | |
|---|---|
| **Name** | Bala Murugan B |
| **Register No** | 727823TUIT014 |
| **Class & Section** | IV IT - E |
| **Course Name** | Explainable AI |
| **Course Code** | 23IT010 |

---

## Overview

This project builds classification models that predict whether a loan application is **Approved** or **Denied**, evaluates them rigorously, and explains both global model behavior and individual predictions using two model-agnostic Explainable AI (XAI) techniques:

- **SHAP** (SHapley Additive exPlanations) — game-theoretic, exact for linear and tree-based models
- **LIME** (Local Interpretable Model-agnostic Explanations) — local surrogate modeling

Beyond a basic SHAP/LIME walkthrough, the notebook also includes statistical diagnostics (multicollinearity, skewness/outliers), cross-validated model selection, a third benchmark model, decision-threshold and calibration analysis, SHAP applied to a non-linear model (`TreeExplainer`), a multi-applicant SHAP–LIME agreement study, a fairness/bias audit, and a deployment/governance discussion.

## Repository Contents

| File | Description |
|---|---|
| `XAI_LoanApproval_SHAP_LIME_Elaborated.ipynb` | The full, executed Jupyter Notebook — data generation, EDA, modeling, SHAP, LIME, fairness audit, and conclusions |
| `XAI_LoanApproval_SHAP_LIME_Elaborated.pdf` | PDF export of the executed notebook, for submission/reading without running code |
| `loan_approval_data.csv` | The synthetic loan-approval dataset (1,000 applicants, 8 columns) generated and used throughout the notebook |
| `README.md` | This file |
| `LICENSE` | Project license |

## Dataset

`loan_approval_data.csv` contains 1,000 synthetic applicant records with the following columns:

| Column | Meaning |
|---|---|
| `annual_income` | Applicant's yearly income ($) |
| `credit_score` | Credit score (300–850) |
| `loan_amount` | Requested loan amount ($) |
| `employment_years` | Years in current employment |
| `debt_to_income_ratio` | Existing debt as a fraction of income |
| `existing_loans` | Number of existing active loans |
| `age` | Applicant's age |
| `loan_approved` | Target: 1 = Approved, 0 = Denied |

The target is generated from a known logistic relationship plus randomness, so the notebook can sanity-check that the trained models (and their SHAP/LIME explanations) recover intuitive relationships (e.g., higher credit score → more likely approved, higher debt-to-income → more likely denied).

## Pipeline Summary

1. **Data Collection** — generate and save the synthetic dataset
2. **EDA** — distributions, correlations, class balance, skewness/outlier checks
3. **Preprocessing** — stratified train/test split, standardization, multicollinearity (VIF) check
4. **Modeling** — Logistic Regression (primary), Random Forest and Decision Tree (benchmarks), 5-fold cross-validation
5. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, ROC/PR curves, threshold sweep, calibration
6. **Global & Local SHAP explanations** — bar/beeswarm/dependence/waterfall plots, odds-ratio table
7. **LIME explanations** — text, plots, interactive HTML, stability check
8. **SHAP on a non-linear model** — `TreeExplainer` on the Random Forest benchmark
9. **SHAP vs. LIME comparison** — single-applicant and 30-applicant agreement study
10. **Business insights & risk tiering**
11. **Fairness & bias audit** — four-fifths disparate-impact rule
12. **Deployment & governance checklist**
13. **Conclusion, limitations, and future work**

## How to Run

```bash
pip install jupyter shap lime scikit-learn pandas numpy matplotlib seaborn
jupyter nbconvert --to notebook --execute XAI_LoanApproval_SHAP_LIME_Elaborated.ipynb
```

Or simply open the notebook in Jupyter/Colab and select **Runtime → Run all**. The notebook is fully self-contained — no external files are required (it generates and saves `loan_approval_data.csv` itself).

## Limitations

The dataset is synthetic; a production deployment would require validation on real historical loan data, along with a full legal/fair-lending review before any explanation is used in an actual lending decision. See the notebook's Conclusion section for the complete list of limitations and future work.

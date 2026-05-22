# Loan_Prediction-
End-to-end Machine Learning pipeline for Loan Default Prediction utilizing Kaggle data, SQLite exploration, K-Means clustering, and advanced class imbalance handling (SMOTE) to optimize credit risk assessment.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)](https://scikit-learn.org/)
[![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTE-red.svg)](https://imbalanced-learn.org/)

This repository contains the complete, production-grade end-to-end machine learning framework developed by **Group 26** to predict borrower loan defaults. Utilizing the Kaggle Loan Default Prediction dataset, the project specifically emphasizes an advanced **Imbalance Handling Depth Track** to mitigate extreme class disparities in financial credit risks.


---

## 📌 Project Overview & Architecture

The machine learning solution runs entirely as a single unified workflow structured across **7 key functional components**:

### 🛠️ Architecture Workflow
1. **Part 1: Data Foundation**
   * Programmatic runtime downloading via `kagglehub` for absolute workflow reproducibility.
   * Extraction and raw data retention inside a local structured **SQLite database** layer (`loan_default.db`).
   * Initial exploratory discovery driven by business-centric SQL querying alongside Python-based EDA.

2. **Part 2: Feature Engineering & Encoding**
   * Multi-type categorical representation mapping (Label Encoding and One-Hot Encoding).
   * Feature scaling using robust standardization pipelines tailored for statistical modeling.

3. **Part 3: Clustering Analysis**
   * Unsupervised segmentation utilizing **K-Means Clustering**.
   * Evaluation of optimal cluster counts via Silhouette Score and PCA dimensionality reductions to unveil underlying structural borrower archetypes.

4. **Part 4: Classification Baseline**
   * Supervised benchmarking across standard estimators including:
     * *Logistic Regression*
     * *Decision Trees*
     * *Random Forest Classifiers*
     * *Gradient Boosting Machines (GBM)*

5. **Part 5: Imbalance Handling (Depth Track)**
   * Strategic exploration of highly skewed labels (Defaulters represent only **~11.61%** of the raw data).
   * Deployment of **SMOTE (Synthetic Minority Over-sampling Technique)** to artificially construct stable minority instances, alongside custom strategic decision boundary / probability threshold modifications.

6. **Part 6: The Tie-In**
   * Merging unsupervised cluster features into supervised baseline classifiers to gauge hybrid architectural uplift.

7. **Part 7: Conclusion & Strategic Recommendations**
   * Detailed financial cost-justified thresholding analysis to maximize business yield while minimizing loan credit write-offs.

---

## 📊 Key Results Summary

Our pipeline evaluated metrics across different modeling setups to optimize both statistical capability and true economic utility. 

| Model Setup | F1-Score | Recall | ROC-AUC | Threshold Configuration |
| :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting + SMOTE** | **0.2985** | **0.2723** | **0.7285** | **0.050 (Cost-Justified)** |

*The pipeline recognizes **Gradient Boosting combined with SMOTE handling** as the optimal candidate model configuration. The final probability threshold was systematically calibrated down to `0.050` based on a cost-benefit calculation matrix, prioritizing high risk detection over raw prediction metrics to insulate lending capital.*

Make sure your Python environment has the essential requirements installed:
```bash
pip install kagglehub imbalanced-learn pandas numpy scikit-learn matplotlib seaborn

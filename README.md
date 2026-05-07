# Breast Cancer Wisconsin — Binary Classification

A machine learning project that builds and compares classifiers for predicting
whether a breast tumour biopsy is **malignant** or **benign**, using the
[Breast Cancer Wisconsin (Diagnostic) Dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).

## Problem

When a suspicious breast mass is found, doctors perform a Fine Needle Aspiration (FNA)
biopsy. The sample is imaged under a microscope and 30 numerical features describing
cell nucleus properties are measured. The goal is to predict the diagnosis:

- `M` — Malignant (cancerous)
- `B` — Benign (non-cancerous)

This is a **binary classification** task where recall on the malignant class is
the most critical metric — missing a cancer case (false negative) is far more
dangerous than a false alarm.

## Dataset

| Property | Value |
|---|---|
| Source | UCI ML Repository / scikit-learn built-in |
| Instances | 569 |
| Features | 30 numerical (float64) |
| Missing values | None |
| Class distribution | Benign: 357 (62.7%) · Malignant: 212 (37.3%) |

No manual download is needed — the dataset is loaded programmatically via
`sklearn.datasets.load_breast_cancer()`.

## Notebook Structure

| Step | Description |
|---|---|
| 1 | Data loading and initial inspection |
| 2 | Exploratory Data Analysis (distributions, correlation heatmap, pairplot, effect sizes) |
| 3 | Preprocessing — label encoding, StandardScaler |
| 4 | Train/test split (80/20, stratified) |
| 5 | Metric selection and evaluation helpers (`evaluate_model`, `cross_validate_model`) |
| 6 | Feature selection — SelectKBest (ANOVA F-test) + Random Forest importances |
| 7 | Decision Tree — default vs GridSearchCV-tuned, full vs slim feature sets |
| 8 | Support Vector Machine (RBF kernel) — default vs GridSearchCV-tuned |
| 9 | Random Forest — default vs RandomizedSearchCV-tuned |
| 10 | Feature engineering — 4 domain-derived features, re-evaluation of all models |
| 11 | Final comparison table and conclusions |

## Results

| Model | Feature Set | Recall | Precision | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** | **Engineered (34)** | **0.9286** | **1.0000** | **0.9970** |
| Random Forest | Full (30) | 0.9048 | 0.9744 | 0.9974 |
| SVM | Full (30) | 0.9286 | 1.0000 | 0.9957 |
| SVM | Slim (10) | 0.9048 | 1.0000 | 0.9974 |
| Decision Tree | Slim (10) | 0.8571 | 0.9730 | 0.9931 |
| Decision Tree | Full (30) | 0.7857 | 0.9167 | 0.9466 |

**Recommended model:** Random Forest with engineered features — highest recall
(92.86% of cancers detected), perfect precision (zero false alarms), and
near-perfect ROC-AUC.

## Requirements

```
numpy
pandas
scikit-learn
matplotlib
seaborn
```

Install with:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

## Usage

Open [TatDragos.ipynb](TatDragos.ipynb) in Jupyter and run all cells top to bottom.
No dataset download is required.

```bash
jupyter notebook TatDragos.ipynb
```

## Key Findings

- **Feature selection works well** — slim models using only the top 10 features
  perform comparably to full 30-feature models, confirming high redundancy among
  correlated size features (radius, perimeter, area).
- **Feature engineering helped Decision Trees** most significantly (Recall: 0.786 → 0.833)
  while having negligible impact on SVM and Random Forest.
- **Accuracy is a misleading metric** for this dataset — a naive "always predict Benign"
  baseline achieves 62.7% accuracy while missing every cancer case. ROC-AUC and
  Recall on the malignant class are the correct metrics here.
- **`_worst` features are the most predictive** — the three most extreme nucleus
  measurements per image carry more signal than the averages, likely because
  malignant tumours have a few highly abnormal cells even when the overall average
  looks borderline.

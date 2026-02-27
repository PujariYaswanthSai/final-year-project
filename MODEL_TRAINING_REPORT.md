# TalentSelect Pro — Model Training & Architecture Report

**Final Year Engineering Project © 2025**
**An Explainable and Fair AI-Based Recruitment Decision Support System**

---

## Table of Contents

1. [Training Data Overview](#1-training-data-overview)
2. [Data Preprocessing Pipeline](#2-data-preprocessing-pipeline)
3. [Models Used & How They Were Trained](#3-models-used--how-they-were-trained)
4. [Why These Two Models Were Chosen](#4-why-these-two-models-were-chosen)
5. [Why Other Models Were Not Used](#5-why-other-models-were-not-used)
6. [Evaluation Metrics & Results](#6-evaluation-metrics--results)
7. [How TalentSelect Pro Differs from New-Generation AI Models](#7-how-talentselect-pro-differs-from-new-generation-ai-models)
8. [Summary & Justification](#8-summary--justification)

---

## 1. Training Data Overview

The model was trained on a structured dataset (`data/training_data.csv`) containing **1,000 candidate records** with the following **8 features**:

| Feature | Type | Description |
|---------|------|-------------|
| `experience_years` | Float | Total years of professional experience |
| `education_level` | Integer (1–3) | 1 = Bachelor's, 2 = Master's, 3 = PhD |
| `technical_skills_score` | Float (0–10) | Technical proficiency rating |
| `communication_score` | Float (0–10) | Communication ability rating |
| `leadership_score` | Float (0–10) | Leadership quality rating |
| `previous_companies` | Integer | Number of previous employers |
| `certifications` | Integer | Number of relevant certifications |
| `projects_completed` | Integer | Number of completed projects |

**Target Variable:** `hired` — Binary (1 = Accepted, 0 = Rejected)

**Class Distribution:** 567 accepted (56.7%) vs 433 rejected (43.3%) — a mildly imbalanced but manageable distribution.

---

## 2. Data Preprocessing Pipeline

The training pipeline follows a systematic sequence:

### Step 1: Data Loading & Validation
- CSV data is loaded using pandas
- Missing values are detected and rows with nulls are dropped
- Feature columns and target (`hired`) are separated

### Step 2: Train-Test Split
- **80/20 split** (800 training samples, 200 test samples)
- **Stratified splitting** ensures class proportions are preserved in both sets
- `random_state=42` for full reproducibility

### Step 3: Feature Scaling (StandardScaler)
- All 8 features are standardized using `sklearn.preprocessing.StandardScaler`
- The scaler is **fit only on training data**, then applied to test data (prevents data leakage)
- The fitted scaler is persisted as `scaler.joblib` for use during inference

### Step 4: 5-Fold Cross-Validation
- Both models undergo **5-fold stratified cross-validation** on training data
- This provides a robust estimate of generalization performance before final evaluation

---

## 3. Models Used & How They Were Trained

### 3.1 Random Forest Classifier

**What it is:**
Random Forest is an **ensemble learning method** that constructs multiple decision trees during training and outputs the class that is the mode (majority vote) of all individual trees. Each tree is trained on a random bootstrap sample of the data, and at each split, a random subset of features is considered.

**Hyperparameters Used:**

| Parameter | Value | Reason |
|-----------|-------|--------|
| `n_estimators` | 100 | 100 trees — balances accuracy and computation time |
| `max_depth` | 15 | Prevents overfitting while allowing sufficient complexity |
| `min_samples_split` | 5 | Nodes must have ≥5 samples to split — reduces noise fitting |
| `min_samples_leaf` | 2 | Every leaf must have ≥2 samples — avoids single-sample leaves |
| `random_state` | 42 | Ensures reproducible results |

**How it was trained:**
1. StandardScaler-transformed training data (800 samples) is passed to `RandomForestClassifier.fit()`
2. 5-fold cross-validation is performed (`cross_val_score`) to estimate generalization
3. Final model is trained on the full training set
4. Model is serialized to `random_forest_model.joblib`

### 3.2 Gradient Boosting Classifier

**What it is:**
Gradient Boosting builds an ensemble of **sequential decision trees**, where each new tree corrects the errors of the previous ones. It uses gradient descent to minimize a loss function (log-loss for classification), making it a powerful method for structured/tabular data.

**Hyperparameters Used:**

| Parameter | Value | Reason |
|-----------|-------|--------|
| `n_estimators` | 100 | 100 boosting rounds — sufficient for convergence on this dataset |
| `learning_rate` | 0.1 | Controls contribution of each tree — 0.1 is a proven robust default |
| `max_depth` | 5 | Shallower trees (vs RF's 15) since boosting accumulates complexity |
| `min_samples_split` | 5 | Consistent regularization with RF |
| `min_samples_leaf` | 2 | Same leaf-size constraint for robustness |
| `random_state` | 42 | Reproducibility |

**How it was trained:**
1. Same scaled training data is passed to `GradientBoostingClassifier.fit()`
2. 5-fold cross-validation evaluates generalization
3. Final model is saved as `gradient_boosting_model.joblib`

---

## 4. Why These Two Models Were Chosen

### 4.1 Suitability for Tabular/Structured Data

Both Random Forest and Gradient Boosting are **tree-based ensemble methods** — the gold standard for structured/tabular data. Research consistently shows that tree-based methods outperform deep learning on tabular datasets (Grinsztajn et al., 2022: *"Why do tree-based models still outperform deep learning on tabular data?"*).

### 4.2 Explainability (Core Project Requirement)

This project is explicitly an **"Explainable AI"** system. Both models support:
- **SHAP (SHapley Additive exPlanations)** — Tree-based SHAP with `TreeExplainer` is **exact and fast** for these model types, unlike approximate methods needed for neural networks
- **Feature importance** — Both models natively provide `feature_importances_` attributes
- **Decision path tracing** — Individual prediction paths can be inspected

### 4.3 Fairness Analysis Compatibility

Disparate impact and selection rate analysis require **interpretable probability outputs**. Both models provide well-calibrated `predict_proba()` outputs that directly feed into the fairness module.

### 4.4 Two Models Enable Comparison

Using two distinct ensemble strategies (bagging vs. boosting) allows:
- **Model comparison** — Users can compare results across architectures
- **What-if analysis** — Simulations can be run against both models
- **Robustness validation** — Agreement between models increases confidence in predictions

### 4.5 Practical Engineering Reasons

| Factor | Random Forest | Gradient Boosting |
|--------|--------------|-------------------|
| Training speed | Fast (parallelizable) | Moderate (sequential) |
| Inference speed | Fast | Fast |
| Overfitting resistance | Built-in (bagging) | Moderate (needs tuning) |
| Missing data handling | Robust | Robust |
| No GPU required | ✓ | ✓ |
| Deployment simplicity | Single `.joblib` file | Single `.joblib` file |

---

## 5. Why Other Models Were Not Used

### 5.1 Deep Neural Networks (DNNs / MLPs)

| Concern | Detail |
|---------|--------|
| **Explainability** | Neural networks are "black boxes" — SHAP on DNNs uses approximate `KernelExplainer` which is slow and less accurate than `TreeExplainer` |
| **Data size** | With 1,000 samples, DNNs would overfit without heavy regularization; tree methods handle small datasets better |
| **Tabular data** | DNNs are not inherently suited for tabular data — they lack the inductive biases (splits, thresholds) that trees exploit |
| **Complexity** | Requires GPU, hyperparameter tuning (layers, neurons, dropout, lr scheduling) — adds engineering burden with no accuracy gain |

### 5.2 Large Language Models (LLMs) — GPT, BERT, etc.

| Concern | Detail |
|---------|--------|
| **Data type mismatch** | LLMs process text/language — our features are structured numerical scores, not text |
| **Cost & infrastructure** | Require massive compute (GPU/TPU), API costs, or fine-tuning resources far beyond project scope |
| **Explainability** | LLM decisions are extremely difficult to explain at a feature level — fundamentally incompatible with SHAP-based explainability |
| **Latency** | Orders of magnitude slower inference vs. millisecond tree predictions |
| **Reproducibility** | LLM outputs can vary across runs — unsuitable for deterministic, auditable hiring decisions |

### 5.3 Support Vector Machines (SVMs)

| Concern | Detail |
|---------|--------|
| **Probability calibration** | SVM `predict_proba()` uses Platt scaling — less naturally calibrated than tree ensembles |
| **SHAP support** | No dedicated SHAP explainer — must use slow `KernelExplainer` |
| **No feature importance** | SVMs don't natively provide feature importances — a key requirement for HR interpretability |
| **Scalability** | Kernel SVMs scale poorly beyond a few thousand samples |

### 5.4 Logistic Regression

| Concern | Detail |
|---------|--------|
| **Linearity** | Assumes linear decision boundaries — cannot capture non-linear feature interactions (e.g., experience × education) |
| **Accuracy** | Generally lower accuracy than ensemble methods on complex datasets |
| **Limited expressiveness** | Cannot model threshold effects (e.g., "5+ years experience" being a step change) |

### 5.5 XGBoost / LightGBM / CatBoost

| Concern | Detail |
|---------|--------|
| **Would actually work well** | These are valid alternatives and would likely achieve similar or slightly better accuracy |
| **Why not chosen** | scikit-learn's native `GradientBoostingClassifier` provides the same algorithm family without additional dependencies, keeping the stack simple and maintainable |
| **Academic clarity** | Using scikit-learn's built-in implementations makes the code easier to understand, reproduce, and explain during viva |

### 5.6 K-Nearest Neighbors (KNN)

| Concern | Detail |
|---------|--------|
| **No model persistence** | KNN stores the entire training set — no compact model to deploy |
| **Explainability** | No SHAP `TreeExplainer` support — limited explanation capability |
| **Slow inference** | Prediction requires computing distances to all training points |
| **Curse of dimensionality** | Performance degrades with more features |

---

## 6. Evaluation Metrics & Results

Both models were evaluated on the **held-out test set (200 samples)**:

### 6.1 Performance Comparison

| Metric | Random Forest | Gradient Boosting |
|--------|:------------:|:-----------------:|
| **Accuracy** | 75.00% | 76.50% |
| **Precision** | 77.39% | 79.46% |
| **Recall** | 78.76% | 78.76% |
| **F1-Score** | 78.07% | 79.11% |
| **ROC-AUC** | 84.22% | 80.96% |

### 6.2 Confusion Matrices

**Random Forest:**
|  | Predicted Reject | Predicted Accept |
|--|:---:|:---:|
| **Actual Reject** | 61 | 26 |
| **Actual Accept** | 24 | 89 |

**Gradient Boosting:**
|  | Predicted Reject | Predicted Accept |
|--|:---:|:---:|
| **Actual Reject** | 64 | 23 |
| **Actual Accept** | 24 | 89 |

### 6.3 Key Observations

- **Gradient Boosting** achieves slightly higher accuracy (76.5% vs 75.0%) and precision (79.5% vs 77.4%)
- **Random Forest** achieves a higher ROC-AUC (84.2% vs 81.0%), indicating better discrimination across all thresholds
- Both models show balanced precision/recall — neither heavily favors false positives nor false negatives
- Cross-validation means: RF = 76.1%, GB = 74.8% — indicating stable generalization

---

## 7. How TalentSelect Pro Differs from New-Generation AI Models

### 7.1 Architecture Comparison

| Aspect | TalentSelect Pro | New-Gen AI (GPT/BERT-based) |
|--------|-----------------|---------------------------|
| **Model type** | Tree-based ensembles | Transformer neural networks |
| **Parameters** | ~10,000s of splits | Billions of parameters |
| **Training data** | 1,000 structured records | Trillions of text tokens |
| **Input type** | 8 numerical features | Free-form text, images, etc. |
| **Training time** | ~20 seconds on CPU | Days/weeks on GPU clusters |
| **Inference time** | < 5 milliseconds | 100ms – 10 seconds |
| **Explainability** | Full SHAP with exact TreeExplainer | Attention maps (approximate, debated) |
| **Deployment** | Single `.joblib` file (~2MB) | Requires GPU server or API subscription |
| **Cost** | Free (runs on any laptop) | $0.01–$0.10+ per prediction via API |

### 7.2 What TalentSelect Pro Does Better

#### Transparent Decision-Making
New-gen models like GPT or BERT are "black boxes" — they cannot tell you *exactly* why a candidate was accepted or rejected at the feature level. TalentSelect Pro provides:
- **SHAP values** for every single feature for every prediction
- **Human-readable reasons** (e.g., "Strong technical skills increases acceptance likelihood")
- **Quantified feature contributions** that can be audited and challenged

#### Fairness & Bias Auditing
TalentSelect Pro includes a dedicated **fairness analysis module** that computes:
- **Disparate impact ratios** (80% rule / four-fifths rule)
- **Selection rates** across experience and education groups
- **Bias detection** that flags potentially unfair outcomes

New-gen models typically lack built-in fairness tooling and their biases are much harder to detect, measure, or correct because their decision processes are opaque.

#### Deterministic & Reproducible
- Same input → same output, every time (`random_state=42`)
- New-gen models (especially LLMs) can produce different outputs for identical inputs due to temperature sampling and non-deterministic inference

#### Regulatory Compliance
In many jurisdictions, AI-based hiring decisions must be **explainable**. The EU AI Act (2024) classifies recruitment AI as "high-risk" and requires:
- Transparency in decision-making ✓
- Human oversight capabilities ✓
- Bias monitoring ✓
- Technical documentation ✓

TalentSelect Pro is designed to meet these requirements. LLM-based hiring tools currently struggle with compliance.

#### Lightweight & Self-Hosted
- Runs on any machine with Python — no cloud, no GPU, no API keys
- Total model size: ~2MB
- No internet connection required during inference
- No data leaves the organization (privacy-preserving)

### 7.3 What New-Gen Models Do Better

| Capability | New-Gen Advantage |
|-----------|-------------------|
| **Unstructured data** | GPT/BERT can process resumes, cover letters, interview transcripts as raw text |
| **Zero-shot reasoning** | LLMs can evaluate candidates against job descriptions without training data |
| **Multimodal input** | Can process video interviews, portfolios, code samples |
| **Contextual understanding** | Can assess cultural fit, communication style, and soft skills from text |
| **Scalability** | Can handle thousands of features without manual engineering |

### 7.4 The Fundamental Trade-off

```
New-Gen AI Models:    HIGH CAPABILITY  ←→  LOW EXPLAINABILITY
TalentSelect Pro:     HIGH EXPLAINABILITY ←→  FOCUSED CAPABILITY
```

TalentSelect Pro deliberately chooses **explainability, fairness, and transparency** over raw capability — because in recruitment, understanding *why* a decision was made is as important as the decision itself.

---

## 8. Summary & Justification

| Decision | Justification |
|----------|--------------|
| **Random Forest** | Bagging-based ensemble — robust, parallelizable, excellent SHAP support, resistant to overfitting |
| **Gradient Boosting** | Boosting-based ensemble — sequential error correction, often higher accuracy, complements RF |
| **Two models instead of one** | Enables model comparison, robustness validation, and what-if analysis across architectures |
| **scikit-learn (not XGBoost/PyTorch)** | Standard library, easy to understand/explain in viva, no extra dependencies |
| **Not using deep learning** | Data is tabular, dataset is small, explainability is a core requirement — DL adds complexity without benefit |
| **Not using LLMs** | Features are numerical, not textual — LLMs cannot improve on tree methods for structured data and destroy explainability |
| **StandardScaler preprocessing** | Normalizes features to zero mean and unit variance — required for Gradient Boosting convergence, good practice for RF |
| **SHAP for explainability** | Gold-standard method for ML explanations — `TreeExplainer` provides exact, fast Shapley values for tree models |

---

*This document is part of the TalentSelect Pro Final Year Engineering Project documentation.*
*Last updated: February 2026*

# TalentSelect Pro — Viva Questions & Answers

**Final Year Engineering Project © 2025**
**An Explainable and Fair AI-Based Recruitment Decision Support System**

---

## Q1: On what condition does the model detect a candidate as Reject or Accept?

The model uses a **50% probability threshold** (scikit-learn's default).

- **`probability_accept ≥ 0.50`** → Prediction = **Accept**
- **`probability_accept < 0.50`** → Prediction = **Reject**

The key line is in `ml/prediction.py`:

```python
prediction = model.predict(X_scaled)[0]
```

`model.predict()` internally calls `model.predict_proba()` and compares the Accept probability against 0.50.

**Example — Candidate 57:**
- `probability_accept = 48.10%` → below 50% → **Reject**
- It was rejected by just **1.9%** — a borderline case

---

## Q2: Where is the input given to the model to predict?

The prediction follows this flow:

### Step 1: Feature Collection
The 8 feature values are read from the database for the candidate:

| Feature | Description |
|---------|-------------|
| `experience_years` | Years of professional experience |
| `education_level` | 1 = Bachelor's, 2 = Master's, 3 = PhD |
| `technical_skills_score` | Technical proficiency (0–10) |
| `communication_score` | Communication ability (0–10) |
| `leadership_score` | Leadership quality (0–10) |
| `previous_companies` | Number of previous employers |
| `certifications` | Number of relevant certifications |
| `projects_completed` | Number of completed projects |

### Step 2: Feature Assembly (`ml/prediction.py`, `prepare_features()`)
```python
features = [candidate_data[name] for name in self.feature_names]
X = np.array(features).reshape(1, -1)
```

### Step 3: Scaling (`ml/prediction.py`, `predict()`)
```python
X_scaled = self.scaler.transform(X)
```
The `StandardScaler` (fitted during training) normalizes each value to zero-mean, unit-variance.

### Step 4: Prediction
```python
prediction = model.predict(X_scaled)[0]
probabilities = model.predict_proba(X_scaled)[0]
```
The **Random Forest's 100 decision trees** each independently vote Accept or Reject. The proportion of trees voting Accept becomes `probability_accept`.

For example, if 48 trees vote Accept and 52 vote Reject → `probability_accept = 48.10%` → **Reject**.

---

## Q3: At what value does the model predict Accept vs Reject?

There is no single feature value that triggers Accept or Reject. The model considers **all 8 features together**. However, the general patterns learned from training data are:

| Factor | Tends toward Accept | Tends toward Reject |
|--------|:------------------:|:------------------:|
| Experience | Higher years | Very low (< 1 year) |
| Education | Master's / PhD | — |
| Technical Skills | Score > 6 | Score < 4 |
| Communication | Score > 6 | Score < 4 |
| Leadership | Score > 5 | Score < 3 |
| Certifications | 2+ | 0 |
| Projects Completed | 8+ | < 4 |

**Important:** These are trends, not hard rules. The ensemble of 100 trees captures non-linear interactions between features. A candidate with low experience but excellent technical skills and certifications may still be accepted.

---

## Q4: How can I see exactly why a specific candidate was rejected/accepted?

Use the **Explainability** page in the app:

1. Go to `http://127.0.0.1:5000/explainability`
2. Enter the Candidate ID
3. Select a model (Random Forest or Gradient Boosting)
4. Click **"Generate Explanation"**

This generates **SHAP values** for every feature, showing:
- Which features **pushed the prediction up** (toward Accept)
- Which features **pulled the prediction down** (toward Reject)
- The exact **magnitude of each feature's contribution**
- **Human-readable reasons** (e.g., "Strong technical skills increases acceptance likelihood")

---

## Q5: What is the decision flow from form submission to prediction result?

```
User fills form → POST /api/candidates (saves to DB)
                → POST /api/predict/{candidate_id}
                    → PredictionService.predict_candidate()
                        → MLPredictor.predict()
                            → prepare_features() → 8-value array
                            → scaler.transform() → normalized array
                            → model.predict() → 0 or 1
                            → model.predict_proba() → [P(reject), P(accept)]
                        → Save to Prediction table in DB
                    → Return JSON response with result
User sees Accept/Reject with probability
```

---

## Q6: Why is the threshold 50% and not something else?

The 50% threshold is the **mathematically optimal default** for balanced binary classification — it minimizes the overall misclassification rate when both types of errors (false accept and false reject) are equally costly.

In a recruitment context:
- **Raising the threshold** (e.g., 60%) → fewer accepts, more false rejections → more conservative
- **Lowering the threshold** (e.g., 40%) → more accepts, more false acceptances → more permissive

The threshold could be made configurable in `config.py` if the organization wants to be more or less selective.

---

*This document is part of the TalentSelect Pro Final Year Engineering Project documentation.*
*Last updated: February 2026*

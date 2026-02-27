# TalentSelect Pro – Quick Operations Guide

## 1) What this project does
- An end-to-end recruitment decision-support tool: collect candidates, run ML models (Random Forest + Gradient Boosting), explain decisions (SHAP), check fairness (80% rule), and simulate improvements (What-If).
- Data is stored in the database; models and scaler are loaded from `models/trained_models`.
- Frontend pages map to API endpoints; everything is reachable via the web UI after login.

## 2) How the model works (under the hood)
- Features used: experience_years, education_level (1=Bachelor, 2=Master, 3=PhD), technical_skills_score, communication_score, leadership_score, previous_companies, certifications, projects_completed.
- Preprocessing: StandardScaler on all features; stored as `scaler.joblib`.
- Models: RandomForestClassifier and GradientBoostingClassifier trained on synthetic hiring data; both persisted (`random_forest_model.joblib`, `gradient_boosting_model.joblib`).
- Prediction output: probability_accept, probability_reject, prediction (1=accept, 0=reject), confidence=max probability.
- Explainability: SHAP TreeExplainer on the selected model; returns top reasons and per-feature contributions.
- Fairness: Disparate impact (80% rule) across experience buckets and education levels using historical prediction logs.
- What-If: Re-run a single prediction with one feature changed to see probability deltas and impact classification.

## 3) Pre-flight (one time per session)
- Activate venv: `venv\Scripts\activate`
- Start app: `python app.py` (stay running). Visit http://127.0.0.1:5000
- Login (default): username `admin`, password `admin123`
- If you get “models not initialized”, ensure the venv is active and models exist in `models/trained_models`; retrain with `python scripts/train_models.py` if needed.

## 4) Web UI workflow (recommended order)
1) Bulk Upload (optional but fastest start)
   - Go to Bulk Upload → pick CSV/XLSX/JSON with required columns: experience_years, education_level, technical_skills_score, communication_score, leadership_score. Optional: name, email, phone, previous_companies, certifications, projects_completed.
   - After upload, you’ll see created candidate IDs. Click “Predict All” to generate predictions for them (uses Random Forest).

2) Predict (manual entry)
   - Go to Predict → fill the form → select model (RF/GB) → Predict & Save. This creates the candidate and stores the prediction.

3) Explainability
   - Go to Explainability → enter a candidate ID (from Bulk Upload or Predict flow) → choose model → Generate. You’ll get SHAP top reasons and feature contributions.

4) Fairness
   - Go to Fairness → Run Analysis. Requires some prediction history. Shows selection rates and disparate impact (80% rule) across experience and education groups.

5) Model Compare
   - Go to Model Compare → enter candidate ID → compare RF vs GB side by side (predictions, probabilities, confidence).

6) What-If Simulation
   - Go to What-If → enter candidate ID → choose a feature and new value → run. See how acceptance probability changes and the impact category.

## 5) Shortlisting candidates (practical steps)
- Generate predictions (via Bulk Upload + Predict All, or manual Predict).
- Use Model Compare if you want agreement between models; prefer candidates where both agree on “accept” and confidence is high (e.g., ≥0.75).
- Run Explainability per candidate to justify the decision; keep the SHAP top reasons as evidence.
- Run Fairness periodically to ensure no group is below the 80% rule; if violated, investigate feature distributions.
- For borderline candidates, use What-If to see if realistic improvements (skills, experience) would flip the decision.

## 6) Minimal API cheat-sheet (if you prefer calls)
- List candidates: GET /api/candidates
- Predict: POST /api/predict/<id>  { "model_name": "random_forest" }
- Explain: POST /api/explain/<id>  { "model_name": "random_forest" }
- Fairness: GET /api/fairness/analyze
- What-If: POST /api/whatif/<id>  { "feature_name": "communication_score", "new_value": 8, "model_name": "random_forest" }
- Compare: POST /api/predict/compare/<id>

## 7) Common issues
- “ML models not initialized”: start app with venv active; ensure joblib files exist; rerun `python scripts/train_models.py` if missing.
- Upload errors: check required columns; file types allowed: csv, xlsx, xls, json.
- Fairness shows little data: make more predictions first.

## 8) Quick checklist before demo
- venv activated; app running.
- Models present in `models/trained_models`.
- At least a few predictions logged (via Predict or Predict All).
- Test Explainability, Fairness, What-If, and Model Compare once.
- Default login works (admin/admin123).

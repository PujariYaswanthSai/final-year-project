# TalentSelect Pro — Project Summary

**Project Name:** TalentSelect Pro: An Explainable and Fair AI-Based Recruitment Decision Support System
**Type:** Final Year Engineering Project
**Year:** 2025
**Last Updated:** February 27, 2026
**Status:** Fully Functional & Tested

---

## 1. Project Overview

TalentSelect Pro is a full-stack web application that uses machine learning to assist HR teams in making data-driven, explainable, and fair hiring decisions. It combines two ensemble ML models (Random Forest and Gradient Boosting) with SHAP-based explainability, disparate impact fairness analysis, and what-if simulation — all served through a Flask web interface with role-based access control.

The system is designed as a **decision support tool**, not an automated hiring system — every prediction comes with transparent explanations and fairness audits so humans remain in control.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Frontend (Browser)                     │
│   Tailwind CSS + Vanilla JS + Chart.js                   │
│   Pages: Dashboard, Predict, Explainability, Fairness,   │
│          What-If, Model Compare, Bulk Upload, Login       │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP/JSON
┌──────────────────────▼──────────────────────────────────┐
│                  Flask REST API (api/routes.py)           │
│   Authentication (Flask-Login) + Role-Based Access        │
│   Endpoints: /api/login, /api/candidates, /api/predict,  │
│   /api/explain, /api/fairness, /api/whatif, /api/upload   │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│               Service Layer (services/)                   │
│   PredictionService — orchestrates ML, SHAP, fairness    │
│   UserService — authentication & user management          │
└───────┬──────────┬──────────┬──────────┬────────────────┘
        │          │          │          │
   ┌────▼───┐ ┌───▼────┐ ┌──▼───┐ ┌───▼──────┐
   │ ML     │ │ SHAP   │ │Bias  │ │What-If   │
   │Module  │ │Explain │ │Detect│ │Simulator │
   │(ml/)   │ │(expl/) │ │(fair)│ │(simul/)  │
   └────┬───┘ └────────┘ └──────┘ └──────────┘
        │
   ┌────▼────────────────────────────────────┐
   │   Trained Models (models/trained_models) │
   │   random_forest_model.joblib  (~1.7MB)  │
   │   gradient_boosting_model.joblib (~438KB)│
   │   scaler.joblib + feature_names.joblib   │
   └─────────────────────────────────────────┘
        │
   ┌────▼───────────────┐
   │  SQLite Database    │
   │  (talentselect.db)  │
   │  Tables: Users,     │
   │  Candidates,        │
   │  Predictions,       │
   │  ActivityLog         │
   └─────────────────────┘
```

---

## 3. Machine Learning Pipeline

### 3.1 Training Data
- **Source:** `data/training_data.csv` — 1,000 candidate records
- **Features:** 8 numerical attributes (experience, education, skills, etc.)
- **Target:** `hired` — binary classification (Accept / Reject)
- **Class distribution:** 567 accepted (56.7%) / 433 rejected (43.3%)

### 3.2 Preprocessing
- **Train/Test Split:** 80/20 stratified (`random_state=42`)
- **Scaling:** StandardScaler (fit on training data only — no leakage)
- **Validation:** 5-fold stratified cross-validation

### 3.3 Models Trained

| Model | Algorithm | Approach |
|-------|-----------|----------|
| **Random Forest** | 100 decision trees with bagging | Each tree votes independently; majority wins |
| **Gradient Boosting** | 100 sequential boosting rounds | Each tree corrects errors of the previous one |

Both models are trained via `scripts/train_models.py` and serialized to `.joblib` files using the `MLTrainingPipeline` class in `ml/training.py`.

### 3.4 Evaluation Results (on 200-sample test set)

| Metric | Random Forest | Gradient Boosting |
|--------|:---:|:---:|
| Accuracy | 75.00% | 76.50% |
| Precision | 77.39% | 79.46% |
| Recall | 78.76% | 78.76% |
| F1-Score | 78.07% | 79.11% |
| ROC-AUC | 84.22% | 80.96% |

### 3.5 Input Features

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| experience_years | Continuous | 0–30 | Years of professional experience |
| education_level | Ordinal | 1–3 | 1 = Bachelor's, 2 = Master's, 3 = PhD |
| technical_skills_score | Continuous | 1–10 | Technical proficiency rating |
| communication_score | Continuous | 1–10 | Communication skills rating |
| leadership_score | Continuous | 1–10 | Leadership assessment |
| previous_companies | Integer | 0–10+ | Number of prior employers |
| certifications | Integer | 0–10+ | Number of professional certifications |
| projects_completed | Integer | 0–30+ | Number of completed projects |

### 3.6 Decision Threshold
- Default: **50%** probability threshold
- `probability_accept ≥ 0.50` → **Accept**
- `probability_accept < 0.50` → **Reject**

### 3.7 Prediction Flow
```
Candidate features (8 values)
    → prepare_features() → numpy array
    → scaler.transform() → normalized array
    → model.predict_proba() → [P(reject), P(accept)]
    → threshold check → Accept or Reject
    → Store result in database
```

---

## 4. Core Modules

### 4.1 Prediction Module (`ml/prediction.py`)
- Loads trained models from `.joblib` files
- Accepts candidate feature dictionaries
- Returns prediction, probability, confidence, and model name
- Supports batch prediction and model comparison

### 4.2 Explainability Module (`explainability/shap_explainer.py`)
- Uses SHAP `TreeExplainer` for exact Shapley value computation
- Generates per-candidate feature importance rankings
- Produces human-readable reasons (e.g., "Strong technical skills increases acceptance likelihood")
- Compatible with SHAP 0.50+ (handles 3D array output format)

### 4.3 Fairness Module (`fairness/bias_detector.py`)
- Implements the **80% rule** (four-fifths rule) for disparate impact analysis
- Computes selection rates across:
  - Experience groups: Low (0–3yr), Medium (3–7yr), High (7+yr)
  - Education groups: Bachelor's, Master's, PhD
- Flags groups that fail the disparate impact threshold
- All numpy types converted to native Python for JSON serialization

### 4.4 What-If Simulation (`simulation/whatif.py`)
- Single-feature modification: "What if this candidate had 2 more years of experience?"
- Multi-feature modification: Combined changes analysis
- Sensitivity analysis: Feature range exploration
- Improvement suggestions with SHAP-based reasoning

### 4.5 Prediction Service (`services/prediction_service.py`)
- Orchestration layer connecting all modules
- Handles config access (supports both dict and object access patterns)
- Manages database operations for predictions and candidates
- Provides `predict_candidate()`, `explain_candidate()`, `fairness_report()`, `whatif_single_change()`

### 4.6 Bulk Upload (`api/routes.py`)
- Accepts CSV/XLSX/JSON file uploads
- Handles duplicate emails gracefully (updates existing records instead of failing)
- Per-row error handling with `db.session.rollback()` so one bad row doesn't kill the batch
- Reports both new and updated counts

---

## 5. Web Application

### 5.1 Pages

| Page | Route | Function |
|------|-------|----------|
| Landing | `/` | Project overview and navigation |
| Login | `/login` | Authentication (admin/admin123) |
| Dashboard | `/dashboard` | Statistics overview |
| Predict | `/predict` | Single candidate prediction |
| Explainability | `/explainability` | SHAP explanations for any candidate |
| Fairness | `/fairness` | Disparate impact analysis |
| What-If | `/whatif` | Feature modification simulation |
| Model Compare | `/comparison` | Side-by-side RF vs GB comparison |
| Bulk Upload | `/bulk-upload` | CSV/XLSX bulk candidate import |

### 5.2 API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/api/login` | Public | User authentication |
| POST | `/api/logout` | Required | User logout |
| GET | `/api/me` | Required | Current user info |
| GET/POST | `/api/candidates` | Required | List / Create candidates |
| POST | `/api/predict/<id>` | Required | Run prediction |
| GET | `/api/explain/<id>` | Required | SHAP explanation |
| GET | `/api/fairness/analyze` | Required | Fairness report |
| POST | `/api/whatif/<id>` | Required | What-if simulation |
| POST | `/api/upload/candidates` | Admin/HR | Bulk upload |
| GET | `/api/stats/overview` | Required | Dashboard stats |
| GET | `/api/health` | Public | Health check |

### 5.3 Authentication & Roles

| Role | Permissions |
|------|-------------|
| **admin** | Full access — user management, predictions, uploads |
| **hr_manager** | Predictions, uploads, analysis |
| **viewer** | Read-only access to predictions and reports |

Default admin: `admin` / `admin123`

---

## 6. Technology Stack

### Backend
| Component | Technology | Version |
|-----------|-----------|---------|
| Runtime | Python | 3.13.5 |
| Web Framework | Flask | 3.1.3 |
| ORM | Flask-SQLAlchemy | 3.1.1 |
| Auth | Flask-Login | 0.6.3 |
| CORS | Flask-CORS | 6.0.2 |
| Database | SQLite | Built-in |

### Machine Learning
| Component | Technology | Version |
|-----------|-----------|---------|
| ML Framework | scikit-learn | 1.8.0 |
| Explainability | SHAP | 0.50.0 |
| Data Processing | pandas / numpy | 3.0.1 / 2.4.2 |
| Visualization | matplotlib / seaborn | 3.10.8 / 0.13.2 |
| Model Persistence | joblib | 1.5.3 |

### Frontend
| Component | Technology |
|-----------|-----------|
| Markup | HTML5 semantic templates |
| Styling | Tailwind CSS (CDN) |
| Interactivity | Vanilla JavaScript (ES6) |
| Charts | Chart.js |
| Templating | Jinja2 |

---

## 7. Project Files

```
TalentSelect Pro/
│
├── app.py                          # Flask application factory
├── config.py                       # Configuration (ML params, DB, uploads)
├── requirements.txt                # Python dependencies
├── setup.py                        # Automated setup script
│
├── api/
│   └── routes.py                   # All REST API endpoints (528 lines)
│
├── database/
│   └── models.py                   # SQLAlchemy models (User, Candidate, Prediction, ActivityLog)
│
├── ml/
│   ├── training.py                 # ML training pipeline (370 lines)
│   └── prediction.py               # Prediction & model loading (153 lines)
│
├── explainability/
│   └── shap_explainer.py           # SHAP explainability engine (358 lines)
│
├── fairness/
│   └── bias_detector.py            # Disparate impact analysis (373 lines)
│
├── simulation/
│   └── whatif.py                   # What-if simulation engine
│
├── nlp/
│   └── resume_parser.py           # spaCy NLP resume processing
│
├── services/
│   ├── prediction_service.py       # Orchestration service (309 lines)
│   └── user_service.py             # User management service
│
├── utils/
│   └── helpers.py                  # Validators, formatters, file utils
│
├── templates/                      # 12 HTML templates
│   ├── base.html                   # Layout with navigation
│   ├── index.html, login.html, dashboard.html
│   ├── predict.html, explainability.html
│   ├── fairness.html, whatif.html, comparison.html
│   ├── bulk_upload.html, 404.html, 500.html
│
├── data/
│   ├── training_data.csv           # 1,000 training records
│   ├── test_candidates.csv         # 200 test candidates
│   └── generate_data.py            # Synthetic data generator
│
├── scripts/
│   └── train_models.py             # Model training script
│
├── models/trained_models/
│   ├── random_forest_model.joblib  # Trained RF model (~1.7MB)
│   ├── gradient_boosting_model.joblib  # Trained GB model (~438KB)
│   ├── scaler.joblib               # Fitted StandardScaler
│   ├── feature_names.joblib        # Feature name list
│   ├── metrics.json                # Evaluation metrics
│   └── evaluation/                 # Comparison plots (PNG)
│
├── uploads/                        # User-uploaded CSV/XLSX files
│
├── MODEL_TRAINING_REPORT.md        # Detailed training & model analysis
├── QUESTIONS.md                    # Viva Q&A reference
├── README.md                       # Full project documentation
├── QUICKSTART.md                   # Quick setup guide
├── USER_GUIDE.md                   # User manual
└── LICENSE
```

---

## 8. Issues Resolved During Development

| # | Issue | Root Cause | Fix Applied |
|---|-------|-----------|-------------|
| 1 | "ML models not initialized" prediction failure | Python dependencies missing from venv; pinned versions incompatible with Python 3.13 | Installed all packages without strict version pins |
| 2 | Models failed to load (`sklearn._gb_losses`) | Models pickled with scikit-learn 1.3.0, loaded with 1.8.0 | Retrained both models with current scikit-learn |
| 3 | Bulk upload UNIQUE constraint failure | `db.session.flush()` failed on duplicate emails, breaking the session | Added duplicate-email check: updates existing records + per-row rollback |
| 4 | Fairness "Config object has no attribute" | `FairnessAnalyzer` used attribute access on Flask config dict | Added `isinstance` check for dict vs object config access |
| 5 | Fairness "bool not JSON serializable" | numpy `bool_`/`int64`/`float64` types not serializable | Wrapped all values with Python `bool()`, `int()`, `float()` |
| 6 | Explainability "0-dimensional arrays" error | SHAP 0.50 returns 3D arrays instead of list of 2D | Added `ndim == 3` check with `[:, :, 1]` slicing for positive class |

---

## 9. How to Run

### First-Time Setup
```bash
cd "d:\final new one"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install Flask Flask-SQLAlchemy Flask-Login Flask-CORS Werkzeug scikit-learn pandas numpy scipy joblib matplotlib seaborn openpyxl python-docx PyPDF2 email-validator python-dateutil shap
python scripts/train_models.py
python app.py
```

### Regular Run
```bash
cd "d:\final new one"
.venv\Scripts\Activate.ps1
python app.py
# Open http://127.0.0.1:5000
# Login: admin / admin123
```

### Retrain Models
```bash
python scripts/train_models.py
```

---

## 10. Demonstration Workflow

1. **Login** → admin / admin123
2. **Bulk Upload** → Upload `data/test_candidates.csv` (200 candidates)
3. **Predict** → Select a candidate, choose model, click Predict
4. **Explainability** → Enter candidate ID, generate SHAP explanation
5. **Model Compare** → Compare RF vs GB predictions for same candidate
6. **Fairness** → Run analysis to see disparate impact across groups
7. **What-If** → Modify a feature and see how prediction changes
8. **Dashboard** → View overall statistics

---

## 11. Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Tree-based ensembles over deep learning | Tabular data + small dataset + explainability requirement |
| Two models (RF + GB) instead of one | Enables comparison, robustness validation, academic depth |
| scikit-learn over XGBoost/LightGBM | Standard library, fewer dependencies, easier to explain in viva |
| SHAP over LIME/attention maps | Exact TreeExplainer for tree models, mathematically grounded (Shapley values) |
| 50% probability threshold | Mathematically optimal default for balanced classification |
| Flask over Django/FastAPI | Lightweight, minimal boilerplate, perfect for project scope |
| SQLite over PostgreSQL | Zero-config, file-based, ideal for development and demonstration |
| Tailwind CSS over Bootstrap | Modern utility-first approach, clean academic look |

---

## 12. Academic Contributions

1. **Explainable AI in Recruitment:** Full SHAP integration with human-readable explanations
2. **Algorithmic Fairness:** Disparate impact analysis with 80% rule compliance checking
3. **Model Transparency:** Every prediction is auditable with feature-level attribution
4. **Decision Support (Not Automation):** System assists humans, doesn't replace them
5. **Ethical AI Compliance:** Designed with EU AI Act high-risk requirements in mind

---

## 13. Documentation Index

| Document | Content |
|----------|---------|
| PROJECT_SUMMARY.md | This file — complete project overview |
| MODEL_TRAINING_REPORT.md | Training pipeline, model selection rationale, comparison with new-gen AI |
| QUESTIONS.md | Viva Q&A — threshold logic, prediction flow, feature impact |
| README.md | Full academic documentation with methodology and references |
| QUICKSTART.md | Quick setup guide |
| USER_GUIDE.md | End-user manual |

---

**TalentSelect Pro** © 2025 — Final Year Engineering Project

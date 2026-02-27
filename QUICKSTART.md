# TalentSelect Pro - Quick Start Guide

This guide will help you set up and run the TalentSelect Pro system quickly.

## Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- 2GB free disk space

## Option 1: Automated Setup (Recommended)

### Windows
```bash
python setup.py
```

### Linux/Mac
```bash
python3 setup.py
```

This will automatically:
1. Create virtual environment
2. Install all dependencies
3. Download spaCy model
4. Generate training data
5. Train ML models
6. Set up database

## Option 2: Manual Setup

### Step 1: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Step 3: Setup Environment
```bash
# Copy environment template
copy .env.example .env  # Windows
cp .env.example .env    # Linux/Mac
```

### Step 4: Generate Data & Train Models
```bash
python data/generate_data.py
python scripts/train_models.py
```

## Running the Application

```bash
python app.py
```

Access at: **http://localhost:5000**

## Default Credentials

- **Username**: admin
- **Password**: admin123

## Project Structure

```
TalentSelect Pro/
├── app.py                 # Main application
├── config.py             # Configuration
├── setup.py              # Automated setup script
├── requirements.txt      # Python dependencies
│
├── api/                  # REST API
├── database/             # Database models
├── ml/                   # Machine Learning
├── explainability/       # SHAP & XAI
├── fairness/             # Bias detection
├── nlp/                  # Resume parsing
├── simulation/           # What-if analysis
├── services/             # Business logic
├── templates/            # HTML pages
├── data/                 # Training data
└── models/               # Trained models
```

## Common Issues

### Issue: spaCy model not found
**Solution**:
```bash
python -m spacy download en_core_web_sm
```

### Issue: Port 5000 already in use
**Solution**: Edit `app.py` and change port:
```python
app.run(host='0.0.0.0', port=5001)
```

### Issue: Models not trained
**Solution**:
```bash
python data/generate_data.py
python scripts/train_models.py
```

## Features Overview

1. **Dashboard**: System overview and statistics
2. **Predict**: Evaluate individual candidates
3. **Explainability**: SHAP-based explanations
4. **Fairness**: Bias detection and analysis
5. **What-If**: Sensitivity simulations
6. **Comparison**: Compare ML models
7. **Bulk Upload**: Process multiple candidates

## Support

For issues or questions:
- Check README.md for detailed documentation
- Review error logs in console
- Ensure all dependencies are installed

## Next Steps

1. Explore the dashboard
2. Create a test prediction
3. View SHAP explanations
4. Run fairness analysis
5. Try what-if simulations

---

**TalentSelect Pro** - Final Year Engineering Project © 2025

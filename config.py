"""
TalentSelect Pro: Configuration Module
Final Year Engineering Project

This module manages application configuration including database,
file paths, and system parameters.
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Base configuration class for TalentSelect Pro system."""
    
    # Flask Configuration
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
    DEBUG = os.getenv('FLASK_ENV', 'development') == 'development'
    
    # Database Configuration
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL', 
                                        f'sqlite:///{os.path.join(BASE_DIR, "talentselect.db")}')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # File Upload Configuration
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls', 'json', 'txt', 'pdf', 'docx'}
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_FILE_SIZE', 16 * 1024 * 1024))  # 16MB
    
    # Model Configuration
    MODEL_DIR = os.path.join(BASE_DIR, 'models', 'trained_models')
    RANDOM_FOREST_MODEL = 'random_forest_model.joblib'
    GRADIENT_BOOSTING_MODEL = 'gradient_boosting_model.joblib'
    SCALER_MODEL = 'scaler.joblib'
    
    # Session Configuration
    PERMANENT_SESSION_LIFETIME = timedelta(hours=int(os.getenv('SESSION_TIMEOUT', 3600)) // 3600)
    SESSION_COOKIE_SECURE = not DEBUG
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    
    # Pagination
    RESULTS_PER_PAGE = int(os.getenv('RESULTS_PER_PAGE', 20))
    
    # Machine Learning Parameters
    ML_CONFIG = {
        'test_size': 0.2,
        'random_state': 42,
        'cv_folds': 5,
        'n_jobs': -1,  # Use all available cores
        'random_forest': {
            'n_estimators': 100,
            'max_depth': 15,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42
        },
        'gradient_boosting': {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 5,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42
        }
    }
    
    # SHAP Configuration
    SHAP_CONFIG = {
        'max_display': 10,  # Top features to display
        'plot_type': 'bar',
        'sample_size': 100  # For faster computation on large datasets
    }
    
    # Bias Detection Configuration
    BIAS_CONFIG = {
        'protected_attributes': ['experience_years', 'education_level'],
        'threshold': 0.8,  # 80% rule for fairness
        'groups': {
            'experience_years': {
                'low': (0, 3),
                'medium': (3, 7),
                'high': (7, float('inf'))
            },
            'education_level': {
                'bachelors': 1,
                'masters': 2,
                'phd': 3
            }
        }
    }
    
    # NLP Configuration
    NLP_CONFIG = {
        'spacy_model': 'en_core_web_sm',
        'min_skill_length': 2,
        'max_skills': 50
    }


class DevelopmentConfig(Config):
    """Development environment configuration."""
    DEBUG = True
    TESTING = False


class ProductionConfig(Config):
    """Production environment configuration."""
    DEBUG = False
    TESTING = False


class TestingConfig(Config):
    """Testing environment configuration."""
    TESTING = True
    SQLALCHEMY_DATABASE_URI = 'sqlite:///:memory:'
    WTF_CSRF_ENABLED = False


# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}

"""
TalentSelect Pro: Database Models
Final Year Engineering Project

This module defines all database models for the recruitment system including:
- User management
- Candidate data
- Prediction results
- Simulation logs
- Activity tracking
"""

from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """
    User model for authentication and role-based access control.
    
    Roles:
    - admin: Full system access
    - hr_manager: Can view and analyze all data
    - viewer: Read-only access
    """
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='viewer')
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    is_active = db.Column(db.Boolean, default=True)
    
    # Relationships
    predictions = db.relationship('Prediction', backref='user', lazy='dynamic')
    simulations = db.relationship('Simulation', backref='user', lazy='dynamic')
    activity_logs = db.relationship('ActivityLog', backref='user', lazy='dynamic')
    
    def set_password(self, password):
        """Hash and set user password."""
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        """Verify password against hash."""
        return check_password_hash(self.password_hash, password)
    
    def has_role(self, role):
        """Check if user has specific role."""
        return self.role == role
    
    def can_edit(self):
        """Check if user has edit permissions."""
        return self.role in ['admin', 'hr_manager']
    
    def __repr__(self):
        return f'<User {self.username} ({self.role})>'


class Candidate(db.Model):
    """
    Candidate model storing applicant information.
    
    This model stores both structured data (experience, education)
    and unstructured data (resume text) for ML processing.
    """
    __tablename__ = 'candidates'
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    phone = db.Column(db.String(20))
    
    # Structured Features
    experience_years = db.Column(db.Float, nullable=False)
    education_level = db.Column(db.Integer, nullable=False)  # 1=Bachelors, 2=Masters, 3=PhD
    technical_skills_score = db.Column(db.Float, nullable=False)
    communication_score = db.Column(db.Float, nullable=False)
    leadership_score = db.Column(db.Float, nullable=False)
    previous_companies = db.Column(db.Integer, default=0)
    certifications = db.Column(db.Integer, default=0)
    projects_completed = db.Column(db.Integer, default=0)
    
    # Unstructured Data
    resume_text = db.Column(db.Text)
    extracted_skills = db.Column(db.Text)  # JSON string of skills
    
    # Metadata
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    uploaded_by = db.Column(db.Integer, db.ForeignKey('users.id'))
    source = db.Column(db.String(50), default='manual')  # manual, csv, bulk
    
    # Relationships
    predictions = db.relationship('Prediction', backref='candidate', lazy='dynamic')
    simulations = db.relationship('Simulation', backref='candidate', lazy='dynamic')
    
    def to_dict(self):
        """Convert candidate to dictionary."""
        return {
            'id': self.id,
            'name': self.name,
            'email': self.email,
            'phone': self.phone,
            'experience_years': self.experience_years,
            'education_level': self.education_level,
            'technical_skills_score': self.technical_skills_score,
            'communication_score': self.communication_score,
            'leadership_score': self.leadership_score,
            'previous_companies': self.previous_companies,
            'certifications': self.certifications,
            'projects_completed': self.projects_completed,
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None
        }
    
    def __repr__(self):
        return f'<Candidate {self.name}>'


class Prediction(db.Model):
    """
    Prediction model storing ML model results for candidates.
    
    Stores both prediction outcomes and explanation data for transparency.
    """
    __tablename__ = 'predictions'
    
    id = db.Column(db.Integer, primary_key=True)
    candidate_id = db.Column(db.Integer, db.ForeignKey('candidates.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Model Information
    model_name = db.Column(db.String(50), nullable=False)  # random_forest, gradient_boosting
    model_version = db.Column(db.String(20))
    
    # Prediction Results
    prediction = db.Column(db.Integer, nullable=False)  # 0=Reject, 1=Accept
    probability_accept = db.Column(db.Float, nullable=False)
    probability_reject = db.Column(db.Float, nullable=False)
    
    # Explainability Data (stored as JSON strings)
    shap_values = db.Column(db.Text)  # JSON array of SHAP values
    feature_importance = db.Column(db.Text)  # JSON object of feature importance
    top_reasons = db.Column(db.Text)  # JSON array of explanation strings
    
    # Metadata
    predicted_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        """Convert prediction to dictionary."""
        return {
            'id': self.id,
            'candidate_id': self.candidate_id,
            'model_name': self.model_name,
            'prediction': self.prediction,
            'probability_accept': self.probability_accept,
            'probability_reject': self.probability_reject,
            'predicted_at': self.predicted_at.isoformat() if self.predicted_at else None
        }
    
    def __repr__(self):
        return f'<Prediction {self.id} - {self.model_name}>'


class Simulation(db.Model):
    """
    Simulation model for what-if analysis.
    
    Stores original and modified candidate features along with
    prediction changes for sensitivity analysis.
    """
    __tablename__ = 'simulations'
    
    id = db.Column(db.Integer, primary_key=True)
    candidate_id = db.Column(db.Integer, db.ForeignKey('candidates.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Original Values
    original_features = db.Column(db.Text, nullable=False)  # JSON object
    original_prediction = db.Column(db.Integer, nullable=False)
    original_probability = db.Column(db.Float, nullable=False)
    
    # Modified Values
    modified_features = db.Column(db.Text, nullable=False)  # JSON object
    modified_prediction = db.Column(db.Integer, nullable=False)
    modified_probability = db.Column(db.Float, nullable=False)
    
    # Analysis
    feature_changed = db.Column(db.String(50), nullable=False)
    change_magnitude = db.Column(db.Float)
    probability_delta = db.Column(db.Float, nullable=False)
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    notes = db.Column(db.Text)
    
    def to_dict(self):
        """Convert simulation to dictionary."""
        return {
            'id': self.id,
            'candidate_id': self.candidate_id,
            'feature_changed': self.feature_changed,
            'probability_delta': self.probability_delta,
            'original_probability': self.original_probability,
            'modified_probability': self.modified_probability,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def __repr__(self):
        return f'<Simulation {self.id} - {self.feature_changed}>'


class ActivityLog(db.Model):
    """
    Activity log model for auditing user actions.
    
    Tracks all significant user activities for compliance and analysis.
    """
    __tablename__ = 'activity_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Action Details
    action_type = db.Column(db.String(50), nullable=False)  # login, predict, simulate, upload
    action_description = db.Column(db.String(200))
    entity_type = db.Column(db.String(50))  # candidate, prediction, simulation
    entity_id = db.Column(db.Integer)
    
    # Request Information
    ip_address = db.Column(db.String(50))
    user_agent = db.Column(db.String(200))
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    def __repr__(self):
        return f'<ActivityLog {self.action_type} by User {self.user_id}>'


class ModelMetrics(db.Model):
    """
    Model metrics for tracking model performance over time.
    
    Stores evaluation metrics for different model versions.
    """
    __tablename__ = 'model_metrics'
    
    id = db.Column(db.Integer, primary_key=True)
    model_name = db.Column(db.String(50), nullable=False)
    model_version = db.Column(db.String(20), nullable=False)
    
    # Performance Metrics
    accuracy = db.Column(db.Float, nullable=False)
    precision = db.Column(db.Float, nullable=False)
    recall = db.Column(db.Float, nullable=False)
    f1_score = db.Column(db.Float, nullable=False)
    roc_auc = db.Column(db.Float)
    
    # Confusion Matrix (stored as JSON)
    confusion_matrix = db.Column(db.Text)
    
    # Training Information
    training_date = db.Column(db.DateTime, default=datetime.utcnow)
    training_samples = db.Column(db.Integer)
    hyperparameters = db.Column(db.Text)  # JSON object
    
    # Metadata
    created_by = db.Column(db.Integer, db.ForeignKey('users.id'))
    notes = db.Column(db.Text)
    
    def to_dict(self):
        """Convert metrics to dictionary."""
        return {
            'id': self.id,
            'model_name': self.model_name,
            'model_version': self.model_version,
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'training_date': self.training_date.isoformat() if self.training_date else None
        }
    
    def __repr__(self):
        return f'<ModelMetrics {self.model_name} v{self.model_version}>'

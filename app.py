"""
TalentSelect Pro: Main Application Entry Point
Final Year Engineering Project

An Explainable and Fair AI-Based Recruitment Decision Support System

Author: [Your Name]
Institution: [Your Institution]
Year: 2025
"""

import os
from flask import Flask, render_template
from flask_login import LoginManager
from config import config
from database.models import db, User
from api.routes import api_bp
from utils.helpers import create_directories


def create_app(config_name='default'):
    """
    Application factory pattern for creating Flask application instance.
    
    Args:
        config_name (str): Configuration environment (development/production/testing)
        
    Returns:
        Flask: Configured Flask application instance
    """
    app = Flask(__name__)
    
    # Load configuration
    app.config.from_object(config[config_name])
    
    # Initialize extensions
    db.init_app(app)
    
    # Initialize Flask-Login
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = 'api.login'
    login_manager.login_message = 'Please log in to access this page.'
    
    @login_manager.user_loader
    def load_user(user_id):
        """Load user by ID for Flask-Login."""
        return User.query.get(int(user_id))
    
    # Register blueprints
    app.register_blueprint(api_bp, url_prefix='/api')
    
    # Register frontend routes
    @app.route('/')
    def index():
        """Landing page route."""
        return render_template('index.html')
    
    @app.route('/dashboard')
    def dashboard():
        """Dashboard page route."""
        return render_template('dashboard.html')
    
    @app.route('/predict')
    def predict_page():
        """Prediction page route."""
        return render_template('predict.html')
    
    @app.route('/explainability')
    def explainability_page():
        """Explainability page route."""
        return render_template('explainability.html')
    
    @app.route('/fairness')
    def fairness_page():
        """Fairness analysis page route."""
        return render_template('fairness.html')
    
    @app.route('/whatif')
    def whatif_page():
        """What-if simulation page route."""
        return render_template('whatif.html')
    
    @app.route('/comparison')
    def comparison_page():
        """Model comparison page route."""
        return render_template('comparison.html')
    
    @app.route('/bulk-upload')
    def bulk_upload_page():
        """Bulk upload page route."""
        return render_template('bulk_upload.html')
    
    @app.route('/login')
    def login_page():
        """Login page route."""
        return render_template('login.html')
    
    # Error handlers
    @app.errorhandler(404)
    def not_found(error):
        """Handle 404 errors."""
        return render_template('404.html'), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        """Handle 500 errors."""
        db.session.rollback()
        return render_template('500.html'), 500
    
    # Create necessary directories
    with app.app_context():
        create_directories(app)
        db.create_all()
        
        # Create default admin user if not exists
        from services.user_service import UserService
        UserService.create_default_admin()
    
    return app


if __name__ == '__main__':
    app = create_app(os.getenv('FLASK_ENV', 'development'))
    app.run(host='0.0.0.0', port=5000, debug=True)

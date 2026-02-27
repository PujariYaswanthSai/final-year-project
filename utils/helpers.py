"""
TalentSelect Pro: Utility Helper Functions
Final Year Engineering Project
"""

import os
import json
import pandas as pd
from datetime import datetime
from werkzeug.utils import secure_filename
from typing import Dict, List


def create_directories(app):
    """
    Create necessary directories for the application.
    
    Args:
        app: Flask application instance
    """
    directories = [
        app.config['UPLOAD_FOLDER'],
        app.config['MODEL_DIR'],
        os.path.join(app.config['MODEL_DIR'], '..', 'evaluation'),
        'data',
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    # Create .gitkeep in uploads folder
    gitkeep_path = os.path.join(app.config['UPLOAD_FOLDER'], '.gitkeep')
    if not os.path.exists(gitkeep_path):
        open(gitkeep_path, 'a').close()


def allowed_file(filename: str, allowed_extensions: set) -> bool:
    """
    Check if file extension is allowed.
    
    Args:
        filename (str): File name
        allowed_extensions (set): Set of allowed extensions
        
    Returns:
        bool: True if allowed
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions


def save_uploaded_file(file, upload_folder: str) -> str:
    """
    Save uploaded file securely.
    
    Args:
        file: File object from request
        upload_folder (str): Upload directory path
        
    Returns:
        str: Saved file path
    """
    filename = secure_filename(file.filename)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    unique_filename = f"{timestamp}_{filename}"
    filepath = os.path.join(upload_folder, unique_filename)
    file.save(filepath)
    return filepath


def parse_uploaded_data(filepath: str) -> pd.DataFrame:
    """
    Parse uploaded data file to DataFrame.
    
    Args:
        filepath (str): Path to uploaded file
        
    Returns:
        pd.DataFrame: Parsed data
    """
    file_extension = filepath.rsplit('.', 1)[1].lower()
    
    if file_extension == 'csv':
        return pd.read_csv(filepath)
    elif file_extension in ['xlsx', 'xls']:
        return pd.read_excel(filepath)
    elif file_extension == 'json':
        return pd.read_json(filepath)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}")


def validate_candidate_data(data: Dict) -> tuple:
    """
    Validate candidate data.
    
    Args:
        data (dict): Candidate data
        
    Returns:
        tuple: (is_valid, errors)
    """
    required_fields = [
        'experience_years',
        'education_level',
        'technical_skills_score',
        'communication_score',
        'leadership_score'
    ]
    
    errors = []
    
    # Check required fields
    for field in required_fields:
        if field not in data or data[field] is None:
            errors.append(f"Missing required field: {field}")
    
    # Validate ranges
    if 'experience_years' in data:
        if not (0 <= float(data['experience_years']) <= 50):
            errors.append("Experience years must be between 0 and 50")
    
    if 'education_level' in data:
        if int(data['education_level']) not in [1, 2, 3]:
            errors.append("Education level must be 1 (Bachelors), 2 (Masters), or 3 (PhD)")
    
    score_fields = ['technical_skills_score', 'communication_score', 'leadership_score']
    for field in score_fields:
        if field in data:
            if not (0 <= float(data[field]) <= 10):
                errors.append(f"{field} must be between 0 and 10")
    
    return len(errors) == 0, errors


def format_datetime(dt: datetime) -> str:
    """
    Format datetime for display.
    
    Args:
        dt (datetime): Datetime object
        
    Returns:
        str: Formatted string
    """
    if dt is None:
        return ""
    return dt.strftime('%Y-%m-%d %H:%M:%S')


def calculate_confidence_level(probability: float) -> str:
    """
    Calculate confidence level from probability.
    
    Args:
        probability (float): Prediction probability
        
    Returns:
        str: Confidence level
    """
    if probability >= 0.9 or probability <= 0.1:
        return "Very High"
    elif probability >= 0.8 or probability <= 0.2:
        return "High"
    elif probability >= 0.7 or probability <= 0.3:
        return "Moderate"
    elif probability >= 0.6 or probability <= 0.4:
        return "Low"
    else:
        return "Very Low"


def export_to_csv(data: List[Dict], filename: str) -> str:
    """
    Export data to CSV file.
    
    Args:
        data (list): List of dictionaries
        filename (str): Output filename
        
    Returns:
        str: File path
    """
    df = pd.DataFrame(data)
    output_path = os.path.join('exports', filename)
    os.makedirs('exports', exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def get_education_label(level: int) -> str:
    """
    Get education level label.
    
    Args:
        level (int): Education level code
        
    Returns:
        str: Education label
    """
    labels = {
        1: "Bachelor's Degree",
        2: "Master's Degree",
        3: "PhD"
    }
    return labels.get(level, "Unknown")


class ResponseFormatter:
    """Helper class for formatting API responses."""
    
    @staticmethod
    def success(data=None, message="Success"):
        """Format success response."""
        return {
            'success': True,
            'message': message,
            'data': data
        }
    
    @staticmethod
    def error(message="An error occurred", errors=None, status_code=400):
        """Format error response."""
        return {
            'success': False,
            'message': message,
            'errors': errors or []
        }, status_code
    
    @staticmethod
    def paginated(data, page, per_page, total):
        """Format paginated response."""
        return {
            'success': True,
            'data': data,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': total,
                'pages': (total + per_page - 1) // per_page
            }
        }

"""
TalentSelect Pro: API Routes
Final Year Engineering Project
"""

from flask import Blueprint, request, jsonify, current_app, session
from flask_login import login_user, logout_user, login_required, current_user
from functools import wraps
from database.models import db, User, Candidate
from services.user_service import UserService
from services.prediction_service import PredictionService
from utils.helpers import (
    ResponseFormatter, validate_candidate_data,
    save_uploaded_file, parse_uploaded_data, allowed_file
)
import json

api_bp = Blueprint('api', __name__)


# Decorator for role-based access
def role_required(*roles):
    """Decorator to require specific roles."""
    def decorator(f):
        @wraps(f)
        @login_required
        def decorated_function(*args, **kwargs):
            if current_user.role not in roles:
                return ResponseFormatter.error(
                    "Insufficient permissions", 
                    status_code=403
                )
            return f(*args, **kwargs)
        return decorated_function
    return decorator


# ============================================================================
# Authentication Routes
# ============================================================================

@api_bp.route('/login', methods=['POST'])
def login():
    """User login endpoint."""
    data = request.get_json()
    
    username = data.get('username')
    password = data.get('password')
    
    if not username or not password:
        return ResponseFormatter.error("Username and password required")
    
    user = UserService.authenticate(username, password)
    
    if user:
        login_user(user, remember=True)
        return jsonify(ResponseFormatter.success({
            'user': {
                'id': user.id,
                'username': user.username,
                'email': user.email,
                'role': user.role
            }
        }, "Login successful"))
    else:
        return ResponseFormatter.error("Invalid credentials", status_code=401)


@api_bp.route('/logout', methods=['POST'])
@login_required
def logout():
    """User logout endpoint."""
    logout_user()
    return jsonify(ResponseFormatter.success(message="Logged out successfully"))


@api_bp.route('/me', methods=['GET'])
@login_required
def get_current_user():
    """Get current user information."""
    return jsonify(ResponseFormatter.success({
        'id': current_user.id,
        'username': current_user.username,
        'email': current_user.email,
        'role': current_user.role,
        'last_login': current_user.last_login.isoformat() if current_user.last_login else None
    }))


# ============================================================================
# User Management Routes (Admin only)
# ============================================================================

@api_bp.route('/users', methods=['GET'])
@role_required('admin')
def get_users():
    """Get all users (admin only)."""
    users = UserService.get_all_users()
    return jsonify(ResponseFormatter.success([
        {
            'id': u.id,
            'username': u.username,
            'email': u.email,
            'role': u.role,
            'is_active': u.is_active,
            'created_at': u.created_at.isoformat() if u.created_at else None
        }
        for u in users
    ]))


@api_bp.route('/users', methods=['POST'])
@role_required('admin')
def create_user():
    """Create new user (admin only)."""
    data = request.get_json()
    
    try:
        user = UserService.create_user(
            username=data.get('username'),
            email=data.get('email'),
            password=data.get('password'),
            role=data.get('role', 'viewer')
        )
        
        return jsonify(ResponseFormatter.success({
            'id': user.id,
            'username': user.username,
            'email': user.email,
            'role': user.role
        }, "User created successfully"))
    
    except ValueError as e:
        return ResponseFormatter.error(str(e))


# ============================================================================
# Candidate Routes
# ============================================================================

@api_bp.route('/candidates', methods=['GET'])
@login_required
def get_candidates():
    """Get all candidates."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    
    pagination = Candidate.query.paginate(
        page=page, per_page=per_page, error_out=False
    )
    
    candidates = [c.to_dict() for c in pagination.items]
    
    return jsonify(ResponseFormatter.paginated(
        candidates, page, per_page, pagination.total
    ))


@api_bp.route('/candidates/<int:candidate_id>', methods=['GET'])
@login_required
def get_candidate(candidate_id):
    """Get single candidate."""
    candidate = Candidate.query.get(candidate_id)
    
    if not candidate:
        return ResponseFormatter.error("Candidate not found", status_code=404)
    
    return jsonify(ResponseFormatter.success(candidate.to_dict()))


@api_bp.route('/candidates', methods=['POST'])
@role_required('admin', 'hr_manager')
def create_candidate():
    """Create new candidate."""
    data = request.get_json()
    
    # Validate data
    is_valid, errors = validate_candidate_data(data)
    if not is_valid:
        return ResponseFormatter.error("Validation failed", errors=errors)
    
    try:
        # Check if candidate with this email already exists
        existing_candidate = Candidate.query.filter_by(email=data.get('email')).first()
        
        if existing_candidate:
            # Update existing candidate with new data
            existing_candidate.name = data.get('name', existing_candidate.name)
            existing_candidate.phone = data.get('phone', existing_candidate.phone)
            existing_candidate.experience_years = float(data.get('experience_years'))
            existing_candidate.education_level = int(data.get('education_level'))
            existing_candidate.technical_skills_score = float(data.get('technical_skills_score'))
            existing_candidate.communication_score = float(data.get('communication_score'))
            existing_candidate.leadership_score = float(data.get('leadership_score'))
            existing_candidate.previous_companies = int(data.get('previous_companies', 0))
            existing_candidate.certifications = int(data.get('certifications', 0))
            existing_candidate.projects_completed = int(data.get('projects_completed', 0))
            existing_candidate.resume_text = data.get('resume_text', existing_candidate.resume_text)
            
            db.session.commit()
            
            return jsonify(ResponseFormatter.success(
                existing_candidate.to_dict(),
                "Candidate updated successfully (email already existed)"
            ))
        
        candidate = Candidate(
            name=data.get('name'),
            email=data.get('email'),
            phone=data.get('phone'),
            experience_years=float(data.get('experience_years')),
            education_level=int(data.get('education_level')),
            technical_skills_score=float(data.get('technical_skills_score')),
            communication_score=float(data.get('communication_score')),
            leadership_score=float(data.get('leadership_score')),
            previous_companies=int(data.get('previous_companies', 0)),
            certifications=int(data.get('certifications', 0)),
            projects_completed=int(data.get('projects_completed', 0)),
            resume_text=data.get('resume_text'),
            uploaded_by=current_user.id,
            source='manual'
        )
        
        db.session.add(candidate)
        db.session.commit()
        
        return jsonify(ResponseFormatter.success(
            candidate.to_dict(),
            "Candidate created successfully"
        ))
    
    except Exception as e:
        db.session.rollback()
        return ResponseFormatter.error(f"Error creating candidate: {str(e)}")


# ============================================================================
# Prediction Routes
# ============================================================================

@api_bp.route('/predict/<int:candidate_id>', methods=['POST'])
@login_required
def predict_candidate(candidate_id):
    """Make prediction for candidate."""
    data = request.get_json() or {}
    model_name = data.get('model_name', 'random_forest')
    
    if model_name not in ['random_forest', 'gradient_boosting']:
        return ResponseFormatter.error("Invalid model name")
    
    try:
        prediction_service = PredictionService(current_app.config)
        result = prediction_service.predict_candidate(
            candidate_id, current_user.id, model_name
        )
        
        return jsonify(ResponseFormatter.success(
            result, 
            "Prediction completed successfully"
        ))
    
    except ValueError as e:
        return ResponseFormatter.error(str(e), status_code=404)
    except Exception as e:
        return ResponseFormatter.error(f"Prediction failed: {str(e)}")


@api_bp.route('/predict/compare/<int:candidate_id>', methods=['POST'])
@login_required
def compare_models(candidate_id):
    """Compare predictions from both models."""
    try:
        prediction_service = PredictionService(current_app.config)
        result = prediction_service.compare_models(candidate_id, current_user.id)
        
        return jsonify(ResponseFormatter.success(
            result,
            "Model comparison completed"
        ))
    
    except ValueError as e:
        return ResponseFormatter.error(str(e), status_code=404)
    except Exception as e:
        return ResponseFormatter.error(f"Comparison failed: {str(e)}")


@api_bp.route('/explain/<int:candidate_id>', methods=['POST'])
@login_required
def explain_candidate(candidate_id):
    """Generate SHAP explanation for a candidate."""
    data = request.get_json() or {}
    model_name = data.get('model_name', 'random_forest')
    try:
        prediction_service = PredictionService(current_app.config)
        result = prediction_service.explain_candidate(candidate_id, model_name)
        return jsonify(ResponseFormatter.success(result, "Explanation generated"))
    except ValueError as e:
        return ResponseFormatter.error(str(e), status_code=404)
    except Exception as e:
        return ResponseFormatter.error(f"Explainability failed: {str(e)}")


@api_bp.route('/fairness/analyze', methods=['GET'])
@login_required
def fairness_analyze():
    """Run fairness/bias analysis using historical predictions."""
    try:
        prediction_service = PredictionService(current_app.config)
        report = prediction_service.fairness_report()
        return jsonify(ResponseFormatter.success(report, "Fairness analysis completed"))
    except ValueError as e:
        return ResponseFormatter.error(str(e), status_code=400)
    except Exception as e:
        return ResponseFormatter.error(f"Fairness analysis failed: {str(e)}")


@api_bp.route('/whatif/<int:candidate_id>', methods=['POST'])
@login_required
def whatif_simulation(candidate_id):
    """Run single feature what-if simulation."""
    data = request.get_json() or {}
    feature_name = data.get('feature_name')
    new_value = data.get('new_value')
    model_name = data.get('model_name', 'random_forest')

    if feature_name is None or new_value is None:
        return ResponseFormatter.error("feature_name and new_value are required")

    try:
        prediction_service = PredictionService(current_app.config)
        result = prediction_service.whatif_single_change(
            candidate_id, feature_name, float(new_value), model_name
        )
        return jsonify(ResponseFormatter.success(result, "What-if simulation completed"))
    except ValueError as e:
        return ResponseFormatter.error(str(e), status_code=400)
    except Exception as e:
        return ResponseFormatter.error(f"What-if simulation failed: {str(e)}")


@api_bp.route('/whatif/sensitivity/<int:candidate_id>', methods=['GET'])
@login_required
def whatif_sensitivity(candidate_id):
    """Run sensitivity analysis for a feature."""
    feature_name = request.args.get('feature_name')
    model_name = request.args.get('model_name', 'random_forest')

    if not feature_name:
        return ResponseFormatter.error("feature_name is required")

    try:
        prediction_service = PredictionService(current_app.config)
        result = prediction_service.whatif_sensitivity(
            candidate_id, feature_name, model_name
        )
        return jsonify(ResponseFormatter.success(result, "Sensitivity analysis completed"))
    except ValueError as e:
        return ResponseFormatter.error(str(e), status_code=400)
    except Exception as e:
        return ResponseFormatter.error(f"Sensitivity analysis failed: {str(e)}")


@api_bp.route('/predictions', methods=['GET'])
@login_required
def get_predictions():
    """Get prediction history."""
    limit = request.args.get('limit', 50, type=int)
    user_id = request.args.get('user_id', type=int)
    
    # Non-admin users can only see their own predictions
    if current_user.role not in ['admin', 'hr_manager']:
        user_id = current_user.id
    
    try:
        prediction_service = PredictionService(current_app.config)
        predictions = prediction_service.get_prediction_history(user_id, limit)
        
        return jsonify(ResponseFormatter.success(predictions))
    
    except Exception as e:
        return ResponseFormatter.error(f"Error fetching predictions: {str(e)}")


# ============================================================================
# File Upload Routes
# ============================================================================

@api_bp.route('/upload/candidates', methods=['POST'])
@role_required('admin', 'hr_manager')
def upload_candidates():
    """Upload candidates from file."""
    if 'file' not in request.files:
        return ResponseFormatter.error("No file provided")
    
    file = request.files['file']
    
    if file.filename == '':
        return ResponseFormatter.error("No file selected")
    
    if not allowed_file(file.filename, current_app.config['ALLOWED_EXTENSIONS']):
        return ResponseFormatter.error("Invalid file type")
    
    try:
        # Save file
        filepath = save_uploaded_file(file, current_app.config['UPLOAD_FOLDER'])
        
        # Parse file
        df = parse_uploaded_data(filepath)
        
        # Process candidates
        created_count = 0
        created_candidates = []
        errors = []
        
        updated_count = 0
        for idx, row in df.iterrows():
            try:
                email = row.get('email', f'candidate{idx}@example.com')
                name = row.get('name', f'Candidate_{idx}')
                
                # Check for existing candidate by email
                existing = Candidate.query.filter_by(email=email).first()
                
                if existing:
                    # Update existing candidate
                    existing.name = name
                    existing.phone = row.get('phone', existing.phone)
                    existing.experience_years = float(row['experience_years'])
                    existing.education_level = int(row['education_level'])
                    existing.technical_skills_score = float(row['technical_skills_score'])
                    existing.communication_score = float(row['communication_score'])
                    existing.leadership_score = float(row['leadership_score'])
                    existing.previous_companies = int(row.get('previous_companies', 0))
                    existing.certifications = int(row.get('certifications', 0))
                    existing.projects_completed = int(row.get('projects_completed', 0))
                    created_candidates.append({
                        'id': existing.id,
                        'name': existing.name
                    })
                    updated_count += 1
                else:
                    # Create new candidate
                    candidate = Candidate(
                        name=name,
                        email=email,
                        phone=row.get('phone'),
                        experience_years=float(row['experience_years']),
                        education_level=int(row['education_level']),
                        technical_skills_score=float(row['technical_skills_score']),
                        communication_score=float(row['communication_score']),
                        leadership_score=float(row['leadership_score']),
                        previous_companies=int(row.get('previous_companies', 0)),
                        certifications=int(row.get('certifications', 0)),
                        projects_completed=int(row.get('projects_completed', 0)),
                        uploaded_by=current_user.id,
                        source='bulk'
                    )
                    db.session.add(candidate)
                    db.session.flush()
                    created_candidates.append({
                        'id': candidate.id,
                        'name': candidate.name
                    })
                    created_count += 1
            
            except Exception as e:
                db.session.rollback()
                errors.append(f"Row {idx + 1}: {str(e)}")
        
        db.session.commit()
        
        return jsonify(ResponseFormatter.success({
            'created': created_count,
            'updated': updated_count,
            'created_candidates': created_candidates,
            'errors': errors,
            'total_rows': len(df)
        }, f"Successfully processed {created_count + updated_count} candidates ({created_count} new, {updated_count} updated)"))
    
    except Exception as e:
        db.session.rollback()
        return ResponseFormatter.error(f"Upload failed: {str(e)}")


# ============================================================================
# Statistics and Analytics Routes
# ============================================================================

@api_bp.route('/stats/overview', methods=['GET'])
@login_required
def get_overview_stats():
    """Get overview statistics."""
    from database.models import Prediction
    
    total_candidates = Candidate.query.count()
    total_predictions = Prediction.query.count()
    
    # Recent predictions
    recent_predictions = Prediction.query.filter_by(prediction=1).count()
    rejection_count = Prediction.query.filter_by(prediction=0).count()
    
    acceptance_rate = (
        recent_predictions / total_predictions * 100 
        if total_predictions > 0 else 0
    )
    
    return jsonify(ResponseFormatter.success({
        'total_candidates': total_candidates,
        'total_predictions': total_predictions,
        'acceptances': recent_predictions,
        'rejections': rejection_count,
        'acceptance_rate': round(acceptance_rate, 2)
    }))


# ============================================================================
# Health Check
# ============================================================================

@api_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'service': 'TalentSelect Pro API',
        'version': '1.0.0'
    })

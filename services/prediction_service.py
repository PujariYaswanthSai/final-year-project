"""
TalentSelect Pro: Prediction Service
Final Year Engineering Project
"""

from database.models import db, Candidate, Prediction, ActivityLog
from ml.prediction import MLPredictor
from explainability.shap_explainer import ExplainabilityEngine
from simulation.whatif import WhatIfSimulator
from datetime import datetime
import pandas as pd
import json
import os


class PredictionService:
    """Service layer for prediction operations."""
    
    def __init__(self, config):
        """
        Initialize prediction service.
        
        Args:
            config: Application configuration
        """
        self.config = config
        self.predictor = None
        self.explainer = None
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize ML models and explainer."""
        try:
            model_dir = self.config['MODEL_DIR'] if isinstance(self.config, dict) else self.config.MODEL_DIR
            self.predictor = MLPredictor(model_dir)
            print("ML Predictor initialized successfully.")

            # Initialize SHAP explainer using the Random Forest model by default
            try:
                self.explainer = ExplainabilityEngine(
                    self.predictor.rf_model,
                    self.predictor.scaler,
                    self.predictor.feature_names
                )
                print("SHAP Explainer initialized successfully.")
            except Exception as explainer_error:
                print(f"Warning: Could not initialize SHAP Explainer: {explainer_error}")
        except Exception as e:
            print(f"Warning: Could not initialize ML Predictor: {e}")
            print("Models need to be trained first.")

    def _get_candidate_features(self, candidate_id: int) -> dict:
        """Fetch candidate and return feature dict."""
        candidate = Candidate.query.get(candidate_id)
        if not candidate:
            raise ValueError("Candidate not found")
        return {
            'experience_years': candidate.experience_years,
            'education_level': candidate.education_level,
            'technical_skills_score': candidate.technical_skills_score,
            'communication_score': candidate.communication_score,
            'leadership_score': candidate.leadership_score,
            'previous_companies': candidate.previous_companies,
            'certifications': candidate.certifications,
            'projects_completed': candidate.projects_completed
        }, candidate

    def _get_model(self, model_name: str):
        """Return underlying model by name."""
        if model_name == 'random_forest':
            return self.predictor.rf_model
        if model_name == 'gradient_boosting':
            return self.predictor.gb_model
        raise ValueError("Invalid model name")
    
    def predict_candidate(self, candidate_id, user_id, model_name='random_forest'):
        """
        Make prediction for a candidate.
        
        Args:
            candidate_id (int): Candidate ID
            user_id (int): User ID making prediction
            model_name (str): Model to use
            
        Returns:
            dict: Prediction results
        """
        if not self.predictor:
            # Attempt lazy re-initialization
            self._initialize_models()
            if not self.predictor:
                raise Exception("ML models not initialized. Train models first.")
        
        # Get candidate
        candidate_data, candidate = self._get_candidate_features(candidate_id)
        
        # Make prediction
        result = self.predictor.predict(candidate_data, model_name)
        
        # Get explanation if explainer available
        explanation = None
        if self.explainer:
            try:
                explanation = self.explainer.explain_instance(candidate_data)
            except Exception as e:
                print(f"Warning: Could not generate explanation: {e}")
        
        # Save prediction to database
        prediction = Prediction(
            candidate_id=candidate_id,
            user_id=user_id,
            model_name=model_name,
            prediction=result['prediction'],
            probability_accept=result['probability_accept'],
            probability_reject=result['probability_reject']
        )
        
        if explanation:
            prediction.shap_values = json.dumps(explanation['shap_values'])
            prediction.feature_importance = json.dumps(
                [feat for feat in explanation['feature_importance'][:5]]
            )
            prediction.top_reasons = json.dumps(explanation['top_reasons'])
        
        db.session.add(prediction)
        
        # Log activity
        activity = ActivityLog(
            user_id=user_id,
            action_type='predict',
            action_description=f'Prediction for candidate {candidate.name}',
            entity_type='prediction',
            entity_id=prediction.id
        )
        db.session.add(activity)
        
        db.session.commit()
        
        return {
            'prediction_id': prediction.id,
            'candidate': candidate.to_dict(),
            'prediction': result,
            'explanation': explanation
        }
    
    def get_prediction_history(self, user_id=None, limit=50):
        """
        Get prediction history.
        
        Args:
            user_id (int): Filter by user ID (optional)
            limit (int): Maximum results
            
        Returns:
            list: Prediction records
        """
        query = Prediction.query
        
        if user_id:
            query = query.filter_by(user_id=user_id)
        
        predictions = query.order_by(Prediction.predicted_at.desc()).limit(limit).all()
        
        return [pred.to_dict() for pred in predictions]
    
    def compare_models(self, candidate_id, user_id):
        """
        Compare predictions from both models.
        
        Args:
            candidate_id (int): Candidate ID
            user_id (int): User ID
            
        Returns:
            dict: Comparison results
        """
        if not self.predictor:
            self._initialize_models()
            if not self.predictor:
                raise Exception("ML models not initialized")
        
        candidate = Candidate.query.get(candidate_id)
        if not candidate:
            raise ValueError("Candidate not found")
        
        candidate_data = {
            'experience_years': candidate.experience_years,
            'education_level': candidate.education_level,
            'technical_skills_score': candidate.technical_skills_score,
            'communication_score': candidate.communication_score,
            'leadership_score': candidate.leadership_score,
            'previous_companies': candidate.previous_companies,
            'certifications': candidate.certifications,
            'projects_completed': candidate.projects_completed
        }
        
        comparison = self.predictor.compare_models(candidate_data)
        
        return comparison

    def explain_candidate(self, candidate_id: int, model_name: str = 'random_forest') -> dict:
        """Generate SHAP-based explanation for a candidate."""
        if not self.predictor:
            self._initialize_models()
            if not self.predictor:
                raise Exception("ML models not initialized")

        candidate_data, candidate = self._get_candidate_features(candidate_id)
        model = self._get_model(model_name)

        explainer = ExplainabilityEngine(
            model,
            self.predictor.scaler,
            self.predictor.feature_names
        )

        explanation = explainer.explain_instance(candidate_data)

        return {
            'candidate': candidate.to_dict(),
            'model_name': model_name,
            'explanation': explanation
        }

    def fairness_report(self) -> dict:
        """Generate fairness analysis using historical predictions."""
        from fairness.bias_detector import FairnessAnalyzer
        from database.models import Prediction

        # Join predictions with candidate features
        records = []
        query = db.session.query(Prediction, Candidate).join(
            Candidate, Prediction.candidate_id == Candidate.id
        )

        for pred, cand in query.all():
            records.append({
                'prediction': pred.prediction,
                'probability_accept': pred.probability_accept,
                'experience_years': cand.experience_years,
                'education_level': cand.education_level,
                'technical_skills_score': cand.technical_skills_score,
                'communication_score': cand.communication_score,
                'leadership_score': cand.leadership_score,
                'previous_companies': cand.previous_companies,
                'certifications': cand.certifications,
                'projects_completed': cand.projects_completed
            })

        if not records:
            raise ValueError("No prediction records available for fairness analysis")

        df = pd.DataFrame(records)
        analyzer = FairnessAnalyzer(self.config)
        return analyzer.analyze_fairness(df)

    def whatif_single_change(
        self,
        candidate_id: int,
        feature_name: str,
        new_value: float,
        model_name: str = 'random_forest'
    ) -> dict:
        """Run a single feature-change what-if simulation."""
        if not self.predictor:
            self._initialize_models()
            if not self.predictor:
                raise Exception("ML models not initialized")

        candidate_data, _ = self._get_candidate_features(candidate_id)
        model = self._get_model(model_name)

        explainer = ExplainabilityEngine(
            model,
            self.predictor.scaler,
            self.predictor.feature_names
        )
        simulator = WhatIfSimulator(self.predictor, explainer)

        return simulator.simulate_single_feature_change(
            candidate_data, feature_name, new_value, model_name
        )

    def whatif_sensitivity(
        self,
        candidate_id: int,
        feature_name: str,
        model_name: str = 'random_forest'
    ) -> dict:
        """Run sensitivity analysis for a feature."""
        if not self.predictor:
            self._initialize_models()
            if not self.predictor:
                raise Exception("ML models not initialized")

        candidate_data, _ = self._get_candidate_features(candidate_id)
        model = self._get_model(model_name)

        explainer = ExplainabilityEngine(
            model,
            self.predictor.scaler,
            self.predictor.feature_names
        )
        simulator = WhatIfSimulator(self.predictor, explainer)

        return simulator.sensitivity_analysis(
            candidate_data, feature_name, model_name=model_name
        )

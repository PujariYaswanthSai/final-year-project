"""
TalentSelect Pro: ML Prediction Module
Final Year Engineering Project

This module handles prediction on new candidates using trained models.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


class MLPredictor:
    """
    Machine Learning predictor for candidate evaluation.
    
    Loads trained models and performs predictions with probability estimates.
    """
    
    def __init__(self, model_dir):
        """
        Initialize predictor by loading trained models.
        
        Args:
            model_dir (str): Directory containing trained models
        """
        self.model_dir = model_dir
        self.rf_model = None
        self.gb_model = None
        self.scaler = None
        self.feature_names = None
        
        self.load_models()
    
    def load_models(self):
        """Load all required models and preprocessing objects."""
        try:
            self.rf_model = joblib.load(
                os.path.join(self.model_dir, 'random_forest_model.joblib')
            )
            self.gb_model = joblib.load(
                os.path.join(self.model_dir, 'gradient_boosting_model.joblib')
            )
            self.scaler = joblib.load(
                os.path.join(self.model_dir, 'scaler.joblib')
            )
            self.feature_names = joblib.load(
                os.path.join(self.model_dir, 'feature_names.joblib')
            )
            print("Models loaded successfully.")
        except Exception as e:
            raise Exception(f"Error loading models: {str(e)}")
    
    def prepare_features(self, candidate_data: Dict) -> np.ndarray:
        """
        Prepare features from candidate data.
        
        Args:
            candidate_data (dict): Dictionary containing candidate features
            
        Returns:
            np.ndarray: Prepared feature array
        """
        features = []
        for feature_name in self.feature_names:
            if feature_name not in candidate_data:
                raise ValueError(f"Missing required feature: {feature_name}")
            features.append(candidate_data[feature_name])
        
        return np.array(features).reshape(1, -1)
    
    def predict(self, candidate_data: Dict, model_name: str = 'random_forest') -> Dict:
        """
        Make prediction for a single candidate.
        
        Args:
            candidate_data (dict): Candidate features
            model_name (str): Model to use ('random_forest' or 'gradient_boosting')
            
        Returns:
            dict: Prediction results with probabilities
        """
        # Select model
        model = self.rf_model if model_name == 'random_forest' else self.gb_model
        
        # Prepare features
        X = self.prepare_features(candidate_data)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        prediction = model.predict(X_scaled)[0]
        probabilities = model.predict_proba(X_scaled)[0]
        
        return {
            'prediction': int(prediction),
            'prediction_label': 'Accept' if prediction == 1 else 'Reject',
            'probability_reject': float(probabilities[0]),
            'probability_accept': float(probabilities[1]),
            'confidence': float(max(probabilities)),
            'model_used': model_name
        }
    
    def predict_batch(self, candidates: List[Dict], model_name: str = 'random_forest') -> List[Dict]:
        """
        Make predictions for multiple candidates.
        
        Args:
            candidates (list): List of candidate feature dictionaries
            model_name (str): Model to use
            
        Returns:
            list: List of prediction results
        """
        results = []
        for candidate in candidates:
            try:
                result = self.predict(candidate, model_name)
                result['candidate_id'] = candidate.get('id', None)
                results.append(result)
            except Exception as e:
                results.append({
                    'candidate_id': candidate.get('id', None),
                    'error': str(e)
                })
        
        return results
    
    def compare_models(self, candidate_data: Dict) -> Dict:
        """
        Compare predictions from both models.
        
        Args:
            candidate_data (dict): Candidate features
            
        Returns:
            dict: Comparison of both model predictions
        """
        rf_result = self.predict(candidate_data, 'random_forest')
        gb_result = self.predict(candidate_data, 'gradient_boosting')
        
        return {
            'random_forest': rf_result,
            'gradient_boosting': gb_result,
            'agreement': rf_result['prediction'] == gb_result['prediction'],
            'probability_difference': abs(
                rf_result['probability_accept'] - gb_result['probability_accept']
            )
        }

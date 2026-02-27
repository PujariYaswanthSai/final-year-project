"""
TalentSelect Pro: Explainability Module using SHAP
Final Year Engineering Project

This module provides explainable AI capabilities using SHAP
(SHapley Additive exPlanations) for transparent decision-making.

Key Features:
- Global feature importance
- Local (instance-level) explanations
- Visual explanation generation
- Interpretable reason generation
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib
from typing import Dict, List, Tuple
import base64
from io import BytesIO


class ExplainabilityEngine:
    """
    SHAP-based explainability engine for ML model predictions.
    
    Provides both global and local explanations for model decisions,
    essential for academic transparency and ethical AI deployment.
    """
    
    def __init__(self, model, scaler, feature_names, background_data=None):
        """
        Initialize explainability engine.
        
        Args:
            model: Trained ML model
            scaler: Fitted StandardScaler
            feature_names (list): Names of features
            background_data (np.ndarray): Background data for SHAP (optional)
        """
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
        self.background_data = background_data
        self.explainer = None
        
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize SHAP explainer based on model type."""
        try:
            # Use TreeExplainer for tree-based models (faster and exact)
            self.explainer = shap.TreeExplainer(self.model)
            print("SHAP TreeExplainer initialized successfully.")
        except Exception as e:
            print(f"TreeExplainer initialization failed: {e}")
            # Fallback to KernelExplainer if TreeExplainer fails
            if self.background_data is not None:
                background_scaled = self.scaler.transform(self.background_data)
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba,
                    background_scaled
                )
                print("SHAP KernelExplainer initialized as fallback.")
            else:
                raise Exception("Cannot initialize SHAP explainer without background data.")
    
    def get_shap_values(self, X):
        """
        Calculate SHAP values for given instances.
        
        Args:
            X (np.ndarray): Feature array
            
        Returns:
            np.ndarray: SHAP values
        """
        X_scaled = self.scaler.transform(X)
        shap_values = self.explainer.shap_values(X_scaled)
        
        # For binary classification, get SHAP values for positive class
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            # SHAP >= 0.50 returns shape (n_samples, n_features, n_classes)
            shap_values = shap_values[:, :, 1]
        
        return shap_values
    
    def explain_instance(self, candidate_data: Dict) -> Dict:
        """
        Generate local explanation for a single candidate.
        
        Args:
            candidate_data (dict): Candidate features
            
        Returns:
            dict: Explanation with SHAP values and interpretations
        """
        # Prepare features
        X = np.array([candidate_data[name] for name in self.feature_names]).reshape(1, -1)
        
        # Get SHAP values
        shap_values = self.get_shap_values(X)[0]
        
        # Get base value (expected value)
        if hasattr(self.explainer, 'expected_value'):
            base_value = self.explainer.expected_value
            if isinstance(base_value, (list, np.ndarray)) and len(base_value) > 1:
                base_value = base_value[1]
        else:
            base_value = 0.5
        
        # Create feature importance ranking
        feature_importance = []
        for i, (feature, shap_val, actual_val) in enumerate(
            zip(self.feature_names, shap_values, X[0])
        ):
            feature_importance.append({
                'feature': feature,
                'shap_value': float(shap_val),
                'actual_value': float(actual_val),
                'impact': 'positive' if shap_val > 0 else 'negative',
                'abs_importance': abs(float(shap_val))
            })
        
        # Sort by absolute importance
        feature_importance.sort(key=lambda x: x['abs_importance'], reverse=True)
        
        # Generate human-readable reasons
        reasons = self._generate_reasons(feature_importance[:5])
        
        return {
            'base_value': float(base_value),
            'shap_values': {
                feature: float(shap_val) 
                for feature, shap_val in zip(self.feature_names, shap_values)
            },
            'feature_importance': feature_importance,
            'top_reasons': reasons,
            'prediction_explanation': self._create_prediction_explanation(
                feature_importance, base_value
            )
        }
    
    def _generate_reasons(self, top_features: List[Dict]) -> List[str]:
        """
        Generate human-readable reasons from SHAP values.
        
        Args:
            top_features (list): Top influential features
            
        Returns:
            list: Human-readable explanation strings
        """
        reasons = []
        
        feature_descriptions = {
            'experience_years': 'years of experience',
            'education_level': 'education level',
            'technical_skills_score': 'technical skills',
            'communication_score': 'communication skills',
            'leadership_score': 'leadership abilities',
            'previous_companies': 'work history diversity',
            'certifications': 'professional certifications',
            'projects_completed': 'project experience'
        }
        
        for feat in top_features:
            feature_name = feat['feature']
            shap_value = feat['shap_value']
            actual_value = feat['actual_value']
            
            description = feature_descriptions.get(feature_name, feature_name)
            
            if shap_value > 0:
                reason = f"Strong {description} (score: {actual_value:.1f}) increases acceptance likelihood"
            else:
                reason = f"Relatively weak {description} (score: {actual_value:.1f}) decreases acceptance likelihood"
            
            reasons.append(reason)
        
        return reasons
    
    def _create_prediction_explanation(self, feature_importance: List[Dict], base_value: float) -> str:
        """
        Create comprehensive prediction explanation.
        
        Args:
            feature_importance (list): Sorted feature importance
            base_value (float): Base prediction value
            
        Returns:
            str: Detailed explanation
        """
        top_positive = [f for f in feature_importance if f['shap_value'] > 0][:3]
        top_negative = [f for f in feature_importance if f['shap_value'] < 0][:3]
        
        explanation = "Prediction Analysis:\n\n"
        
        if top_positive:
            explanation += "Positive Factors:\n"
            for feat in top_positive:
                explanation += f"  • {feat['feature']}: {feat['actual_value']:.2f} "
                explanation += f"(impact: +{feat['shap_value']:.3f})\n"
        
        if top_negative:
            explanation += "\nNegative Factors:\n"
            for feat in top_negative:
                explanation += f"  • {feat['feature']}: {feat['actual_value']:.2f} "
                explanation += f"(impact: {feat['shap_value']:.3f})\n"
        
        return explanation
    
    def get_global_importance(self, X_sample=None) -> Dict:
        """
        Calculate global feature importance across dataset.
        
        Args:
            X_sample (np.ndarray): Sample of data for analysis
            
        Returns:
            dict: Global importance metrics
        """
        if X_sample is None and self.background_data is not None:
            X_sample = self.background_data
        
        if X_sample is None:
            raise ValueError("No data available for global importance calculation")
        
        # Get SHAP values for sample
        shap_values = self.get_shap_values(X_sample)
        
        # Calculate mean absolute SHAP values
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        # Create importance ranking
        importance_dict = {
            feature: float(importance)
            for feature, importance in zip(self.feature_names, mean_abs_shap)
        }
        
        # Sort by importance
        sorted_importance = dict(
            sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        )
        
        return {
            'feature_importance': sorted_importance,
            'top_features': list(sorted_importance.keys())[:5],
            'sample_size': len(X_sample)
        }
    
    def plot_waterfall(self, candidate_data: Dict, save_path: str = None) -> str:
        """
        Generate SHAP waterfall plot for single prediction.
        
        Args:
            candidate_data (dict): Candidate features
            save_path (str): Path to save plot
            
        Returns:
            str: Base64 encoded image or file path
        """
        X = np.array([candidate_data[name] for name in self.feature_names]).reshape(1, -1)
        shap_values = self.get_shap_values(X)[0]
        
        # Get base value
        if hasattr(self.explainer, 'expected_value'):
            base_value = self.explainer.expected_value
            if isinstance(base_value, list):
                base_value = base_value[1]
        else:
            base_value = 0.5
        
        # Create explanation object
        explanation = shap.Explanation(
            values=shap_values,
            base_values=base_value,
            data=X[0],
            feature_names=self.feature_names
        )
        
        # Generate plot
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(explanation, show=False)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        else:
            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode()
            plt.close()
            return f"data:image/png;base64,{image_base64}"
    
    def plot_bar(self, X_sample, save_path: str = None) -> str:
        """
        Generate SHAP bar plot for global importance.
        
        Args:
            X_sample (np.ndarray): Sample data
            save_path (str): Path to save plot
            
        Returns:
            str: Base64 encoded image or file path
        """
        shap_values = self.get_shap_values(X_sample)
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values, X_sample,
            feature_names=self.feature_names,
            plot_type='bar',
            show=False
        )
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        else:
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode()
            plt.close()
            return f"data:image/png;base64,{image_base64}"


def load_explainer(model_path: str, background_data_path: str = None):
    """
    Load trained model and create explainer.
    
    Args:
        model_path (str): Path to trained model directory
        background_data_path (str): Path to background data CSV
        
    Returns:
        ExplainabilityEngine: Initialized explainer
    """
    model = joblib.load(os.path.join(model_path, 'random_forest_model.joblib'))
    scaler = joblib.load(os.path.join(model_path, 'scaler.joblib'))
    feature_names = joblib.load(os.path.join(model_path, 'feature_names.joblib'))
    
    background_data = None
    if background_data_path and os.path.exists(background_data_path):
        df = pd.read_csv(background_data_path)
        background_data = df[feature_names].values[:100]  # Use first 100 samples
    
    return ExplainabilityEngine(model, scaler, feature_names, background_data)

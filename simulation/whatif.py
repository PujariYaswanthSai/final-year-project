"""
TalentSelect Pro: What-If Simulation Module
Final Year Engineering Project

This module enables what-if analysis and sensitivity testing
for recruitment predictions.

Key Features:
- Feature modification simulation
- Prediction probability tracking
- Sensitivity analysis
- Impact visualization
- Counterfactual explanations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import copy
import base64
from io import BytesIO


class WhatIfSimulator:
    """
    What-if simulation engine for analyzing prediction sensitivity
    to feature changes.
    
    Enables HR professionals to understand how changes in candidate
    attributes would affect hiring recommendations.
    """
    
    def __init__(self, predictor, explainer):
        """
        Initialize simulator with predictor and explainer.
        
        Args:
            predictor: ML predictor instance
            explainer: Explainability engine instance
        """
        self.predictor = predictor
        self.explainer = explainer
        self.feature_names = predictor.feature_names
        
        # Define feature ranges and constraints
        self.feature_ranges = {
            'experience_years': (0, 30),
            'education_level': (1, 3),  # 1=Bachelors, 2=Masters, 3=PhD
            'technical_skills_score': (0, 10),
            'communication_score': (0, 10),
            'leadership_score': (0, 10),
            'previous_companies': (0, 10),
            'certifications': (0, 20),
            'projects_completed': (0, 50)
        }
    
    def simulate_single_feature_change(
        self,
        original_data: Dict,
        feature_name: str,
        new_value: float,
        model_name: str = 'random_forest'
    ) -> Dict:
        """
        Simulate change in a single feature.
        
        Args:
            original_data (dict): Original candidate data
            feature_name (str): Feature to modify
            new_value (float): New feature value
            model_name (str): Model to use for prediction
            
        Returns:
            dict: Simulation results
        """
        if feature_name not in self.feature_names:
            raise ValueError(f"Invalid feature name: {feature_name}")
        
        # Validate new value
        if feature_name in self.feature_ranges:
            min_val, max_val = self.feature_ranges[feature_name]
            if not (min_val <= new_value <= max_val):
                raise ValueError(
                    f"{feature_name} must be between {min_val} and {max_val}"
                )
        
        # Get original prediction
        original_prediction = self.predictor.predict(original_data, model_name)
        
        # Create modified data
        modified_data = copy.deepcopy(original_data)
        modified_data[feature_name] = new_value
        
        # Get modified prediction
        modified_prediction = self.predictor.predict(modified_data, model_name)
        
        # Calculate changes
        probability_change = (
            modified_prediction['probability_accept'] - 
            original_prediction['probability_accept']
        )
        
        prediction_changed = (
            original_prediction['prediction'] != 
            modified_prediction['prediction']
        )
        
        # Get explanations for both scenarios
        original_explanation = self.explainer.explain_instance(original_data)
        modified_explanation = self.explainer.explain_instance(modified_data)
        
        return {
            'feature_changed': feature_name,
            'original_value': original_data[feature_name],
            'new_value': new_value,
            'value_change': new_value - original_data[feature_name],
            'original_prediction': original_prediction,
            'modified_prediction': modified_prediction,
            'probability_change': probability_change,
            'prediction_changed': prediction_changed,
            'original_explanation': original_explanation,
            'modified_explanation': modified_explanation,
            'impact_assessment': self._assess_impact(probability_change)
        }
    
    def _assess_impact(self, probability_change: float) -> str:
        """
        Assess the impact of feature change.
        
        Args:
            probability_change (float): Change in acceptance probability
            
        Returns:
            str: Impact assessment
        """
        abs_change = abs(probability_change)
        
        if abs_change >= 0.3:
            magnitude = "Very High"
        elif abs_change >= 0.2:
            magnitude = "High"
        elif abs_change >= 0.1:
            magnitude = "Moderate"
        elif abs_change >= 0.05:
            magnitude = "Low"
        else:
            magnitude = "Negligible"
        
        direction = "Positive" if probability_change > 0 else "Negative"
        
        return f"{magnitude} {direction} Impact ({probability_change:+.2%})"
    
    def sensitivity_analysis(
        self,
        original_data: Dict,
        feature_name: str,
        num_points: int = 10,
        model_name: str = 'random_forest'
    ) -> Dict:
        """
        Perform sensitivity analysis by varying a feature across its range.
        
        Args:
            original_data (dict): Original candidate data
            feature_name (str): Feature to analyze
            num_points (int): Number of points to sample
            model_name (str): Model to use
            
        Returns:
            dict: Sensitivity analysis results
        """
        if feature_name not in self.feature_ranges:
            raise ValueError(f"Cannot perform sensitivity analysis on {feature_name}")
        
        min_val, max_val = self.feature_ranges[feature_name]
        
        # Generate test values
        if feature_name == 'education_level':
            # Discrete values for education
            test_values = [1, 2, 3]
        else:
            test_values = np.linspace(min_val, max_val, num_points)
        
        results = []
        for value in test_values:
            modified_data = copy.deepcopy(original_data)
            modified_data[feature_name] = float(value)
            
            prediction = self.predictor.predict(modified_data, model_name)
            
            results.append({
                'value': float(value),
                'probability_accept': prediction['probability_accept'],
                'prediction': prediction['prediction']
            })
        
        # Find optimal value (highest acceptance probability)
        optimal = max(results, key=lambda x: x['probability_accept'])
        
        return {
            'feature_name': feature_name,
            'original_value': original_data[feature_name],
            'test_values': [r['value'] for r in results],
            'probabilities': [r['probability_accept'] for r in results],
            'predictions': [r['prediction'] for r in results],
            'optimal_value': optimal['value'],
            'optimal_probability': optimal['probability_accept'],
            'improvement_potential': optimal['probability_accept'] - 
                                   self.predictor.predict(original_data, model_name)['probability_accept']
        }
    
    def multi_feature_simulation(
        self,
        original_data: Dict,
        feature_changes: Dict[str, float],
        model_name: str = 'random_forest'
    ) -> Dict:
        """
        Simulate changes to multiple features simultaneously.
        
        Args:
            original_data (dict): Original candidate data
            feature_changes (dict): Dictionary of feature: new_value pairs
            model_name (str): Model to use
            
        Returns:
            dict: Multi-feature simulation results
        """
        # Validate all changes
        for feature_name, new_value in feature_changes.items():
            if feature_name not in self.feature_names:
                raise ValueError(f"Invalid feature: {feature_name}")
            
            if feature_name in self.feature_ranges:
                min_val, max_val = self.feature_ranges[feature_name]
                if not (min_val <= new_value <= max_val):
                    raise ValueError(
                        f"{feature_name} must be between {min_val} and {max_val}"
                    )
        
        # Get original prediction
        original_prediction = self.predictor.predict(original_data, model_name)
        
        # Create modified data
        modified_data = copy.deepcopy(original_data)
        modified_data.update(feature_changes)
        
        # Get modified prediction
        modified_prediction = self.predictor.predict(modified_data, model_name)
        
        # Calculate individual feature contributions
        individual_impacts = {}
        for feature_name, new_value in feature_changes.items():
            single_change_data = copy.deepcopy(original_data)
            single_change_data[feature_name] = new_value
            single_prediction = self.predictor.predict(single_change_data, model_name)
            
            individual_impacts[feature_name] = {
                'original_value': original_data[feature_name],
                'new_value': new_value,
                'individual_impact': single_prediction['probability_accept'] - 
                                   original_prediction['probability_accept']
            }
        
        return {
            'features_changed': list(feature_changes.keys()),
            'original_prediction': original_prediction,
            'modified_prediction': modified_prediction,
            'total_probability_change': modified_prediction['probability_accept'] - 
                                       original_prediction['probability_accept'],
            'prediction_changed': original_prediction['prediction'] != modified_prediction['prediction'],
            'individual_impacts': individual_impacts,
            'synergy_effect': self._calculate_synergy(individual_impacts, 
                                                      modified_prediction['probability_accept'],
                                                      original_prediction['probability_accept'])
        }
    
    def _calculate_synergy(
        self,
        individual_impacts: Dict,
        actual_total_change: float,
        original_prob: float
    ) -> Dict:
        """
        Calculate synergy effect of multiple feature changes.
        
        Args:
            individual_impacts (dict): Individual feature impacts
            actual_total_change (float): Actual total probability change
            original_prob (float): Original probability
            
        Returns:
            dict: Synergy analysis
        """
        sum_individual = sum(imp['individual_impact'] for imp in individual_impacts.values())
        synergy = actual_total_change - sum_individual
        
        return {
            'expected_change': sum_individual,
            'actual_change': actual_total_change,
            'synergy_value': synergy,
            'has_synergy': abs(synergy) > 0.01,
            'synergy_type': 'positive' if synergy > 0 else 'negative' if synergy < 0 else 'none'
        }
    
    def plot_sensitivity_curve(
        self,
        sensitivity_results: Dict,
        save_path: str = None
    ) -> str:
        """
        Plot sensitivity analysis curve.
        
        Args:
            sensitivity_results (dict): Results from sensitivity_analysis
            save_path (str): Path to save plot
            
        Returns:
            str: Base64 encoded image or file path
        """
        plt.figure(figsize=(10, 6))
        
        test_values = sensitivity_results['test_values']
        probabilities = sensitivity_results['probabilities']
        original_value = sensitivity_results['original_value']
        optimal_value = sensitivity_results['optimal_value']
        
        # Plot curve
        plt.plot(test_values, probabilities, 'b-', linewidth=2, label='Acceptance Probability')
        
        # Mark original value
        original_idx = min(range(len(test_values)), 
                          key=lambda i: abs(test_values[i] - original_value))
        plt.plot(original_value, probabilities[original_idx], 'ro', 
                markersize=10, label=f'Original ({original_value:.1f})')
        
        # Mark optimal value
        optimal_idx = min(range(len(test_values)), 
                         key=lambda i: abs(test_values[i] - optimal_value))
        plt.plot(optimal_value, probabilities[optimal_idx], 'go', 
                markersize=10, label=f'Optimal ({optimal_value:.1f})')
        
        plt.xlabel(sensitivity_results['feature_name'].replace('_', ' ').title(), fontsize=12)
        plt.ylabel('Acceptance Probability', fontsize=12)
        plt.title(f'Sensitivity Analysis: {sensitivity_results["feature_name"]}', 
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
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
    
    def generate_improvement_suggestions(
        self,
        original_data: Dict,
        target_probability: float = 0.7,
        model_name: str = 'random_forest'
    ) -> List[Dict]:
        """
        Generate suggestions for improving acceptance probability.
        
        Args:
            original_data (dict): Original candidate data
            target_probability (float): Target acceptance probability
            model_name (str): Model to use
            
        Returns:
            list: Improvement suggestions
        """
        current_prediction = self.predictor.predict(original_data, model_name)
        current_prob = current_prediction['probability_accept']
        
        if current_prob >= target_probability:
            return [{
                'message': 'Candidate already meets target probability',
                'current_probability': current_prob,
                'target_probability': target_probability
            }]
        
        suggestions = []
        
        # Analyze each feature
        for feature_name in self.feature_names:
            if feature_name not in self.feature_ranges:
                continue
            
            # Perform quick sensitivity analysis
            sensitivity = self.sensitivity_analysis(original_data, feature_name, 
                                                   num_points=5, model_name=model_name)
            
            if sensitivity['improvement_potential'] > 0.05:  # Significant improvement
                suggestions.append({
                    'feature': feature_name,
                    'current_value': original_data[feature_name],
                    'suggested_value': sensitivity['optimal_value'],
                    'improvement_potential': sensitivity['improvement_potential'],
                    'priority': 'high' if sensitivity['improvement_potential'] > 0.15 else 'medium'
                })
        
        # Sort by improvement potential
        suggestions.sort(key=lambda x: x['improvement_potential'], reverse=True)
        
        return suggestions[:5]  # Top 5 suggestions

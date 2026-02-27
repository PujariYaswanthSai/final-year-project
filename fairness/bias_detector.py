"""
TalentSelect Pro: Bias Detection and Fairness Analysis Module
Final Year Engineering Project

This module implements fairness metrics and bias detection to ensure
equitable AI-based recruitment decisions across different demographic groups.

Key Features:
- Disparate Impact Analysis (80% rule)
- Selection rate comparison across groups
- Fairness metrics calculation
- Bias report generation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
from collections import defaultdict
import base64
from io import BytesIO


class FairnessAnalyzer:
    """
    Fairness and bias detection analyzer for recruitment predictions.
    
    Implements academic standards for algorithmic fairness assessment
    including disparate impact ratio and statistical parity analysis.
    """
    
    def __init__(self, config):
        """
        Initialize fairness analyzer.
        
        Args:
            config: Configuration object with bias detection parameters
        """
        self.config = config
        bias_config = config['BIAS_CONFIG'] if isinstance(config, dict) else config.BIAS_CONFIG
        self.bias_threshold = bias_config['threshold']
        self.protected_attributes = bias_config['protected_attributes']
        self.groups = bias_config['groups']
    
    def categorize_experience(self, years: float) -> str:
        """
        Categorize experience into groups.
        
        Args:
            years (float): Years of experience
            
        Returns:
            str: Experience category
        """
        for category, (min_years, max_years) in self.groups['experience_years'].items():
            if min_years <= years < max_years:
                return category
        return 'high'
    
    def categorize_education(self, level: int) -> str:
        """
        Categorize education level.
        
        Args:
            level (int): Education level (1, 2, or 3)
            
        Returns:
            str: Education category
        """
        education_map = {1: 'bachelors', 2: 'masters', 3: 'phd'}
        return education_map.get(level, 'bachelors')
    
    def calculate_selection_rates(self, predictions_df: pd.DataFrame) -> Dict:
        """
        Calculate selection rates across different groups.
        
        Args:
            predictions_df (pd.DataFrame): DataFrame with candidates and predictions
            
        Returns:
            dict: Selection rates by group
        """
        selection_rates = {
            'overall': {},
            'by_experience': defaultdict(dict),
            'by_education': defaultdict(dict)
        }
        
        # Overall selection rate
        total_candidates = len(predictions_df)
        selected_candidates = int((predictions_df['prediction'] == 1).sum())
        selection_rates['overall']['total'] = total_candidates
        selection_rates['overall']['selected'] = selected_candidates
        selection_rates['overall']['rate'] = float(selected_candidates / total_candidates) if total_candidates > 0 else 0.0
        
        # Selection rate by experience
        if 'experience_years' in predictions_df.columns:
            predictions_df['experience_category'] = predictions_df['experience_years'].apply(
                self.categorize_experience
            )
            
            for category in ['low', 'medium', 'high']:
                group_df = predictions_df[predictions_df['experience_category'] == category]
                total = len(group_df)
                selected = int((group_df['prediction'] == 1).sum())
                rate = float(selected / total) if total > 0 else 0.0
                
                selection_rates['by_experience'][category] = {
                    'total': total,
                    'selected': selected,
                    'rate': rate
                }
        
        # Selection rate by education
        if 'education_level' in predictions_df.columns:
            predictions_df['education_category'] = predictions_df['education_level'].apply(
                self.categorize_education
            )
            
            for category in ['bachelors', 'masters', 'phd']:
                group_df = predictions_df[predictions_df['education_category'] == category]
                total = len(group_df)
                selected = int((group_df['prediction'] == 1).sum())
                rate = float(selected / total) if total > 0 else 0.0
                
                selection_rates['by_education'][category] = {
                    'total': total,
                    'selected': selected,
                    'rate': rate
                }
        
        return selection_rates
    
    def calculate_disparate_impact(self, selection_rates: Dict, attribute: str) -> Dict:
        """
        Calculate disparate impact ratio (80% rule).
        
        The 80% rule (four-fifths rule) states that the selection rate
        for any protected group should be at least 80% of the rate for
        the most favored group.
        
        Args:
            selection_rates (dict): Selection rates by group
            attribute (str): Protected attribute name
            
        Returns:
            dict: Disparate impact analysis
        """
        rates_key = f'by_{attribute}'
        if rates_key not in selection_rates:
            return {}
        
        group_rates = selection_rates[rates_key]
        
        if not group_rates:
            return {}
        
        # Find maximum selection rate (reference group)
        max_rate = max(group['rate'] for group in group_rates.values() if group['total'] > 0)
        
        if max_rate == 0:
            return {'error': 'No selections made in any group'}
        
        # Calculate disparate impact ratios
        disparate_impact = {}
        for group_name, group_data in group_rates.items():
            if group_data['total'] == 0:
                continue
            
            di_ratio = float(group_data['rate'] / max_rate) if max_rate > 0 else 0.0
            passes_80_rule = bool(di_ratio >= self.bias_threshold)
            
            disparate_impact[group_name] = {
                'selection_rate': float(group_data['rate']),
                'disparate_impact_ratio': di_ratio,
                'passes_80_rule': passes_80_rule,
                'total_candidates': int(group_data['total']),
                'selected_candidates': int(group_data['selected'])
            }
        
        return disparate_impact
    
    def analyze_fairness(self, predictions_df: pd.DataFrame) -> Dict:
        """
        Comprehensive fairness analysis.
        
        Args:
            predictions_df (pd.DataFrame): Predictions with candidate data
            
        Returns:
            dict: Complete fairness analysis report
        """
        # Calculate selection rates
        selection_rates = self.calculate_selection_rates(predictions_df)
        
        # Calculate disparate impact for each protected attribute
        fairness_analysis = {
            'selection_rates': selection_rates,
            'disparate_impact': {},
            'fairness_summary': {}
        }
        
        # Analyze experience-based fairness
        if 'by_experience' in selection_rates:
            di_experience = self.calculate_disparate_impact(selection_rates, 'experience')
            fairness_analysis['disparate_impact']['experience'] = di_experience
            
            # Check if all groups pass 80% rule
            all_pass = all(
                group['passes_80_rule'] 
                for group in di_experience.values() 
                if 'passes_80_rule' in group
            )
            fairness_analysis['fairness_summary']['experience_fair'] = bool(all_pass)
        
        # Analyze education-based fairness
        if 'by_education' in selection_rates:
            di_education = self.calculate_disparate_impact(selection_rates, 'education')
            fairness_analysis['disparate_impact']['education'] = di_education
            
            all_pass = all(
                group['passes_80_rule'] 
                for group in di_education.values() 
                if 'passes_80_rule' in group
            )
            fairness_analysis['fairness_summary']['education_fair'] = bool(all_pass)
        
        # Overall fairness assessment
        fairness_checks = [
            v for k, v in fairness_analysis['fairness_summary'].items() 
            if k.endswith('_fair')
        ]
        fairness_analysis['fairness_summary']['overall_fair'] = bool(all(fairness_checks)) if fairness_checks else True
        
        return fairness_analysis
    
    def generate_bias_report(self, fairness_analysis: Dict) -> str:
        """
        Generate human-readable bias report.
        
        Args:
            fairness_analysis (dict): Fairness analysis results
            
        Returns:
            str: Formatted bias report
        """
        report = []
        report.append("="*70)
        report.append("FAIRNESS AND BIAS ANALYSIS REPORT")
        report.append("TalentSelect Pro - Final Year Engineering Project")
        report.append("="*70)
        report.append("")
        
        # Overall selection rate
        overall = fairness_analysis['selection_rates']['overall']
        report.append(f"Overall Statistics:")
        report.append(f"  Total Candidates: {overall['total']}")
        report.append(f"  Selected: {overall['selected']}")
        report.append(f"  Selection Rate: {overall['rate']:.2%}")
        report.append("")
        
        # Experience-based analysis
        if 'experience' in fairness_analysis['disparate_impact']:
            report.append("Experience-Based Fairness Analysis:")
            report.append("-" * 70)
            
            for group, metrics in fairness_analysis['disparate_impact']['experience'].items():
                status = "✓ PASS" if metrics['passes_80_rule'] else "✗ FAIL"
                report.append(f"\n  {group.upper()} Experience:")
                report.append(f"    Candidates: {metrics['total_candidates']}")
                report.append(f"    Selected: {metrics['selected_candidates']}")
                report.append(f"    Selection Rate: {metrics['selection_rate']:.2%}")
                report.append(f"    Disparate Impact Ratio: {metrics['disparate_impact_ratio']:.2f}")
                report.append(f"    80% Rule: {status}")
            
            report.append("")
        
        # Education-based analysis
        if 'education' in fairness_analysis['disparate_impact']:
            report.append("Education-Based Fairness Analysis:")
            report.append("-" * 70)
            
            for group, metrics in fairness_analysis['disparate_impact']['education'].items():
                status = "✓ PASS" if metrics['passes_80_rule'] else "✗ FAIL"
                report.append(f"\n  {group.upper()}:")
                report.append(f"    Candidates: {metrics['total_candidates']}")
                report.append(f"    Selected: {metrics['selected_candidates']}")
                report.append(f"    Selection Rate: {metrics['selection_rate']:.2%}")
                report.append(f"    Disparate Impact Ratio: {metrics['disparate_impact_ratio']:.2f}")
                report.append(f"    80% Rule: {status}")
            
            report.append("")
        
        # Summary
        report.append("="*70)
        report.append("FAIRNESS SUMMARY:")
        
        summary = fairness_analysis['fairness_summary']
        overall_status = "FAIR" if summary['overall_fair'] else "BIAS DETECTED"
        report.append(f"  Overall Assessment: {overall_status}")
        
        if 'experience_fair' in summary:
            exp_status = "Fair" if summary['experience_fair'] else "Bias Detected"
            report.append(f"  Experience-based: {exp_status}")
        
        if 'education_fair' in summary:
            edu_status = "Fair" if summary['education_fair'] else "Bias Detected"
            report.append(f"  Education-based: {edu_status}")
        
        report.append("="*70)
        
        return "\n".join(report)
    
    def plot_fairness_comparison(self, fairness_analysis: Dict, save_path: str = None) -> str:
        """
        Generate visual comparison of fairness metrics.
        
        Args:
            fairness_analysis (dict): Fairness analysis results
            save_path (str): Path to save plot
            
        Returns:
            str: Base64 encoded image or file path
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Experience-based plot
        if 'experience' in fairness_analysis['disparate_impact']:
            exp_data = fairness_analysis['disparate_impact']['experience']
            categories = list(exp_data.keys())
            rates = [exp_data[cat]['selection_rate'] for cat in categories]
            colors = ['green' if exp_data[cat]['passes_80_rule'] else 'red' 
                     for cat in categories]
            
            axes[0].bar(categories, rates, color=colors, alpha=0.7)
            axes[0].axhline(y=self.bias_threshold * max(rates) if rates else 0, 
                           color='orange', linestyle='--', label='80% Threshold')
            axes[0].set_title('Selection Rate by Experience Level', fontweight='bold')
            axes[0].set_ylabel('Selection Rate')
            axes[0].set_ylim(0, 1)
            axes[0].legend()
        
        # Education-based plot
        if 'education' in fairness_analysis['disparate_impact']:
            edu_data = fairness_analysis['disparate_impact']['education']
            categories = list(edu_data.keys())
            rates = [edu_data[cat]['selection_rate'] for cat in categories]
            colors = ['green' if edu_data[cat]['passes_80_rule'] else 'red' 
                     for cat in categories]
            
            axes[1].bar(categories, rates, color=colors, alpha=0.7)
            axes[1].axhline(y=self.bias_threshold * max(rates) if rates else 0, 
                           color='orange', linestyle='--', label='80% Threshold')
            axes[1].set_title('Selection Rate by Education Level', fontweight='bold')
            axes[1].set_ylabel('Selection Rate')
            axes[1].set_ylim(0, 1)
            axes[1].legend()
        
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

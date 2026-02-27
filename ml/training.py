"""
TalentSelect Pro: Machine Learning Training Module
Final Year Engineering Project

This module handles:
1. Data preprocessing and feature engineering
2. Model training (Random Forest and Gradient Boosting)
3. Model evaluation and comparison
4. Model persistence
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


class MLTrainingPipeline:
    """
    Machine Learning training pipeline for recruitment prediction models.
    
    Implements ensemble methods with comprehensive evaluation metrics
    suitable for academic research and final year project requirements.
    """
    
    def __init__(self, config):
        """
        Initialize ML pipeline with configuration.
        
        Args:
            config: Configuration object containing ML parameters
        """
        self.config = config
        self.scaler = StandardScaler()
        self.rf_model = None
        self.gb_model = None
        self.feature_names = None
        self.metrics = {}
        
    def load_data(self, data_path):
        """
        Load and validate training data.
        
        Args:
            data_path (str): Path to CSV file containing training data
            
        Returns:
            tuple: (X, y) features and target
        """
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
        
        # Define feature columns
        feature_columns = [
            'experience_years',
            'education_level',
            'technical_skills_score',
            'communication_score',
            'leadership_score',
            'previous_companies',
            'certifications',
            'projects_completed'
        ]
        
        self.feature_names = feature_columns
        
        # Check for missing values
        missing = df[feature_columns + ['hired']].isnull().sum()
        if missing.any():
            print(f"Warning: Missing values detected:\n{missing[missing > 0]}")
            df = df.dropna(subset=feature_columns + ['hired'])
        
        X = df[feature_columns].values
        y = df['hired'].values
        
        print(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Class distribution: {np.bincount(y)}")
        
        return X, y
    
    def preprocess_data(self, X_train, X_test):
        """
        Preprocess features using standardization.
        
        Args:
            X_train: Training features
            X_test: Test features
            
        Returns:
            tuple: Scaled (X_train, X_test)
        """
        print("Preprocessing data...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled
    
    def train_random_forest(self, X_train, y_train):
        """
        Train Random Forest classifier.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            RandomForestClassifier: Trained model
        """
        print("\n" + "="*60)
        print("Training Random Forest Classifier...")
        print("="*60)
        
        rf_params = self.config.ML_CONFIG['random_forest']
        self.rf_model = RandomForestClassifier(**rf_params)
        
        # Train model
        self.rf_model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.rf_model, X_train, y_train,
            cv=self.config.ML_CONFIG['cv_folds'],
            scoring='accuracy',
            n_jobs=self.config.ML_CONFIG['n_jobs']
        )
        
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return self.rf_model
    
    def train_gradient_boosting(self, X_train, y_train):
        """
        Train Gradient Boosting classifier.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            GradientBoostingClassifier: Trained model
        """
        print("\n" + "="*60)
        print("Training Gradient Boosting Classifier...")
        print("="*60)
        
        gb_params = self.config.ML_CONFIG['gradient_boosting']
        self.gb_model = GradientBoostingClassifier(**gb_params)
        
        # Train model
        self.gb_model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.gb_model, X_train, y_train,
            cv=self.config.ML_CONFIG['cv_folds'],
            scoring='accuracy',
            n_jobs=self.config.ML_CONFIG['n_jobs']
        )
        
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return self.gb_model
    
    def evaluate_model(self, model, model_name, X_test, y_test):
        """
        Comprehensive model evaluation.
        
        Args:
            model: Trained classifier
            model_name (str): Name of the model
            X_test: Test features
            y_test: Test target
            
        Returns:
            dict: Dictionary of evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"Evaluating {model_name}")
        print(f"{'='*60}")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        # Print metrics
        print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}")
        print(f"\nClassification Report:\n{metrics['classification_report']}")
        
        self.metrics[model_name] = metrics
        return metrics
    
    def plot_comparison(self, output_dir='models/evaluation'):
        """
        Generate comparison plots for both models.
        
        Args:
            output_dir (str): Directory to save plots
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Metrics comparison bar chart
        metrics_df = pd.DataFrame({
            'Random Forest': [
                self.metrics['random_forest']['accuracy'],
                self.metrics['random_forest']['precision'],
                self.metrics['random_forest']['recall'],
                self.metrics['random_forest']['f1_score']
            ],
            'Gradient Boosting': [
                self.metrics['gradient_boosting']['accuracy'],
                self.metrics['gradient_boosting']['precision'],
                self.metrics['gradient_boosting']['recall'],
                self.metrics['gradient_boosting']['f1_score']
            ]
        }, index=['Accuracy', 'Precision', 'Recall', 'F1-Score'])
        
        plt.figure(figsize=(10, 6))
        metrics_df.plot(kind='bar', rot=0)
        plt.title('Model Performance Comparison', fontsize=14, fontweight='bold')
        plt.ylabel('Score')
        plt.ylim(0, 1)
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=300)
        plt.close()
        
        # Confusion matrices
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        for idx, (model_name, ax) in enumerate(zip(['random_forest', 'gradient_boosting'], axes)):
            cm = np.array(self.metrics[model_name]['confusion_matrix'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Reject', 'Accept'],
                       yticklabels=['Reject', 'Accept'])
            ax.set_title(f'{model_name.replace("_", " ").title()}\nConfusion Matrix')
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=300)
        plt.close()
        
        print(f"\nPlots saved to {output_dir}/")
    
    def save_models(self, output_dir):
        """
        Save trained models and scaler.
        
        Args:
            output_dir (str): Directory to save models
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save models
        joblib.dump(self.rf_model, os.path.join(output_dir, 'random_forest_model.joblib'))
        joblib.dump(self.gb_model, os.path.join(output_dir, 'gradient_boosting_model.joblib'))
        joblib.dump(self.scaler, os.path.join(output_dir, 'scaler.joblib'))
        
        # Save feature names
        joblib.dump(self.feature_names, os.path.join(output_dir, 'feature_names.joblib'))
        
        # Save metrics
        import json
        metrics_to_save = {}
        for model_name, model_metrics in self.metrics.items():
            metrics_to_save[model_name] = {
                k: v for k, v in model_metrics.items() 
                if k != 'classification_report'
            }
        
        with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics_to_save, f, indent=4)
        
        print(f"\nModels saved to {output_dir}/")
    
    def run_training_pipeline(self, data_path, output_dir):
        """
        Execute complete training pipeline.
        
        Args:
            data_path (str): Path to training data
            output_dir (str): Directory to save models and results
        """
        print("\n" + "="*60)
        print("TalentSelect Pro - ML Training Pipeline")
        print("Final Year Engineering Project")
        print("="*60)
        print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Load data
        X, y = self.load_data(data_path)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config.ML_CONFIG['test_size'],
            random_state=self.config.ML_CONFIG['random_state'],
            stratify=y
        )
        
        print(f"\nTrain set: {X_train.shape[0]} samples")
        print(f"Test set:  {X_test.shape[0]} samples")
        
        # Preprocess
        X_train_scaled, X_test_scaled = self.preprocess_data(X_train, X_test)
        
        # Train models
        self.train_random_forest(X_train_scaled, y_train)
        self.train_gradient_boosting(X_train_scaled, y_train)
        
        # Evaluate models
        self.evaluate_model(self.rf_model, 'random_forest', X_test_scaled, y_test)
        self.evaluate_model(self.gb_model, 'gradient_boosting', X_test_scaled, y_test)
        
        # Generate plots
        self.plot_comparison(os.path.join(output_dir, 'evaluation'))
        
        # Save models
        self.save_models(output_dir)
        
        print("\n" + "="*60)
        print("Training pipeline completed successfully!")
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*60)


if __name__ == '__main__':
    """
    Standalone training script for model development.
    """
    from config import Config
    
    # Initialize pipeline
    config = Config()
    pipeline = MLTrainingPipeline(config)
    
    # Run training
    pipeline.run_training_pipeline(
        data_path='data/training_data.csv',
        output_dir='models/trained_models'
    )

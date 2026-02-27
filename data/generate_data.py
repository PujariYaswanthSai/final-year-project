"""
TalentSelect Pro: Sample Data Generator
Final Year Engineering Project

Generates synthetic training data for model development.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os


def generate_training_data(num_samples=1000, output_path='data/training_data.csv'):
    """
    Generate synthetic training data for recruitment prediction.
    
    Args:
        num_samples (int): Number of samples to generate
        output_path (str): Output file path
    """
    np.random.seed(42)
    
    print(f"Generating {num_samples} training samples...")
    
    data = []
    
    for i in range(num_samples):
        # Generate features with realistic distributions
        experience_years = np.random.exponential(scale=5)
        experience_years = min(experience_years, 30)  # Cap at 30 years
        
        education_level = np.random.choice([1, 2, 3], p=[0.5, 0.35, 0.15])
        
        # Skills scores (0-10) with some correlation to experience and education
        base_technical = min(10, 3 + experience_years * 0.3 + education_level * 1.5)
        technical_skills_score = base_technical + np.random.normal(0, 1.5)
        technical_skills_score = np.clip(technical_skills_score, 0, 10)
        
        base_communication = 5 + education_level * 0.8
        communication_score = base_communication + np.random.normal(0, 1.5)
        communication_score = np.clip(communication_score, 0, 10)
        
        base_leadership = min(10, 2 + experience_years * 0.4)
        leadership_score = base_leadership + np.random.normal(0, 1.5)
        leadership_score = np.clip(leadership_score, 0, 10)
        
        previous_companies = int(np.clip(experience_years // 3, 0, 10))
        certifications = int(np.random.poisson(education_level + experience_years // 5))
        certifications = min(certifications, 20)
        
        projects_completed = int(np.random.poisson(experience_years * 2))
        projects_completed = min(projects_completed, 50)
        
        # Determine hiring decision based on features (with some noise)
        # Higher scores and qualifications increase hiring probability
        hiring_score = (
            experience_years * 0.8 +
            education_level * 3 +
            technical_skills_score * 2 +
            communication_score * 1.5 +
            leadership_score * 1.5 +
            previous_companies * 0.5 +
            certifications * 0.3 +
            projects_completed * 0.1 +
            np.random.normal(0, 5)  # Random noise
        )
        
        # Convert to binary decision with threshold
        hired = 1 if hiring_score > 35 else 0
        
        # Add some randomness (10% chance of flipping decision)
        if np.random.random() < 0.1:
            hired = 1 - hired
        
        data.append({
            'experience_years': round(experience_years, 2),
            'education_level': education_level,
            'technical_skills_score': round(technical_skills_score, 2),
            'communication_score': round(communication_score, 2),
            'leadership_score': round(leadership_score, 2),
            'previous_companies': previous_companies,
            'certifications': certifications,
            'projects_completed': projects_completed,
            'hired': hired
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"\nTraining data generated successfully!")
    print(f"Saved to: {output_path}")
    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(df)}")
    print(f"  Hired: {df['hired'].sum()} ({df['hired'].mean()*100:.1f}%)")
    print(f"  Not hired: {(1-df['hired']).sum()} ({(1-df['hired']).mean()*100:.1f}%)")
    print(f"\nFeature Statistics:")
    print(df.describe())


def generate_test_candidates(num_candidates=50, output_path='data/test_candidates.csv'):
    """
    Generate test candidates for bulk upload testing.
    
    Args:
        num_candidates (int): Number of candidates to generate
        output_path (str): Output file path
    """
    np.random.seed(123)
    
    print(f"Generating {num_candidates} test candidates...")
    
    first_names = [
        'John', 'Jane', 'Michael', 'Emily', 'David', 'Sarah', 'Robert', 'Lisa',
        'William', 'Jennifer', 'James', 'Mary', 'Thomas', 'Patricia', 'Charles',
        'Linda', 'Daniel', 'Barbara', 'Matthew', 'Elizabeth'
    ]
    
    last_names = [
        'Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller',
        'Davis', 'Rodriguez', 'Martinez', 'Hernandez', 'Lopez', 'Gonzalez',
        'Wilson', 'Anderson', 'Thomas', 'Taylor', 'Moore', 'Jackson', 'Martin'
    ]
    
    data = []
    
    for i in range(num_candidates):
        name = f"{np.random.choice(first_names)} {np.random.choice(last_names)}"
        email = name.lower().replace(' ', '.') + f"{i}@example.com"
        phone = f"+1-555-{np.random.randint(100, 999)}-{np.random.randint(1000, 9999)}"
        
        experience_years = round(np.random.exponential(scale=5), 2)
        experience_years = min(experience_years, 30)
        
        education_level = np.random.choice([1, 2, 3], p=[0.5, 0.35, 0.15])
        
        technical_skills_score = round(np.random.uniform(2, 10), 2)
        communication_score = round(np.random.uniform(3, 10), 2)
        leadership_score = round(np.random.uniform(2, 10), 2)
        
        previous_companies = int(np.clip(experience_years // 3, 0, 10))
        certifications = int(np.random.poisson(2))
        projects_completed = int(np.random.poisson(8))
        
        data.append({
            'name': name,
            'email': email,
            'phone': phone,
            'experience_years': experience_years,
            'education_level': education_level,
            'technical_skills_score': technical_skills_score,
            'communication_score': communication_score,
            'leadership_score': leadership_score,
            'previous_companies': previous_companies,
            'certifications': certifications,
            'projects_completed': projects_completed
        })
    
    df = pd.DataFrame(data)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Test candidates saved to: {output_path}")


if __name__ == '__main__':
    # Generate training data
    generate_training_data(num_samples=1000)
    
    # Generate test candidates
    generate_test_candidates(num_candidates=50)

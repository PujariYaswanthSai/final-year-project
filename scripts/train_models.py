"""
TalentSelect Pro: Training Script
Final Year Engineering Project

Execute this script to train the ML models.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import Config
from ml.training import MLTrainingPipeline


def main():
    """Main training execution."""
    print("\n" + "="*70)
    print("TalentSelect Pro - Model Training")
    print("Final Year Engineering Project")
    print("="*70 + "\n")
    
    # Check if training data exists
    data_path = 'data/training_data.csv'
    
    if not os.path.exists(data_path):
        print(f"Training data not found at: {data_path}")
        print("Generating training data...")
        
        from data.generate_data import generate_training_data
        generate_training_data(num_samples=1000)
    
    # Initialize configuration
    config = Config()
    
    # Initialize training pipeline
    pipeline = MLTrainingPipeline(config)
    
    # Run training
    try:
        pipeline.run_training_pipeline(
            data_path=data_path,
            output_dir=config.MODEL_DIR
        )
        
        print("\n" + "="*70)
        print("SUCCESS: Models trained and saved successfully!")
        print("="*70)
        print("\nYou can now run the application:")
        print("  python app.py")
        print("\nOr test predictions:")
        print("  python scripts/test_prediction.py")
        
    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

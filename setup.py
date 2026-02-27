"""
TalentSelect Pro: Quick Setup Script
Final Year Engineering Project

Run this script to quickly set up the entire project.
"""

import os
import sys
import subprocess


def run_command(command, description):
    """Run a shell command and handle errors."""
    print(f"\n{'='*60}")
    print(f"⚙️  {description}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print(result.stderr)
        print(f"✅ {description} - COMPLETED")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED")
        print(e.stderr)
        return False


def main():
    """Main setup routine."""
    print("\n" + "="*60)
    print("TalentSelect Pro - Complete Setup Script")
    print("Final Year Engineering Project")
    print("="*60)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required!")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Step 1: Create virtual environment
    if not os.path.exists('venv'):
        if not run_command('python -m venv venv', "Creating virtual environment"):
            print("\n❌ Setup failed at virtual environment creation")
            sys.exit(1)
    else:
        print("\n✅ Virtual environment already exists")
    
    # Determine activation script
    if sys.platform == "win32":
        activate_cmd = "venv\\Scripts\\activate"
        pip_cmd = "venv\\Scripts\\pip"
        python_cmd = "venv\\Scripts\\python"
    else:
        activate_cmd = "source venv/bin/activate"
        pip_cmd = "venv/bin/pip"
        python_cmd = "venv/bin/python"
    
    # Step 2: Install dependencies
    if not run_command(f'{pip_cmd} install -r requirements.txt', 
                      "Installing Python dependencies"):
        print("\n❌ Setup failed at dependency installation")
        sys.exit(1)
    
    # Step 3: Install spaCy model
    if not run_command(f'{python_cmd} -m spacy download en_core_web_sm',
                      "Installing spaCy language model"):
        print("\n⚠️  Warning: spaCy model installation failed")
        print("You may need to run this manually:")
        print(f"  {python_cmd} -m spacy download en_core_web_sm")
    
    # Step 4: Create .env file if it doesn't exist
    if not os.path.exists('.env'):
        print("\n⚙️  Creating .env file")
        if os.path.exists('.env.example'):
            import shutil
            shutil.copy('.env.example', '.env')
            print("✅ .env file created from template")
        else:
            print("⚠️  .env.example not found, skipping")
    else:
        print("\n✅ .env file already exists")
    
    # Step 5: Create necessary directories
    print("\n⚙️  Creating necessary directories")
    directories = [
        'data',
        'models/trained_models',
        'models/evaluation',
        'uploads',
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✅ Directories created")
    
    # Step 6: Generate training data
    if not os.path.exists('data/training_data.csv'):
        if not run_command(f'{python_cmd} data/generate_data.py',
                          "Generating training data"):
            print("\n⚠️  Warning: Data generation failed")
    else:
        print("\n✅ Training data already exists")
    
    # Step 7: Train models
    if not os.path.exists('models/trained_models/random_forest_model.joblib'):
        if not run_command(f'{python_cmd} scripts/train_models.py',
                          "Training ML models"):
            print("\n⚠️  Warning: Model training failed")
            print("You can train models later by running:")
            print(f"  {python_cmd} scripts/train_models.py")
    else:
        print("\n✅ Trained models already exist")
    
    # Setup complete
    print("\n" + "="*60)
    print("✅ SETUP COMPLETE!")
    print("="*60)
    
    print("\nNext Steps:")
    print(f"1. Activate virtual environment:")
    if sys.platform == "win32":
        print(f"   venv\\Scripts\\activate")
    else:
        print(f"   source venv/bin/activate")
    
    print(f"\n2. Run the application:")
    print(f"   python app.py")
    
    print(f"\n3. Access the application:")
    print(f"   http://localhost:5000")
    
    print(f"\n4. Login with default credentials:")
    print(f"   Username: admin")
    print(f"   Password: admin123")
    
    print("\n" + "="*60)
    print("Happy Recruiting! 🎉")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()

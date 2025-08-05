#!/usr/bin/env python3
"""
Quick test of the Model Export & Deployment functionality
Developed by JALENDAR REDDY
"""

from src.ml.ml_trainer import MLModelTrainer
import sys
import os

def main():
    print("🚀 Model Export & Deployment Test")
    print("Developed by JALENDAR REDDY")
    print("=" * 50)
    
    # Initialize trainer
    trainer = MLModelTrainer()
    
    # Check Docker status first
    print("🐳 Checking Docker status...")
    docker_status = trainer.check_docker_status()
    print(f"   Status: {docker_status['status']}")
    print(f"   Message: {docker_status['message']}")
    
    if docker_status['status'] != 'ready':
        print("\n❌ Docker is not ready for deployment package creation")
        print("   However, we can still demonstrate the basic functionality")
    else:
        print("\n✅ Docker is ready for deployment package creation")
    
    # Load sample data and train a simple model
    print("\n📊 Loading sample data and training models...")
    df = trainer.load_sample_data('iris')
    
    # Prepare data
    feature_columns = [col for col in df.columns if col != 'target']
    trainer.prepare_data(df, feature_columns, 'target', auto_detect=True)
    
    # Train models
    results = trainer.train_all_models()
    print(f"\n🏆 Best model: {trainer.best_model_name}")
    
    # Test the export functionality
    print(f"\n📦 Testing export functionality for 'Logistic Regression'...")
    export_result = trainer.export_model_deployment(
        model_name="Logistic Regression",
        export_path="./test_export_demo"
    )
    
    if export_result['success']:
        print("✅ Export successful!")
        print(f"   📁 ZIP file: {export_result['zip_path']}")
        print(f"   📂 Export folder: {export_result['export_path']}")
        print(f"   🤖 Model: {export_result['model_name']}")
        
        # List the contents of the export folder
        if os.path.exists(export_result['export_path']):
            print(f"\n📂 Contents of {export_result['export_path']}:")
            for item in os.listdir(export_result['export_path']):
                print(f"   📄 {item}")
        
        print(f"\n🎉 Deployment package created successfully!")
        print(f"To deploy:")
        print(f"   1. Extract: {os.path.basename(export_result['zip_path'])}")
        print(f"   2. Windows: Run deploy.bat")
        print(f"   3. Unix/macOS: Run ./deploy.sh")
        
    else:
        print(f"❌ Export failed: {export_result['error']}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

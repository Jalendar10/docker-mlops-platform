#!/usr/bin/env python3
"""
Test script for the new model export functionality
Developed by JALENDAR REDDY
"""

from src.ml.ml_trainer import MLModelTrainer
import sys

def main():
    print("🧪 Testing Model Export Functionality")
    print("Developed by JALENDAR REDDY")
    print("=" * 50)
    
    # Initialize trainer
    trainer = MLModelTrainer()
    
    # Load sample data
    print("📊 Loading sample data...")
    df = trainer.load_sample_data('iris')
    print(f"✅ Data loaded: {df.shape}")
    
    # Prepare data
    print("🔧 Preparing data...")
    feature_columns = [col for col in df.columns if col != 'target']
    trainer.prepare_data(df, feature_columns, 'target', auto_detect=True)
    print(f"✅ Data prepared: {trainer.problem_type} problem")
    
    # Train models
    print("🚀 Training models...")
    results = trainer.train_all_models()
    print(f"✅ Training completed. Best model: {trainer.best_model_name}")
    
    # Test export functionality
    print("📦 Testing export functionality...")
    export_result = trainer.export_model_deployment(
        model_name="Logistic Regression",  # Specific model to test the error
        export_path="./test_export_logistic"
    )
    
    if export_result['success']:
        print("✅ Export successful!")
        print(f"📁 ZIP file: {export_result['zip_path']}")
        print(f"📂 Export folder: {export_result['export_path']}")
        print(f"🤖 Model: {export_result['model_name']}")
    else:
        print(f"❌ Export failed: {export_result['error']}")
        return 1
    
    print("\n🎉 Test completed successfully!")
    return 0

if __name__ == "__main__":
    sys.exit(main())

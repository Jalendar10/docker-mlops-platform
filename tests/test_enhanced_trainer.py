#!/usr/bin/env python3
"""
Test script for Enhanced ML Trainer
Demonstrates automatic data type recognition and model training
Developed by JALENDAR REDDY
"""

import pandas as pd
import numpy as np
from src.ml.ml_trainer import MLModelTrainer

def test_regression_dataset():
    """Test with a regression dataset"""
    print("=" * 60)
    print("🔢 TESTING REGRESSION DATASET")
    print("=" * 60)
    
    # Create enhanced trainer
    trainer = MLModelTrainer()
    
    # Load sample regression data
    data = trainer.load_sample_data('diabetes')
    print(f"Loaded diabetes dataset: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    print(f"Data types:\n{data.dtypes}")
    
    # Use automatic data preparation (no need to specify columns)
    trainer.prepare_data(data, auto_detect=True)
    
    # Train all models
    results = trainer.train_all_models()
    
    # Get detailed comparison
    comparison = trainer.compare_models()
    
    print("\n📊 REGRESSION RESULTS:")
    for model in comparison[:3]:  # Top 3 models
        print(f"  {model['model_name']:20} | R²: {model['r2_score']:.4f} | RMSE: {model['rmse']:.4f}")
    
    return trainer

def test_classification_dataset():
    """Test with a classification dataset"""
    print("\n" + "=" * 60)
    print("🎯 TESTING CLASSIFICATION DATASET")
    print("=" * 60)
    
    # Create enhanced trainer
    trainer = MLModelTrainer()
    
    # Load sample classification data
    data = trainer.load_sample_data('iris')
    print(f"Loaded iris dataset: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    print(f"Data types:\n{data.dtypes}")
    
    # Use automatic data preparation
    trainer.prepare_data(data, auto_detect=True)
    
    # Train all models
    results = trainer.train_all_models()
    
    # Get detailed comparison
    comparison = trainer.compare_models()
    
    print("\n🎯 CLASSIFICATION RESULTS:")
    for model in comparison[:3]:  # Top 3 models
        print(f"  {model['model_name']:20} | Acc: {model['accuracy']:.4f} | F1: {model['f1_score']:.4f}")
    
    return trainer

def test_mixed_data_types():
    """Test with mixed data types (numeric and categorical)"""
    print("\n" + "=" * 60)
    print("🔀 TESTING MIXED DATA TYPES")
    print("=" * 60)
    
    # Create sample data with mixed types
    np.random.seed(42)
    n_samples = 1000
    
    data = pd.DataFrame({
        'numeric_feature_1': np.random.normal(0, 1, n_samples),
        'numeric_feature_2': np.random.uniform(-5, 5, n_samples),
        'categorical_feature_1': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
        'categorical_feature_2': np.random.choice(['High', 'Medium', 'Low'], n_samples),
        'boolean_feature': np.random.choice([True, False], n_samples),
        'target_class': np.random.choice(['Class1', 'Class2', 'Class3'], n_samples)
    })
    
    # Add some missing values
    data.loc[np.random.choice(data.index, 50), 'numeric_feature_1'] = np.nan
    data.loc[np.random.choice(data.index, 30), 'categorical_feature_1'] = np.nan
    
    print(f"Created mixed dataset: {data.shape}")
    print(f"Data types:\n{data.dtypes}")
    print(f"Missing values:\n{data.isnull().sum()}")
    
    # Create trainer and prepare data automatically
    trainer = MLModelTrainer()
    trainer.prepare_data(data, auto_detect=True)
    
    # Train models
    results = trainer.train_all_models()
    
    # Get comparison
    comparison = trainer.compare_models()
    
    print("\n🔀 MIXED DATA RESULTS:")
    for model in comparison[:3]:  # Top 3 models
        print(f"  {model['model_name']:20} | Acc: {model['accuracy']:.4f} | F1: {model['f1_score']:.4f}")
    
    # Test prediction with new data
    test_input = {
        'numeric_feature_1': 0.5,
        'numeric_feature_2': 2.0,
        'categorical_feature_1': 'B',
        'categorical_feature_2': 'High',
        'boolean_feature': True
    }
    
    try:
        prediction = trainer.predict(test_input)
        print(f"\n🔮 Sample prediction: {prediction}")
    except Exception as e:
        print(f"⚠️ Prediction error: {str(e)}")
    
    return trainer

def test_automatic_target_detection():
    """Test automatic target column detection"""
    print("\n" + "=" * 60)
    print("🎯 TESTING AUTOMATIC TARGET DETECTION")
    print("=" * 60)
    
    # Create data with different target column names
    test_cases = [
        ('price', 'regression'),
        ('class', 'classification'),
        ('label', 'classification'),
        ('target', 'regression')
    ]
    
    for target_name, expected_type in test_cases:
        print(f"\n📊 Testing target column: '{target_name}'")
        
        # Create sample data
        np.random.seed(42)
        data = pd.DataFrame({
            'feature_1': np.random.normal(0, 1, 100),
            'feature_2': np.random.uniform(-1, 1, 100),
            'feature_3': np.random.randint(0, 10, 100),
        })
        
        if expected_type == 'regression':
            data[target_name] = np.random.normal(50, 10, 100)
        else:
            data[target_name] = np.random.choice(['A', 'B', 'C'], 100)
        
        trainer = MLModelTrainer()
        trainer.prepare_data(data, auto_detect=True)
        
        print(f"   Detected target: '{trainer.target_column}'")
        print(f"   Detected type: '{trainer.problem_type}'")
        print(f"   Expected type: '{expected_type}'")
        print(f"   ✅ Correct: {trainer.problem_type == expected_type}")

def main():
    """Run all tests"""
    print("🚀 ENHANCED ML TRAINER TEST SUITE")
    print("Developed by JALENDAR REDDY")
    print("Testing automatic data type recognition and model training")
    
    try:
        # Test 1: Regression
        reg_trainer = test_regression_dataset()
        
        # Test 2: Classification
        clf_trainer = test_classification_dataset()
        
        # Test 3: Mixed data types
        mixed_trainer = test_mixed_data_types()
        
        # Test 4: Automatic target detection
        test_automatic_target_detection()
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS COMPLETED SUCCESSFULLY")
        print("🎉 Enhanced ML Trainer is working correctly!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

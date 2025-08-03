#!/usr/bin/env python3
"""
ML Model Trainer - Demonstration Script

This script demonstrates how to:
1. Load sample data
2. Train models
3. Make predictions
4. Export models
5. Use exported models

Run this script to see a complete workflow example.
"""

import os
import sys
import json
import requests
import time
import zipfile
import tempfile
from pathlib import Path

def check_server(base_url="http://localhost:5000", max_retries=5):
    """Check if the ML Trainer server is running"""
    for i in range(max_retries):
        try:
            response = requests.get(base_url, timeout=5)
            if response.status_code == 200:
                return True
        except:
            if i < max_retries - 1:
                print(f"Server not ready, retrying in 2 seconds... ({i+1}/{max_retries})")
                time.sleep(2)
            else:
                return False
    return False

def demo_workflow(base_url="http://localhost:5000"):
    """Demonstrate the complete ML workflow"""
    
    print("🎭 ML Model Trainer - Demo Workflow")
    print("=" * 50)
    
    # Check if server is running
    print("📡 Checking server status...")
    if not check_server(base_url):
        print("❌ Server is not running!")
        print("   Please start the server first:")
        print("   - Run: ./setup.sh (or setup.bat on Windows)")
        print("   - Or: docker-compose up")
        print("   - Or: python app.py")
        return False
    
    print("✅ Server is running!")
    
    # Step 1: Load sample data
    print("\n📊 Step 1: Loading sample data...")
    try:
        response = requests.post(
            f"{base_url}/upload_data",
            data={"sample_dataset": "diabetes"}
        )
        response.raise_for_status()
        data = response.json()
        
        if not data.get("success"):
            print(f"❌ Failed to load data: {data.get('message')}")
            return False
        
        print(f"✅ Loaded dataset with shape: {data['shape']}")
        print(f"   Columns: {', '.join(data['columns'])}")
        
        columns = data['columns']
        feature_columns = [col for col in columns if col != 'target']
        target_column = 'target'
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False
    
    # Step 2: Train models
    print("\n🤖 Step 2: Training multiple models...")
    try:
        train_response = requests.post(
            f"{base_url}/train_models",
            json={
                "features": feature_columns,
                "target": target_column
            }
        )
        train_response.raise_for_status()
        train_data = train_response.json()
        
        if not train_data.get("success"):
            print(f"❌ Training failed: {train_data.get('message')}")
            return False
        
        print("✅ Training completed!")
        print(f"   Best model: {train_data['best_model']}")
        
        # Display results
        print("\n📈 Model Performance:")
        for result in train_data['results']:
            status_icon = "✅" if result['status'] == 'Success' else "❌"
            best_icon = "👑" if result.get('is_best') else "  "
            print(f"   {status_icon} {best_icon} {result['model']:<25} R²={result['r2_score']:<8} RMSE={result['rmse']:<8} MAE={result['mae']}")
        
    except Exception as e:
        print(f"❌ Error training models: {e}")
        return False
    
    # Step 3: Make predictions
    print("\n🔮 Step 3: Making predictions...")
    try:
        # Create sample input (using average values)
        sample_input = {col: 0.1 for col in feature_columns}
        
        predict_response = requests.post(
            f"{base_url}/predict",
            json={"input_data": sample_input}
        )
        predict_response.raise_for_status()
        predict_data = predict_response.json()
        
        if not predict_data.get("success"):
            print(f"❌ Prediction failed: {predict_data.get('message')}")
            return False
        
        print(f"✅ Prediction: {predict_data['prediction']:.4f}")
        print(f"   Model used: {predict_data['model_used']}")
        print(f"   Input: {sample_input}")
        
    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        return False
    
    # Step 4: Export model
    print("\n📦 Step 4: Exporting best model...")
    try:
        export_response = requests.post(
            f"{base_url}/export_model",
            json={"model_name": ""}  # Use best model
        )
        export_response.raise_for_status()
        export_data = export_response.json()
        
        if not export_data.get("success"):
            print(f"❌ Export failed: {export_data.get('message')}")
            return False
        
        download_url = export_data['download_url']
        print(f"✅ Model exported successfully!")
        print(f"   Download URL: {base_url}{download_url}")
        
        # Download the export
        download_response = requests.get(f"{base_url}{download_url}")
        download_response.raise_for_status()
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_file:
            tmp_file.write(download_response.content)
            zip_path = tmp_file.name
        
        print(f"✅ Downloaded export package: {zip_path}")
        
        # Step 5: Demonstrate exported model usage
        print("\n🎯 Step 5: Testing exported model...")
        demo_exported_model(zip_path, sample_input)
        
    except Exception as e:
        print(f"❌ Error exporting model: {e}")
        return False
    
    print("\n🎉 Demo completed successfully!")
    print("\n📝 What you can do next:")
    print("   - Upload your own CSV data")
    print("   - Try different feature combinations")
    print("   - Experiment with various datasets")
    print("   - Share exported models with your team")
    
    return True

def demo_exported_model(zip_path, sample_input):
    """Demonstrate how to use an exported model"""
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            # Extract the ZIP file
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            
            # Find the inference script
            inference_path = Path(temp_dir) / 'inference.py'
            if not inference_path.exists():
                print("❌ Inference script not found in export")
                return False
            
            # Import and use the inference module
            sys.path.insert(0, temp_dir)
            
            try:
                import inference
                
                # Make a prediction using the exported model
                prediction = inference.predict(sample_input)
                print(f"✅ Exported model prediction: {prediction:.4f}")
                print("✅ Exported model is working correctly!")
                
                # Show model info
                model, metadata = inference.load_model()
                print(f"   Model type: {metadata['model_name']}")
                print(f"   Features: {len(metadata['feature_columns'])}")
                print(f"   R² Score: {metadata['metrics']['r2_score']:.4f}")
                
                return True
                
            except Exception as e:
                print(f"❌ Error using exported model: {e}")
                return False
                
            finally:
                sys.path.remove(temp_dir)
    
    except Exception as e:
        print(f"❌ Error testing exported model: {e}")
        return False
    
    finally:
        # Clean up temporary file
        try:
            os.unlink(zip_path)
        except:
            pass

def show_usage():
    """Show usage information"""
    print("ML Model Trainer - Demo Script")
    print("=" * 40)
    print()
    print("Usage: python demo.py [command] [options]")
    print()
    print("Commands:")
    print("  demo     - Run complete demo workflow (default)")
    print("  check    - Check if server is running")
    print("  help     - Show this help message")
    print()
    print("Options:")
    print("  --url URL    - Server URL (default: http://localhost:5000)")
    print()
    print("Examples:")
    print("  python demo.py")
    print("  python demo.py demo")
    print("  python demo.py check")
    print("  python demo.py demo --url http://localhost:8080")

def main():
    """Main entry point"""
    base_url = "http://localhost:5000"
    command = "demo"
    
    # Parse command line arguments
    args = sys.argv[1:]
    
    i = 0
    while i < len(args):
        arg = args[i]
        
        if arg in ['demo', 'check', 'help']:
            command = arg
        elif arg == '--url' and i + 1 < len(args):
            base_url = args[i + 1]
            i += 1
        elif arg in ['-h', '--help']:
            command = 'help'
        
        i += 1
    
    # Execute command
    if command == 'help':
        show_usage()
    elif command == 'check':
        print("🏥 Checking server status...")
        if check_server(base_url):
            print("✅ Server is running and accessible!")
            return 0
        else:
            print("❌ Server is not accessible!")
            return 1
    elif command == 'demo':
        if demo_workflow(base_url):
            return 0
        else:
            return 1
    else:
        print(f"Unknown command: {command}")
        show_usage()
        return 1

if __name__ == "__main__":
    sys.exit(main())

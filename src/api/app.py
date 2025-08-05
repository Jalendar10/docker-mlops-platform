from flask import Flask, render_template, request, jsonify, send_file, flash, redirect, url_for, session
import pandas as pd
import numpy as np
import os
import json
import zipfile
import tempfile
import shutil
from werkzeug.utils import secure_filename
import sys
# Add project root to Python path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from src.ml.ml_trainer import MLModelTrainer
import joblib
from datetime import datetime
import secrets
import mlflow
import mlflow.sklearn
from functools import wraps

app = Flask(__name__, 
            template_folder='../web/templates',
            static_folder='../web/static')
app.secret_key = secrets.token_hex(32)  # Generate secure secret key
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODELS_FOLDER'] = 'models'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# MLflow Configuration
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("ML_Model_Training_Experiments")

# Authentication credentials
VALID_USERS = {
    'user': 'password'  # Username: user, Password: password
}

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)
os.makedirs('static/plots', exist_ok=True)
os.makedirs('mlruns', exist_ok=True)

# Global trainer instance
trainer = MLModelTrainer()
current_data = None
trained_models_info = {}

ALLOWED_EXTENSIONS = {'csv'}

def login_required(f):
    """Decorator to require login for protected routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session or not session['logged_in']:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username in VALID_USERS and VALID_USERS[username] == password:
            session['logged_in'] = True
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    """Logout user"""
    session.pop('logged_in', None)
    session.pop('username', None)
    flash('You have been logged out successfully!', 'info')
    return redirect(url_for('login'))

@app.route('/')
@login_required
def index():
    return render_template('index.html', username=session.get('username'))

@app.route('/upload_data', methods=['POST'])
@login_required
def upload_data():
    global current_data, trainer
    
    try:
        if 'file' in request.files:
            file = request.files['file']
            if file.filename != '' and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Load the data
                current_data = trainer.load_data(file_path=filepath)
                
                return jsonify({
                    'success': True,
                    'message': 'File uploaded successfully',
                    'columns': list(current_data.columns),
                    'shape': current_data.shape,
                    'preview': current_data.head().to_html(classes='table table-striped')
                })
        
        # Handle sample data selection
        dataset_name = request.form.get('sample_dataset')
        if dataset_name:
            current_data = trainer.load_data(dataset_name=dataset_name)
            return jsonify({
                'success': True,
                'message': f'Sample dataset "{dataset_name}" loaded successfully',
                'columns': list(current_data.columns),
                'shape': current_data.shape,
                'preview': current_data.head().to_html(classes='table table-striped')
            })
        
        return jsonify({'success': False, 'message': 'No valid file or dataset selected'})
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/train_models', methods=['POST'])
@login_required
def train_models():
    global trainer, current_data, trained_models_info
    
    try:
        if current_data is None:
            return jsonify({'success': False, 'message': 'No data loaded'})
        
        data = request.get_json()
        feature_columns = data.get('features', [])
        target_column = data.get('target')
        
        if not feature_columns or not target_column:
            return jsonify({'success': False, 'message': 'Please select features and target column'})
        
        # Prepare data
        trainer.prepare_data(current_data, feature_columns, target_column)
        
        # Start MLflow run
        with mlflow.start_run(run_name=f"Training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            # Log parameters
            mlflow.log_param("features", feature_columns)
            mlflow.log_param("target", target_column)
            mlflow.log_param("dataset_shape", current_data.shape)
            mlflow.log_param("developed_by", "JALENDAR REDDY")
            
            # Train all models
            results = trainer.train_all_models()
            
            # Log metrics for each model
            for model_name, metrics in trainer.results.items():
                if 'error' not in metrics:
                    mlflow.log_metric(f"{model_name}_r2_score", metrics['r2_score'])
                    mlflow.log_metric(f"{model_name}_rmse", metrics['rmse'])
                    mlflow.log_metric(f"{model_name}_mae", metrics['mae'])
            
            # Log best model
            if trainer.best_model:
                mlflow.sklearn.log_model(trainer.best_model, f"best_model_{trainer.best_model_name}")
                mlflow.log_metric("best_model_r2", trainer.results[trainer.best_model_name]['r2_score'])
        
        # Get results summary
        summary = trainer.get_results_summary()
        
        # Create visualization
        plot_url = trainer.create_visualization()
        
        # Store training info
        trained_models_info = {
            'timestamp': datetime.now().isoformat(),
            'feature_columns': feature_columns,
            'target_column': target_column,
            'results': summary,
            'best_model': trainer.best_model_name
        }
        
        return jsonify({
            'success': True,
            'message': 'Models trained successfully',
            'results': summary,
            'best_model': trainer.best_model_name,
            'plot': plot_url
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    global trainer, trained_models_info
    
    try:
        if not trainer.trained_models:
            return jsonify({'success': False, 'message': 'No trained models available'})
        
        data = request.get_json()
        input_data = data.get('input_data', {})
        model_name = data.get('model_name')
        
        if not input_data:
            return jsonify({'success': False, 'message': 'No input data provided'})
        
        # Make prediction
        prediction = trainer.predict(input_data, model_name)
        
        return jsonify({
            'success': True,
            'prediction': float(prediction),
            'model_used': model_name or trainer.best_model_name
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/export_model', methods=['POST'])
@login_required
def export_model():
    global trainer, current_data, trained_models_info
    
    try:
        if not trainer.trained_models:
            return jsonify({'success': False, 'message': 'No trained models available'})
        
        data = request.get_json()
        model_name = data.get('model_name') or trainer.best_model_name
        
        # Create temporary directory for export
        with tempfile.TemporaryDirectory() as temp_dir:
            export_dir = os.path.join(temp_dir, 'ml_model_export')
            os.makedirs(export_dir)
            
            # Save model and metadata
            model_path, metadata_path = trainer.save_model(model_name, export_dir)
            
            # Save current dataset
            if current_data is not None:
                dataset_path = os.path.join(export_dir, 'dataset.csv')
                current_data.to_csv(dataset_path, index=False)
            
            # Create inference script
            inference_script = '''import joblib
import pandas as pd
import json
import sys

def load_model():
    """Load the trained model"""
    model = joblib.load('MODELFILE')
    with open('METADATAFILE', 'r') as f:
        metadata = json.load(f)
    return model, metadata

def predict(input_data):
    """Make prediction with the loaded model"""
    model, metadata = load_model()
    feature_columns = metadata['feature_columns']
    
    # Convert input to DataFrame
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])[feature_columns]
    else:
        input_df = pd.DataFrame(input_data, columns=feature_columns)
    
    prediction = model.predict(input_df)
    return prediction[0] if len(prediction) == 1 else prediction

if __name__ == "__main__":
    # Example usage
    if len(sys.argv) > 1:
        # Command line usage
        # python inference.py '{"feature1": value1, "feature2": value2, ...}'
        input_str = sys.argv[1]
        input_data = json.loads(input_str)
        result = predict(input_data)
        print(f"Prediction: {result}")
    else:
        # Interactive usage
        model, metadata = load_model()
        print(f"Model: {metadata['model_name']}")
        print(f"Features needed: {metadata['feature_columns']}")
        print("Enter feature values:")
        
        input_data = {}
        for feature in metadata['feature_columns']:
            value = float(input(f"{feature}: "))
            input_data[feature] = value
        
        result = predict(input_data)
        print(f"Prediction: {result}")
'''
            
            # Replace placeholders in inference script
            model_filename = os.path.basename(model_path)
            metadata_filename = os.path.basename(metadata_path)
            inference_script = inference_script.replace('MODELFILE', model_filename)
            inference_script = inference_script.replace('METADATAFILE', metadata_filename)
            
            inference_path = os.path.join(export_dir, 'inference.py')
            with open(inference_path, 'w') as f:
                f.write(inference_script)
            
            # Create requirements.txt for the export
            export_requirements = '''pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
joblib==1.3.2
'''
            requirements_path = os.path.join(export_dir, 'requirements.txt')
            with open(requirements_path, 'w') as f:
                f.write(export_requirements)
            
            # Create README for the export
            readme_content = f'''# ML Model Export - {model_name}

This export contains a trained machine learning model and everything needed to make predictions.

## Contents

- `{model_filename}`: Trained model file
- `{metadata_filename}`: Model metadata and configuration
- `dataset.csv`: Training dataset used (if available)
- `inference.py`: Script for making predictions
- `requirements.txt`: Python dependencies

## Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Make Predictions

#### Interactive Mode
```bash
python inference.py
```

#### Command Line Mode
```bash
python inference.py '{{"feature1": value1, "feature2": value2}}'
```

### 3. In Python Code
```python
from inference import predict

# Make prediction
result = predict({{"feature1": value1, "feature2": value2}})
print(f"Prediction: {{result}}")
```

## Model Information

- **Model Type**: {model_name}
- **Features**: {trained_models_info.get('feature_columns', [])}
- **Target**: {trained_models_info.get('target_column', 'N/A')}
- **Export Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Model Performance

'''
            
            # Add performance metrics if available
            if trained_models_info and 'results' in trained_models_info:
                for result in trained_models_info['results']:
                    if result['model'] == model_name:
                        readme_content += f'''- **R² Score**: {result['r2_score']}
- **RMSE**: {result['rmse']}
- **MAE**: {result['mae']}
'''
                        break
            
            readme_path = os.path.join(export_dir, 'README.md')
            with open(readme_path, 'w') as f:
                f.write(readme_content)
            
            # Create ZIP file
            zip_filename = f'ml_model_{model_name.replace(" ", "_").lower()}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.zip'
            zip_path = os.path.join(temp_dir, zip_filename)
            
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for root, dirs, files in os.walk(export_dir):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, export_dir)
                        zipf.write(file_path, arcname)
            
            # Copy to static folder for download
            static_zip_path = os.path.join('static', zip_filename)
            shutil.copy2(zip_path, static_zip_path)
            
            return jsonify({
                'success': True,
                'message': 'Model exported successfully',
                'download_url': f'/download/{zip_filename}'
            })
    
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/download/<filename>')
@login_required
def download_file(filename):
    try:
        return send_file(os.path.join('static', filename), as_attachment=True)
    except Exception as e:
        flash(f'Error downloading file: {str(e)}')
        return redirect(url_for('index'))

@app.route('/get_model_info')
@login_required
def get_model_info():
    global trained_models_info
    return jsonify(trained_models_info)

@app.route('/mlflow_ui')
@login_required
def mlflow_ui():
    """Redirect to MLflow UI"""
    return redirect('http://localhost:5051')

if __name__ == '__main__':
    print("🚀 Starting ML Model Trainer by JALENDAR REDDY")
    print("📊 MLflow UI will be available at: http://localhost:5051")
    print("🌐 Main application available at: http://localhost:5050")
    app.run(host='0.0.0.0', port=5000, debug=True)

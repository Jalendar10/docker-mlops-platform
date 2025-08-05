import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import mlflow
import mlflow.sklearn
import sys
import os
# Add project root to Python path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from src.ml.ml_trainer import MLModelTrainer
import tempfile
import zipfile
import os
from datetime import datetime
import base64
import shutil
import socket
import subprocess
import sys
import time

# Page configuration
st.set_page_config(
    page_title="MLOps Platform by JALENDAR REDDY",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Page config
st.set_page_config(
    page_title="ML Model Trainer by JALENDAR REDDY",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
}
.signature {
    position: fixed;
    bottom: 10px;
    right: 10px;
    background: rgba(0,0,0,0.7);
    color: white;
    padding: 5px 10px;
    border-radius: 5px;
    font-size: 12px;
    z-index: 1000;
}
.metric-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    padding: 1rem;
    border-radius: 10px;
    border-left: 4px solid #667eea;
}
</style>
""", unsafe_allow_html=True)

# Signature
st.markdown("""
<div class="signature">
    © 2025 JALENDAR REDDY - Advanced MLOps Platform
</div>
""", unsafe_allow_html=True)

# Authentication
def check_login():
    """Simple authentication"""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    
    if not st.session_state.authenticated:
        st.markdown("""
        <div class="main-header">
            <h1>🤖 ML Model Trainer</h1>
            <h3>Developed by JALENDAR REDDY</h3>
            <p>Advanced MLOps Platform with MLflow Integration</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("🔐 Login Required")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            with st.form("login_form"):
                st.info("**Demo Credentials:**\n\n**Username:** user\n\n**Password:** password")
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                login_button = st.form_submit_button("Login")
                
                if login_button:
                    if username == "user" and password == "password":
                        st.session_state.authenticated = True
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error("Invalid credentials!")
        return False
    return True

# Initialize session state
def init_session_state():
    if 'trainer' not in st.session_state:
        st.session_state.trainer = MLModelTrainer()
    if 'current_data' not in st.session_state:
        st.session_state.current_data = None
    if 'trained_models' not in st.session_state:
        st.session_state.trained_models = None
    if 'mlflow_run_id' not in st.session_state:
        st.session_state.mlflow_run_id = None

def main():
    if not check_login():
        return
    
    init_session_state()
    
    # MLflow setup
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("ML_Model_Training_Streamlit")
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 ML Model Trainer</h1>
        <h3>Developed by JALENDAR REDDY</h3>
        <p>Advanced MLOps Platform with Streamlit & MLflow Integration</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.title("🛠 Controls")
        
        # Logout button
        if st.button("🚪 Logout"):
            st.session_state.authenticated = False
            st.rerun()
        
        st.divider()
        
        # MLflow UI link
        st.markdown("### 📊 MLflow Tracking")
        st.info("MLflow UI available at: http://localhost:5001")
        
        st.divider()
        
        # Data loading section
        st.markdown("### 📁 Data Loading")
        data_option = st.radio(
            "Choose data source:",
            ["Upload CSV", "Sample Dataset"]
        )
        
        if data_option == "Upload CSV":
            uploaded_file = st.file_uploader(
                "Choose CSV file",
                type=['csv'],
                help="Upload your CSV file with numeric data"
            )
            
            if uploaded_file is not None:
                try:
                    st.session_state.current_data = pd.read_csv(uploaded_file)
                    st.success(f"✅ Data loaded: {st.session_state.current_data.shape}")
                except Exception as e:
                    st.error(f"Error loading file: {e}")
        
        else:
            sample_dataset = st.selectbox(
                "Select sample dataset:",
                ["", "diabetes", "regression_sample"]
            )
            
            if sample_dataset:
                try:
                    st.session_state.current_data = st.session_state.trainer.load_data(dataset_name=sample_dataset)
                    st.success(f"✅ Sample data loaded: {st.session_state.current_data.shape}")
                except Exception as e:
                    st.error(f"Error loading sample data: {e}")
    
    # Main content
    if st.session_state.current_data is not None:
        
        # Data preview
        with st.expander("📊 Data Preview", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Rows", st.session_state.current_data.shape[0])
            with col2:
                st.metric("Columns", st.session_state.current_data.shape[1])
            
            st.dataframe(st.session_state.current_data.head(), use_container_width=True)
            
            # Data info
            st.subheader("📈 Data Statistics")
            st.dataframe(st.session_state.current_data.describe(), use_container_width=True)
        
        # Feature selection
        st.subheader("🎯 Feature Selection")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            feature_columns = st.multiselect(
                "Select feature columns:",
                options=list(st.session_state.current_data.columns),
                help="Choose the input features for your model"
            )
        
        with col2:
            target_column = st.selectbox(
                "Select target column:",
                options=[""] + list(st.session_state.current_data.columns),
                help="Choose the column you want to predict"
            )
        
        # Model training
        if feature_columns and target_column:
            st.subheader("🤖 Model Training")
            
            if st.button("🚀 Train All Models", type="primary"):
                with st.spinner("Training models... This may take a moment."):
                    try:
                        # Start MLflow run
                        with mlflow.start_run(run_name=f"Streamlit_Training_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
                            st.session_state.mlflow_run_id = run.info.run_id
                            
                            # Log parameters
                            mlflow.log_param("features", feature_columns)
                            mlflow.log_param("target", target_column)
                            mlflow.log_param("dataset_shape", st.session_state.current_data.shape)
                            mlflow.log_param("developed_by", "JALENDAR REDDY")
                            mlflow.log_param("interface", "Streamlit")
                            
                            # Prepare and train
                            st.session_state.trainer.prepare_data(
                                st.session_state.current_data, 
                                feature_columns, 
                                target_column
                            )
                            
                            results = st.session_state.trainer.train_all_models()
                            st.session_state.trained_models = st.session_state.trainer.get_results_summary()
                            
                            # Log metrics
                            for model_name, metrics in st.session_state.trainer.results.items():
                                if 'error' not in metrics:
                                    mlflow.log_metric(f"{model_name}_r2_score", metrics['r2_score'])
                                    mlflow.log_metric(f"{model_name}_rmse", metrics['rmse'])
                                    mlflow.log_metric(f"{model_name}_mae", metrics['mae'])
                            
                            # Log best model
                            if st.session_state.trainer.best_model:
                                mlflow.sklearn.log_model(
                                    st.session_state.trainer.best_model, 
                                    f"best_model_{st.session_state.trainer.best_model_name}"
                                )
                        
                        st.success("✅ Model training completed!")
                        
                    except Exception as e:
                        st.error(f"Training failed: {e}")
            
            # Results display
            if st.session_state.trained_models:
                st.subheader("📊 Model Performance Results")
                
                # Create results dataframe
                results_df = pd.DataFrame(st.session_state.trained_models)
                
                # Performance table
                st.dataframe(
                    results_df.style.highlight_max(subset=['r2_score'], color='lightgreen'),
                    use_container_width=True
                )
                
                # Best model highlight
                best_model = results_df.loc[results_df['r2_score'].idxmax()]
                st.success(f"🏆 Best Model: **{best_model['model']}** (R² = {best_model['r2_score']})")
                
                # Visualizations
                col1, col2 = st.columns(2)
                
                with col1:
                    # R² Score comparison
                    fig_r2 = px.bar(
                        results_df, 
                        x='model', 
                        y='r2_score',
                        title='R² Score Comparison',
                        color='r2_score',
                        color_continuous_scale='viridis'
                    )
                    fig_r2.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_r2, use_container_width=True)
                
                with col2:
                    # RMSE comparison
                    fig_rmse = px.bar(
                        results_df, 
                        x='model', 
                        y='rmse',
                        title='RMSE Comparison',
                        color='rmse',
                        color_continuous_scale='reds_r'
                    )
                    fig_rmse.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_rmse, use_container_width=True)
                
                # Prediction section
                st.subheader("🔮 Make Predictions")
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown("#### Enter Feature Values:")
                    input_data = {}
                    
                    # Create input fields in columns
                    num_cols = min(3, len(feature_columns))
                    cols = st.columns(num_cols)
                    
                    for i, feature in enumerate(feature_columns):
                        with cols[i % num_cols]:
                            input_data[feature] = st.number_input(
                                f"{feature}:",
                                value=float(st.session_state.current_data[feature].mean()),
                                key=f"input_{feature}"
                            )
                    
                    # Model selection
                    model_options = [row['model'] for row in st.session_state.trained_models if row['status'] == 'Success']
                    selected_model = st.selectbox(
                        "Select model for prediction:",
                        options=["Best Model"] + model_options
                    )
                    
                    if st.button("🎯 Predict"):
                        try:
                            model_name = None if selected_model == "Best Model" else selected_model
                            prediction = st.session_state.trainer.predict(input_data, model_name)
                            
                            with col2:
                                st.markdown("#### Prediction Result:")
                                st.markdown(f"""
                                <div class="metric-card">
                                    <h2 style="color: #667eea;">{prediction:.4f}</h2>
                                    <p><strong>Model:</strong> {model_name or st.session_state.trainer.best_model_name}</p>
                                    <p><strong>Predicted by:</strong> JALENDAR REDDY's ML Platform</p>
                                </div>
                                """, unsafe_allow_html=True)
                                
                        except Exception as e:
                            st.error(f"Prediction failed: {e}")
                
                # Export section
                st.subheader("📦 Export Model")
                
                export_model = st.selectbox(
                    "Select model to export:",
                    options=["Best Model"] + model_options,
                    key="export_model"
                )
                
                if st.button("📥 Create Export Package"):
                    try:
                        with st.spinner("Creating export package..."):
                            model_name = None if export_model == "Best Model" else export_model
                            
                            # Create temporary directory
                            with tempfile.TemporaryDirectory() as temp_dir:
                                export_dir = os.path.join(temp_dir, 'ml_model_export')
                                os.makedirs(export_dir)
                                
                                # Save model
                                model_path, metadata_path = st.session_state.trainer.save_model(model_name, export_dir)
                                
                                # Save dataset
                                dataset_path = os.path.join(export_dir, 'dataset.csv')
                                st.session_state.current_data.to_csv(dataset_path, index=False)
                                
                                # Create inference script
                                inference_script = f'''
# ML Model Inference Script
# Developed by JALENDAR REDDY
# Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

import joblib
import pandas as pd
import json
import sys

def load_model():
    """Load the trained model"""
    model = joblib.load('{os.path.basename(model_path)}')
    with open('{os.path.basename(metadata_path)}', 'r') as f:
        metadata = json.load(f)
    return model, metadata

def predict(input_data):
    """Make prediction with the loaded model"""
    model, metadata = load_model()
    feature_columns = metadata['feature_columns']
    
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])[feature_columns]
    else:
        input_df = pd.DataFrame(input_data, columns=feature_columns)
    
    prediction = model.predict(input_df)
    return prediction[0] if len(prediction) == 1 else prediction

if __name__ == "__main__":
    print("ML Model Inference - Developed by JALENDAR REDDY")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        input_str = sys.argv[1]
        input_data = json.loads(input_str)
        result = predict(input_data)
        print(f"Prediction: {{result}}")
    else:
        model, metadata = load_model()
        print(f"Model: {{metadata['model_name']}}")
        print(f"Features: {{metadata['feature_columns']}}")
        print("Enter feature values:")
        
        input_data = {{}}
        for feature in metadata['feature_columns']:
            value = float(input(f"{{feature}}: "))
            input_data[feature] = value
        
        result = predict(input_data)
        print(f"Prediction: {{result}}")
'''
                                
                                inference_path = os.path.join(export_dir, 'inference.py')
                                with open(inference_path, 'w') as f:
                                    f.write(inference_script)
                                
                                # Create README
                                readme_content = f'''# ML Model Export - {export_model}

**Developed by JALENDAR REDDY**

This export contains a trained machine learning model created using JALENDAR REDDY's Advanced MLOps Platform.

## Contents

- `{os.path.basename(model_path)}`: Trained model file
- `{os.path.basename(metadata_path)}`: Model metadata and configuration  
- `dataset.csv`: Training dataset
- `inference.py`: Prediction script
- `requirements.txt`: Dependencies

## Model Information

- **Developer**: JALENDAR REDDY
- **Model Type**: {export_model}
- **Features**: {feature_columns}
- **Target**: {target_column}
- **Export Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Platform**: Advanced MLOps with Streamlit & MLflow

## Usage

```bash
pip install -r requirements.txt
python inference.py
```

---
© 2025 JALENDAR REDDY - Advanced MLOps Solutions
'''
                                
                                readme_path = os.path.join(export_dir, 'README.md')
                                with open(readme_path, 'w') as f:
                                    f.write(readme_content)
                                
                                # Create requirements
                                requirements_content = '''pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
joblib==1.3.2
'''
                                
                                req_path = os.path.join(export_dir, 'requirements.txt')
                                with open(req_path, 'w') as f:
                                    f.write(requirements_content)
                                
                                # Create ZIP
                                zip_filename = f'ml_model_{export_model.replace(" ", "_").lower()}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.zip'
                                zip_path = os.path.join(temp_dir, zip_filename)
                                
                                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                                    for root, dirs, files in os.walk(export_dir):
                                        for file in files:
                                            file_path = os.path.join(root, file)
                                            arcname = os.path.relpath(file_path, export_dir)
                                            zipf.write(file_path, arcname)
                                
                                # Provide download
                                with open(zip_path, 'rb') as f:
                                    zip_data = f.read()
                                
                                st.success("✅ Export package created successfully!")
                                st.download_button(
                                    label="📥 Download Export Package",
                                    data=zip_data,
                                    file_name=zip_filename,
                                    mime="application/zip"
                                )
                                
                    except Exception as e:
                        st.error(f"Export failed: {e}")
                
                # MLflow information
                if st.session_state.mlflow_run_id:
                    st.subheader("📊 MLflow Tracking")
                    st.info(f"**Run ID**: {st.session_state.mlflow_run_id}")
                    st.markdown("Visit the MLflow UI to view detailed experiment tracking and model artifacts.")
    
    else:
        st.info("👆 Please load data using the sidebar to get started")

if __name__ == "__main__":
    main()

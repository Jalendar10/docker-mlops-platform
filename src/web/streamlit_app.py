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
import math

# Page configuration
st.set_page_config(
    page_title="MLOps Platform by JALENDAR REDDY",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    padding: 1.5rem;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}
.signature {
    position: fixed;
    bottom: 10px;
    right: 10px;
    background: rgba(0,0,0,0.8);
    color: white;
    padding: 8px 15px;
    border-radius: 8px;
    font-size: 12px;
    z-index: 1000;
    font-weight: bold;
}
.metric-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    padding: 1.5rem;
    border-radius: 15px;
    border-left: 6px solid #667eea;
    margin: 10px 0;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}
.dataset-info {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 1rem;
    border-radius: 10px;
    margin: 1rem 0;
}
.success-box {
    background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
    padding: 1rem;
    border-radius: 10px;
    color: #2d5a3d;
    font-weight: bold;
}
.error-box {
    background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
    font-weight: bold;
}
.url-box {
    background: linear-gradient(135deg, #4ecdc4 0%, #44a08d 100%);
    padding: 1.5rem;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin: 1rem 0;
    font-size: 16px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Signature
st.markdown("""
<div class="signature">
    © 2025 JALENDAR REDDY - Advanced MLOps Platform
</div>
""", unsafe_allow_html=True)

# Authentication functions
def check_authentication():
    """Check if user is authenticated"""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    return st.session_state.authenticated

def login_page():
    """Display login page"""
    st.markdown("""
    <div class="main-header">
        <h1>🚀 Advanced MLOps Platform</h1>
        <h3>Developed by JALENDAR REDDY</h3>
        <p>Machine Learning Operations with Streamlit & MLflow</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🔐 Authentication Required")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.container():
            st.info("**🎯 Demo Credentials**\n\n**Username:** `user`\n\n**Password:** `password`")
            
            with st.form("login_form"):
                username = st.text_input("👤 Username", placeholder="Enter your username")
                password = st.text_input("🔒 Password", type="password", placeholder="Enter your password")
                login_button = st.form_submit_button("🚀 Login to Platform", use_container_width=True)
                
                if login_button:
                    if username == "user" and password == "password":
                        st.session_state.authenticated = True
                        st.success("✅ Authentication successful!")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("❌ Invalid credentials! Please try again.")

def check_port_availability(port):
    """Check if a port is available"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) != 0

def kill_port_process(port):
    """Kill process using a specific port"""
    try:
        if sys.platform == "darwin":  # macOS
            result = subprocess.run(['lsof', '-ti', f':{port}'], capture_output=True, text=True)
            if result.returncode == 0:
                pids = result.stdout.strip().split('\n')
                for pid in pids:
                    if pid:
                        subprocess.run(['kill', '-9', pid])
                return True
        elif sys.platform.startswith("linux"):  # Linux
            result = subprocess.run(['fuser', '-k', f'{port}/tcp'], capture_output=True, text=True)
            return result.returncode == 0
        return False
    except Exception:
        return False

def create_deployment_package():
    """Create a complete deployment package with setup scripts"""
    
    # Create temporary directory for the package
    with tempfile.TemporaryDirectory() as temp_dir:
        package_dir = os.path.join(temp_dir, 'mlops_platform_by_jalendar_reddy')
        os.makedirs(package_dir, exist_ok=True)
        
        # Copy all necessary files
        files_to_copy = [
            'streamlit_app.py', 'ml_trainer.py', 'requirements.txt', 
            'docker-compose.yml', 'Dockerfile', '.dockerignore'
        ]
        
        for file in files_to_copy:
            if os.path.exists(file):
                shutil.copy2(file, package_dir)
        
        # Create setup scripts
        setup_sh = '''#!/bin/bash

echo "🚀 MLOps Platform Setup Script"
echo "👨‍💻 Developed by JALENDAR REDDY"
echo "© 2025 JALENDAR REDDY - Advanced MLOps Solutions"
echo "=================================================="
echo ""

# Function to check if port is in use
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 0  # Port is in use
    else
        return 1  # Port is free
    fi
}

# Function to kill process on port
kill_port() {
    local port=$1
    echo "🔄 Killing processes on port $port..."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        lsof -ti:$port | xargs kill -9 2>/dev/null || true
    else
        # Linux
        fuser -k $port/tcp 2>/dev/null || true
    fi
    sleep 2
}

# Check required ports
STREAMLIT_PORT=8501
MLFLOW_PORT=5051

echo "🔍 Checking port availability..."

if check_port $STREAMLIT_PORT; then
    echo "⚠️  Port $STREAMLIT_PORT is in use!"
    read -p "Do you want to kill the process and continue? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        kill_port $STREAMLIT_PORT
    else
        echo "❌ Setup aborted. Please free port $STREAMLIT_PORT and try again."
        exit 1
    fi
fi

if check_port $MLFLOW_PORT; then
    echo "⚠️  Port $MLFLOW_PORT is in use!"
    read -p "Do you want to kill the process and continue? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        kill_port $MLFLOW_PORT
    else
        echo "❌ Setup aborted. Please free port $MLFLOW_PORT and try again."
        exit 1
    fi
fi

echo "✅ Ports are available"
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed!"
    echo "Please install Docker from: https://docs.docker.com/get-docker/"
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose is not installed!"
    echo "Please install Docker Compose from: https://docs.docker.com/compose/install/"
    exit 1
fi

echo "✅ Docker and Docker Compose are installed"
echo ""

# Stop any existing containers
echo "🛑 Stopping existing containers..."
docker-compose down 2>/dev/null || true

# Build and start containers
echo "🔨 Building and starting MLOps platform..."
if docker-compose up --build -d; then
    echo ""
    echo "✅ Platform started successfully!"
    echo ""
    echo "🌐 Access URLs:"
    echo "   ⚡ Streamlit App: http://localhost:8501"
    echo "   📈 MLflow UI: http://localhost:5051"
    echo ""
    echo "🔐 Login Credentials:"
    echo "   Username: user"
    echo "   Password: password"
    echo ""
    echo "👨‍💻 Platform developed by: JALENDAR REDDY"
    echo "🚀 Advanced MLOps with Streamlit & MLflow"
    echo ""
    
    # Wait for services to be ready
    echo "⏳ Waiting for services to be ready..."
    sleep 10
    
    # Open browser
    if command -v open &> /dev/null; then
        open http://localhost:8501
    elif command -v xdg-open &> /dev/null; then
        xdg-open http://localhost:8501
    fi
    
else
    echo "❌ Failed to start platform. Check Docker logs:"
    docker-compose logs
    exit 1
fi
'''

        setup_bat = '''@echo off
echo 🚀 MLOps Platform Setup Script
echo 👨‍💻 Developed by JALENDAR REDDY
echo © 2025 JALENDAR REDDY - Advanced MLOps Solutions
echo ==================================================
echo.

REM Check if Docker is installed
docker --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker is not installed!
    echo Please install Docker from: https://docs.docker.com/get-docker/
    pause
    exit /b 1
)

REM Check if Docker Compose is installed
docker-compose --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker Compose is not installed!
    echo Please install Docker Compose from: https://docs.docker.com/compose/install/
    pause
    exit /b 1
)

echo ✅ Docker and Docker Compose are installed
echo.

REM Stop any existing containers
echo 🛑 Stopping existing containers...
docker-compose down 2>nul

REM Build and start containers
echo 🔨 Building and starting MLOps platform...
docker-compose up --build -d
if errorlevel 1 (
    echo ❌ Failed to start platform. Check Docker logs:
    docker-compose logs
    pause
    exit /b 1
)

echo.
echo ✅ Platform started successfully!
echo.
echo 🌐 Access URLs:
echo    ⚡ Streamlit App: http://localhost:8501
echo    📈 MLflow UI: http://localhost:5051
echo.
echo 🔐 Login Credentials:
echo    Username: user
echo    Password: password
echo.
echo 👨‍💻 Platform developed by: JALENDAR REDDY
echo 🚀 Advanced MLOps with Streamlit ^& MLflow
echo.

REM Wait for services to be ready
echo ⏳ Waiting for services to be ready...
timeout /t 10 /nobreak >nul

REM Open browser
start http://localhost:8501

pause
'''

        # Create comprehensive README
        readme_content = '''# 🚀 Advanced MLOps Platform by JALENDAR REDDY

## Overview

A comprehensive Machine Learning Operations platform featuring:
- **🎯 Streamlit**: Modern interactive interface
- **📊 MLflow**: Experiment tracking and model management  
- **🤖 15+ ML Algorithms**: Regression and Classification
- **📂 20+ Datasets**: Toy, real-world, and generated datasets
- **🐳 Docker Support**: Containerized deployment
- **⚡ One-Click Setup**: Automated installation scripts

### 👨‍💻 Developed by JALENDAR REDDY
© 2025 JALENDAR REDDY - All Rights Reserved

---

## 🚀 Quick Start

### Prerequisites
- Docker Desktop
- Docker Compose

### Installation

#### macOS/Linux:
```bash
chmod +x setup.sh
./setup.sh
```

#### Windows:
```cmd
setup.bat
```

---

## 🌐 Access URLs

After successful setup:

- **🎯 Streamlit App**: http://localhost:8501
- **📊 MLflow UI**: http://localhost:5051

---

## 🔐 Login Credentials

- **Username**: `user`
- **Password**: `password`

---

## 📊 Available Datasets

### 🧸 Toy Datasets
- **Iris**: Flower species classification
- **Diabetes**: Disease progression prediction
- **Digits**: Handwritten digit recognition
- **Wine**: Wine quality classification
- **Breast Cancer**: Cancer diagnosis
- **Linnerud**: Exercise physiology

### 🌍 Real World Datasets
- **California Housing**: Real estate prices
- **Olivetti Faces**: Face recognition
- **Forest Covtypes**: Forest cover classification

### 🎲 Generated Datasets
- **Regression Sample**: Synthetic regression data
- **Classification Sample**: Multi-class classification
- **Blobs**: Clustered data points
- **Circles**: Circular patterns
- **Moons**: Half-moon shapes
- **Swiss Roll**: 3D manifold data
- **Gaussian Quantiles**: Quantile-based classes

---

## 🤖 Machine Learning Models

### 📈 Regression Models
- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Support Vector Regression
- K-Neighbors Regressor
- Decision Tree Regressor

### 🎯 Classification Models
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier
- Support Vector Machine
- Naive Bayes
- K-Neighbors Classifier
- Decision Tree Classifier

---

## ⭐ Key Features

### 🎮 Core Functionality
- **📤 Data Upload**: CSV files or built-in datasets
- **🔍 Auto Detection**: Regression vs Classification
- **🏃 Batch Training**: Multiple models simultaneously
- **📊 Performance Metrics**: Comprehensive evaluation
- **📈 Visualizations**: Interactive plots and charts
- **💾 Model Export**: Download trained models
- **🔬 Experiment Tracking**: MLflow integration

### 🔧 Advanced Features
- **🔌 Port Management**: Automatic conflict resolution
- **⚠️ Error Handling**: Comprehensive error reporting
- **📦 Deployment Package**: Complete setup automation
- **🖥️ Cross-Platform**: Windows, macOS, Linux

---

## 📁 Project Structure

```
mlops_platform_by_jalendar_reddy/
├── 📱 streamlit_app.py          # Main Streamlit application
├── 🧠 ml_trainer.py             # ML training engine
├── 📋 requirements.txt          # Python dependencies
├── 🐳 docker-compose.yml        # Docker services
├── 🐳 Dockerfile               # Container definition
├── 🛠️ setup.sh                 # Unix setup script
├── 🛠️ setup.bat                # Windows setup script
├── 📖 README.md                # Documentation
└── 🚫 .dockerignore            # Docker ignore file
```

---

## 🔧 Troubleshooting

### 🔌 Port Conflicts
If ports 8501 or 5051 are in use:
- Setup script auto-detects and offers to kill processes
- Manually change ports in `docker-compose.yml`

### 🐳 Docker Issues
```bash
# Check Docker status
docker --version
docker-compose --version

# View logs
docker-compose logs

# Restart services
docker-compose restart

# Clean rebuild
docker-compose down
docker-compose up --build
```

### 🔒 Permission Issues (macOS/Linux)
```bash
chmod +x setup.sh
sudo ./setup.sh
```

---

## 🎯 Usage Guide

### 1. 🚀 Launch Platform
Run setup script and access Streamlit interface

### 2. 🔐 Login
Use provided credentials to authenticate

### 3. 📊 Load Data
- Upload CSV file, or
- Select from 20+ built-in datasets

### 4. ⚙️ Configure Training
- Select features and target
- Platform auto-detects problem type

### 5. 🏃 Train Models
- Train multiple models simultaneously
- View real-time progress and results

### 6. 📈 Analyze Results
- Compare model performance
- View interactive visualizations
- Examine detailed metrics

### 7. 💾 Export Models
- Download complete model packages
- Includes inference scripts and documentation

### 8. 🔬 Track Experiments
- View MLflow UI for experiment history
- Compare runs and parameters

---

## 🆘 Support

For issues or questions:
1. ✅ Check troubleshooting section
2. 📋 Review Docker logs: `docker-compose logs`
3. 🔍 Verify prerequisites installation
4. 🔌 Check port availability

---

## 📝 License

© 2025 JALENDAR REDDY - All Rights Reserved

Proprietary and confidential software. Unauthorized copying, distribution, or modification is strictly prohibited.

---

## 🏆 About the Developer

**JALENDAR REDDY** - ML Engineer & MLOps Specialist

Expertise in:
- 🤖 Machine Learning Operations
- 🔄 Automated ML Pipelines
- 🐳 Containerized Deployments
- 📊 Experiment Tracking
- 🚀 Production ML Systems

### 🎖️ Platform Achievements:
- ✅ 20+ Integrated Datasets
- ✅ 15+ ML Algorithms  
- ✅ Automated Deployment
- ✅ Enterprise Security
- ✅ Cross-Platform Support
- ✅ Real-time Monitoring

---

**🚀 Empowering Machine Learning Excellence!**

*Built with ❤️ by JALENDAR REDDY*
'''

        # Write all files
        with open(os.path.join(package_dir, 'setup.sh'), 'w') as f:
            f.write(setup_sh)
        
        with open(os.path.join(package_dir, 'setup.bat'), 'w') as f:
            f.write(setup_bat)
            
        with open(os.path.join(package_dir, 'README.md'), 'w') as f:
            f.write(readme_content)
        
        # Make setup.sh executable
        os.chmod(os.path.join(package_dir, 'setup.sh'), 0o755)
        
        # Create ZIP file
        zip_filename = f'mlops_platform_by_jalendar_reddy_{datetime.now().strftime("%Y%m%d_%H%M%S")}.zip'
        zip_path = os.path.join(temp_dir, zip_filename)
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(package_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, temp_dir)
                    zipf.write(file_path, arcname)
        
        # Read the zip file for download
        with open(zip_path, 'rb') as f:
            zip_data = f.read()
        
        return zip_data, zip_filename

def display_urls():
    """Display platform URLs"""
    st.markdown("""
    <div class="url-box">
        <h3>🌐 Platform Access URLs</h3>
        <p><strong>🎯 Streamlit App:</strong> <a href="http://localhost:8501" target="_blank">http://localhost:8501</a></p>
        <p><strong>📊 MLflow UI:</strong> <a href="http://localhost:5051" target="_blank">http://localhost:5051</a></p>
    </div>
    """, unsafe_allow_html=True)

def main():
    """Main application"""
    
    # Check authentication
    if not check_authentication():
        login_page()
        return
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1>🚀 Advanced MLOps Platform</h1>
        <h3>Developed by JALENDAR REDDY</h3>
        <p>Machine Learning Operations with 20+ Datasets & 15+ Algorithms</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Display URLs
    display_urls()
    
    # Initialize MLflow
    # Configure MLflow tracking URI for Docker environment
    mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("Advanced_MLOps_Experiments_by_JALENDAR_REDDY")
    
    # Initialize session state
    if 'trainer' not in st.session_state:
        st.session_state.trainer = MLModelTrainer()
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'trained_models' not in st.session_state:
        st.session_state.trained_models = {}
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎛️ Control Panel")
        st.markdown("**👨‍💻 JALENDAR REDDY**")
        
        # Logout button
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.rerun()
        
        # Platform actions
        st.markdown("---")
        st.markdown("### 🚀 Platform Actions")
        
        # Create deployment package
        if st.button("📦 Create Deployment Package", use_container_width=True):
            with st.spinner("Creating deployment package..."):
                try:
                    zip_data, zip_filename = create_deployment_package()
                    st.success("✅ Package created successfully!")
                    st.download_button(
                        label="⬇️ Download Complete Package",
                        data=zip_data,
                        file_name=zip_filename,
                        mime="application/zip",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"❌ Error creating package: {str(e)}")
        
        # Port management
        st.markdown("---")
        st.markdown("### 🔌 Port Management")
        
        streamlit_available = check_port_availability(8501)
        mlflow_available = check_port_availability(5051)
        
        if not streamlit_available:
            st.warning("⚠️ Port 8501 in use")
            if st.button("🔄 Kill Port 8501", use_container_width=True):
                if kill_port_process(8501):
                    st.success("✅ Port 8501 freed")
                else:
                    st.error("❌ Failed to free port")
        else:
            st.success("✅ Port 8501 available")
            
        if not mlflow_available:
            st.warning("⚠️ Port 5051 in use")
            if st.button("🔄 Kill Port 5051", use_container_width=True):
                if kill_port_process(5051):
                    st.success("✅ Port 5051 freed")
                else:
                    st.error("❌ Failed to free port")
        else:
            st.success("✅ Port 5051 available")
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Loading", "🤖 Model Training", "📈 Results & Visualization", "💾 Model Export"])
    
    with tab1:
        st.markdown("### 📊 Data Loading & Exploration")
        
        # Data loading options
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📤 Upload Custom Dataset")
            uploaded_file = st.file_uploader(
                "Choose a CSV file",
                type=['csv'],
                help="Upload your own dataset in CSV format"
            )
            
            if uploaded_file is not None:
                try:
                    st.session_state.data = pd.read_csv(uploaded_file)
                    st.success(f"✅ Loaded {st.session_state.data.shape[0]} rows, {st.session_state.data.shape[1]} columns")
                except Exception as e:
                    st.error(f"❌ Error loading file: {str(e)}")
        
        with col2:
            st.markdown("#### 📂 Built-in Datasets")
            
            # Get available datasets
            available_datasets = st.session_state.trainer.get_available_datasets()
            
            # Dataset category selection
            category = st.selectbox(
                "Select Dataset Category",
                list(available_datasets.keys()),
                help="Choose from toy, real-world, or generated datasets"
            )
            
            # Dataset selection
            dataset = st.selectbox(
                "Select Dataset",
                available_datasets[category],
                help="Choose a specific dataset from the selected category"
            )
            
            if st.button("📥 Load Dataset", use_container_width=True):
                try:
                    with st.spinner(f"Loading {dataset} dataset..."):
                        st.session_state.data = st.session_state.trainer.load_sample_data(dataset)
                        st.success(f"✅ Loaded {dataset} dataset successfully!")
                except Exception as e:
                    st.error(f"❌ Error loading dataset: {str(e)}")
        
        # Display data information
        if st.session_state.data is not None:
            st.markdown("---")
            st.markdown("### 📋 Dataset Information")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📏 Rows", st.session_state.data.shape[0])
            with col2:
                st.metric("📊 Columns", st.session_state.data.shape[1])
            with col3:
                st.metric("💾 Memory", f"{st.session_state.data.memory_usage().sum() / 1024:.1f} KB")
            with col4:
                st.metric("❓ Missing", st.session_state.data.isnull().sum().sum())
            
            # Data preview
            st.markdown("#### 👀 Data Preview")
            st.dataframe(st.session_state.data.head(10), use_container_width=True)
            
            # Basic statistics
            if st.checkbox("📊 Show Statistical Summary"):
                st.markdown("#### 📈 Statistical Summary")
                st.dataframe(st.session_state.data.describe(), use_container_width=True)
            
            # Data types
            if st.checkbox("🔍 Show Data Types"):
                st.markdown("#### 🏷️ Column Data Types")
                dtypes_df = pd.DataFrame({
                    'Column': st.session_state.data.columns,
                    'Data Type': st.session_state.data.dtypes.astype(str),
                    'Non-Null Count': st.session_state.data.count().values,
                    'Null Count': st.session_state.data.isnull().sum().values
                })
                st.dataframe(dtypes_df, use_container_width=True)
    
    with tab2:
        st.markdown("### 🤖 Model Training Configuration")
        
        # Dataset selection in training tab
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📂 Select Dataset")
            # Get available datasets
            available_datasets = st.session_state.trainer.get_available_datasets()
            
            # Dataset category selection
            category = st.selectbox(
                "Dataset Category",
                list(available_datasets.keys()),
                help="Choose from toy, real-world, or generated datasets",
                key="training_category"
            )
            
            # Dataset selection
            dataset = st.selectbox(
                "Dataset",
                available_datasets[category],
                help="Choose a specific dataset from the selected category",
                key="training_dataset"
            )
            
            if st.button("📥 Load Dataset for Training", use_container_width=True):
                try:
                    with st.spinner(f"Loading {dataset} dataset..."):
                        st.session_state.data = st.session_state.trainer.load_sample_data(dataset)
                        st.success(f"✅ Loaded {dataset} dataset - {st.session_state.data.shape[0]} rows, {st.session_state.data.shape[1]} columns")
                        st.rerun()
                except Exception as e:
                    st.error(f"❌ Error loading dataset: {str(e)}")
        
        with col2:
            if st.session_state.data is not None:
                st.markdown("#### 📊 Dataset Overview")
                st.write(f"**Shape:** {st.session_state.data.shape[0]} rows × {st.session_state.data.shape[1]} columns")
                st.write("**Sample Data:**")
                st.dataframe(st.session_state.data.head(3), use_container_width=True)
            else:
                st.info("👈 Load a dataset to begin training")
        
        if st.session_state.data is None:
            st.warning("⚠️ Please load a dataset first.")
            return
        
        # Feature and target selection
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🎯 Select Features")
            feature_columns = st.multiselect(
                "Choose feature columns",
                options=list(st.session_state.data.columns),
                default=[col for col in st.session_state.data.columns if col != 'target'],
                help="Select the input features for training"
            )
        
        with col2:
            st.markdown("#### 🏆 Select Target")
            target_column = st.selectbox(
                "Choose target column",
                options=list(st.session_state.data.columns),
                index=list(st.session_state.data.columns).index('target') if 'target' in st.session_state.data.columns else 0,
                help="Select the target variable to predict"
            )
        
        # Training configuration
        st.markdown("---")
        st.markdown("#### ⚙️ Training Configuration")
        
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider(
                "Test Set Size",
                min_value=0.1,
                max_value=0.5,
                value=0.2,
                step=0.05,
                help="Proportion of data to use for testing"
            )
        
        with col2:
            if st.session_state.data is not None and target_column:
                unique_targets = len(st.session_state.data[target_column].unique())
                if unique_targets <= 20:
                    problem_type = "🎯 Classification"
                else:
                    problem_type = "📈 Regression"
                st.info(f"**Detected Problem Type:** {problem_type}")
        
        # Start training
        if st.button("🚀 Start Training", use_container_width=True, type="primary"):
            if not feature_columns:
                st.error("❌ Please select at least one feature column.")
                return
            
            if not target_column:
                st.error("❌ Please select a target column.")
                return
            
            try:
                # Create placeholders for real-time updates
                status_placeholder = st.empty()
                logs_placeholder = st.empty()
                progress_placeholder = st.empty()
                
                with status_placeholder.container():
                    st.info("🔄 Starting training process...")
                
                # Prepare data
                st.session_state.trainer.prepare_data(
                    st.session_state.data,
                    feature_columns,
                    target_column,
                    test_size
                )
                
                # Get the current run ID
                current_run_id = st.session_state.trainer.current_run_id
                
                with status_placeholder.container():
                    st.info(f"📋 Training Run ID: `{current_run_id}`")
                    st.info("🔄 Training models... This may take a few minutes.")
                
                # Start MLflow run
                with mlflow.start_run(run_name=f"Training_{current_run_id}"):
                    # Log parameters
                    mlflow.log_param("run_id", current_run_id)
                    mlflow.log_param("features", feature_columns)
                    mlflow.log_param("target", target_column)
                    mlflow.log_param("test_size", test_size)
                    mlflow.log_param("dataset_shape", st.session_state.data.shape)
                    mlflow.log_param("problem_type", st.session_state.trainer.problem_type)
                    mlflow.log_param("developed_by", "JALENDAR REDDY")
                    
                    # Train models with real-time log updates
                    results = st.session_state.trainer.train_all_models()
                    
                    # Display final logs
                    final_logs = st.session_state.trainer.get_run_logs(current_run_id)
                    if final_logs:
                        with logs_placeholder.container():
                            st.markdown("#### 📝 Training Logs")
                            log_text = "\n".join([f"[{log['timestamp']}] {log['level']}: {log['message']}" for log in final_logs])
                            st.text_area("", value=log_text, height=200, disabled=True)
                    
                    # Log metrics
                    run_results = st.session_state.trainer.get_run_results(current_run_id)
                    for model_name, metrics in run_results.items():
                        if 'error' not in metrics:
                            for metric_name, value in metrics.items():
                                if isinstance(value, (int, float)) and not math.isnan(value) and not math.isinf(value):
                                    mlflow.log_metric(f"{model_name}_{metric_name}", value)
                    
                    # Log best model
                    if st.session_state.trainer.best_model:
                        mlflow.sklearn.log_model(
                            st.session_state.trainer.best_model,
                            f"best_model_{st.session_state.trainer.best_model_name.replace(' ', '_')}"
                        )
                
                st.session_state.trained_models = st.session_state.trainer.trained_models
                
                # Display run metadata
                run_metadata = st.session_state.trainer.get_run_metadata(current_run_id)
                with status_placeholder.container():
                    st.success("✅ Training completed successfully!")
                    st.json({
                        "Run ID": run_metadata['id'],
                        "Timestamp": run_metadata['timestamp'],
                        "Problem Type": run_metadata['problem_type'],
                        "Dataset Shape": run_metadata['dataset_shape'],
                        "Best Model": run_metadata.get('best_model', 'None'),
                        "Status": run_metadata['status'],
                        "Total Logs": run_metadata['total_logs']
                    })
                    
            except Exception as e:
                st.error(f"❌ Training failed: {str(e)}")
                import traceback
                st.text_area("Error Details:", value=traceback.format_exc(), height=200)
    
    with tab3:
        st.markdown("### 📈 Results & Visualization")
        
        # Training Run History
        st.markdown("#### 📋 Training Run History")
        all_runs = st.session_state.trainer.list_all_runs()
        
        if all_runs:
            # Create dropdown to select run
            selected_run = st.selectbox(
                "Select Training Run:",
                options=all_runs,
                index=len(all_runs)-1 if all_runs else 0,
                format_func=lambda x: f"Run {x[:8]}... ({st.session_state.trainer.get_run_metadata(x).get('timestamp', 'Unknown')})"
            )
            
            # Display run metadata
            if selected_run:
                run_metadata = st.session_state.trainer.get_run_metadata(selected_run)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Run ID", run_metadata['id'][:8] + "...")
                with col2:
                    st.metric("Problem Type", run_metadata['problem_type'])
                with col3:
                    st.metric("Status", run_metadata['status'])
                
                # Show run logs
                with st.expander("📝 View Training Logs", expanded=False):
                    run_logs = st.session_state.trainer.get_run_logs(selected_run)
                    if run_logs:
                        log_text = "\n".join([f"[{log['timestamp']}] {log['level']}: {log['message']}" for log in run_logs])
                        st.text_area("Training Logs", value=log_text, height=300, disabled=True)
                    else:
                        st.info("No logs available for this run")
                
                # Get results for selected run
                run_results = st.session_state.trainer.get_run_results(selected_run)
                if run_results:
                    st.session_state.trainer.results = run_results  # Update current results display
        
        if not st.session_state.trainer.results:
            st.warning("⚠️ No training results available. Please train models first.")
            return
        
        # Results summary
        st.markdown("#### 🏆 Model Performance Summary")
        results_df = pd.DataFrame(st.session_state.trainer.get_results_summary())
        
        # Highlight best model
        def highlight_best(row):
            if row.get('is_best', False):
                return ['background-color: #90EE90'] * len(row)
            return [''] * len(row)
        
        if not results_df.empty:
            styled_df = results_df.style.apply(highlight_best, axis=1)
            st.dataframe(styled_df, use_container_width=True)
        
        # Performance visualization
        st.markdown("---")
        st.markdown("#### 📊 Performance Visualization")
        
        if st.session_state.trainer.problem_type == 'regression':
            # Regression metrics
            col1, col2 = st.columns(2)
            
            with col1:
                # R² Score comparison
                if not results_df.empty and 'r2_score' in results_df.columns:
                    valid_results = results_df[results_df['r2_score'].notna()]
                    if not valid_results.empty:
                        fig = px.bar(
                            valid_results,
                            x='model',
                            y='r2_score',
                            title='R² Score Comparison',
                            color='r2_score',
                            color_continuous_scale='viridis'
                        )
                        fig.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # RMSE comparison
                if not results_df.empty and 'rmse' in results_df.columns:
                    valid_results = results_df[results_df['rmse'].notna()]
                    if not valid_results.empty:
                        fig = px.bar(
                            valid_results,
                            x='model',
                            y='rmse',
                            title='RMSE Comparison (Lower is Better)',
                            color='rmse',
                            color_continuous_scale='viridis_r'
                        )
                        fig.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig, use_container_width=True)
        
        else:
            # Classification metrics
            col1, col2 = st.columns(2)
            
            with col1:
                # Accuracy comparison
                if not results_df.empty and 'accuracy' in results_df.columns:
                    valid_results = results_df[results_df['accuracy'].notna()]
                    if not valid_results.empty:
                        fig = px.bar(
                            valid_results,
                            x='model',
                            y='accuracy',
                            title='Accuracy Comparison',
                            color='accuracy',
                            color_continuous_scale='viridis'
                        )
                        fig.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # F1 Score comparison
                if not results_df.empty and 'f1_score' in results_df.columns:
                    valid_results = results_df[results_df['f1_score'].notna()]
                    if not valid_results.empty:
                        fig = px.bar(
                            valid_results,
                            x='model',
                            y='f1_score',
                            title='F1 Score Comparison',
                            color='f1_score',
                            color_continuous_scale='viridis'
                        )
                        fig.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig, use_container_width=True)
        
        # Best model information
        if st.session_state.trainer.best_model_name:
            st.markdown("---")
            st.markdown("#### 🏆 Best Model Details")
            
            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown(f"**Best Model:** {st.session_state.trainer.best_model_name}")
                
                best_metrics = st.session_state.trainer.results[st.session_state.trainer.best_model_name]
                
                if st.session_state.trainer.problem_type == 'regression':
                    st.markdown(f"**R² Score:** {best_metrics['r2_score']:.4f}")
                    st.markdown(f"**RMSE:** {best_metrics['rmse']:.4f}")
                    st.markdown(f"**MAE:** {best_metrics['mae']:.4f}")
                else:
                    st.markdown(f"**Accuracy:** {best_metrics['accuracy']:.4f}")
                    st.markdown(f"**Precision:** {best_metrics['precision']:.4f}")
                    st.markdown(f"**Recall:** {best_metrics['recall']:.4f}")
                    st.markdown(f"**F1 Score:** {best_metrics['f1_score']:.4f}")
            
            with col2:
                st.success("🎯 Recommended for deployment")
        
        # Enhanced Data Visualizations
        st.markdown("---")
        st.markdown("#### 🎨 Enhanced Data Visualizations")
        
        # Feature correlation heatmap
        if st.session_state.data is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("##### 🔗 Feature Correlation Matrix")
                numeric_cols = st.session_state.data.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 1:
                    corr_matrix = st.session_state.data[numeric_cols].corr()
                    fig = px.imshow(
                        corr_matrix,
                        text_auto=True,
                        aspect="auto",
                        title="Feature Correlation Heatmap",
                        color_continuous_scale='RdBu'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Not enough numeric features for correlation analysis")
            
            with col2:
                st.markdown("##### 📈 Feature Distribution")
                if len(numeric_cols) > 0:
                    selected_feature = st.selectbox(
                        "Select feature to analyze:",
                        numeric_cols,
                        key="feature_dist"
                    )
                    
                    fig = px.histogram(
                        st.session_state.data,
                        x=selected_feature,
                        nbins=30,
                        title=f"Distribution of {selected_feature}",
                        marginal="box"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        # Model comparison radar chart
        if st.session_state.trainer.results and len(st.session_state.trainer.results) > 1:
            st.markdown("---")
            st.markdown("##### 🎯 Model Performance Radar Chart")
            
            # Prepare data for radar chart
            radar_data = []
            if st.session_state.trainer.problem_type == 'regression':
                for model_name, metrics in st.session_state.trainer.results.items():
                    if 'error' not in metrics:
                        # Normalize R2 (0-1), invert RMSE and MAE for better visualization
                        r2_norm = max(0, metrics['r2_score'])
                        rmse_norm = 1 / (1 + metrics['rmse']) if metrics['rmse'] > 0 else 0
                        mae_norm = 1 / (1 + metrics['mae']) if metrics['mae'] > 0 else 0
                        
                        radar_data.append({
                            'Model': model_name,
                            'R² Score': r2_norm,
                            'RMSE (inv)': rmse_norm,
                            'MAE (inv)': mae_norm
                        })
            else:
                for model_name, metrics in st.session_state.trainer.results.items():
                    if 'error' not in metrics:
                        radar_data.append({
                            'Model': model_name,
                            'Accuracy': metrics['accuracy'],
                            'Precision': metrics['precision'],
                            'Recall': metrics['recall'],
                            'F1 Score': metrics['f1_score']
                        })
            
            if radar_data:
                df_radar = pd.DataFrame(radar_data)
                
                # Create radar chart
                fig = go.Figure()
                
                if st.session_state.trainer.problem_type == 'regression':
                    metrics_cols = ['R² Score', 'RMSE (inv)', 'MAE (inv)']
                else:
                    metrics_cols = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
                
                for _, row in df_radar.iterrows():
                    fig.add_trace(go.Scatterpolar(
                        r=[row[col] for col in metrics_cols],
                        theta=metrics_cols,
                        fill='toself',
                        name=row['Model']
                    ))
                
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 1])
                    ),
                    showlegend=True,
                    title="Model Performance Comparison (Radar Chart)"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Training insights
        st.markdown("---")
        st.markdown("##### 🧠 Training Insights")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "🎯 Total Models Trained",
                len(st.session_state.trainer.results),
                delta=None
            )
        
        with col2:
            successful_models = len([r for r in st.session_state.trainer.results.values() if 'error' not in r])
            st.metric(
                "✅ Successful Trainings",
                successful_models,
                delta=f"{(successful_models/len(st.session_state.trainer.results)*100):.1f}%" if st.session_state.trainer.results else "0%"
            )
        
        with col3:
            if st.session_state.trainer.problem_type == 'regression':
                best_score = max([r['r2_score'] for r in st.session_state.trainer.results.values() if 'error' not in r], default=0)
                st.metric(
                    "🏆 Best R² Score",
                    f"{best_score:.4f}",
                    delta=None
                )
            else:
                best_score = max([r['accuracy'] for r in st.session_state.trainer.results.values() if 'error' not in r], default=0)
                st.metric(
                    "🏆 Best Accuracy",
                    f"{best_score:.4f}",
                    delta=None
                )
    
    with tab4:
        st.markdown("### 💾 Model Export & Deployment")
        
        if not st.session_state.trained_models:
            st.warning("⚠️ No trained models available for export.")
            return
        
        # Model selection for export
        st.markdown("#### 🎯 Select Model to Export")
        
        model_names = list(st.session_state.trained_models.keys())
        selected_model = st.selectbox(
            "Choose model",
            options=model_names,
            index=model_names.index(st.session_state.trainer.best_model_name) if st.session_state.trainer.best_model_name in model_names else 0,
            help="Select the model you want to export"
        )
        
        # Export options
        st.markdown("#### ⚙️ Deployment Package Contents")
        st.markdown("""
        The deployment package includes:
        - ✅ **Trained ML Model**: Serialized model file
        - ✅ **FastAPI Service**: REST API for predictions
        - ✅ **Docker Configuration**: Dockerfile and docker-compose.yml
        - ✅ **Setup Scripts**: Automated deployment for Windows (.bat) and Unix (.sh)
        - ✅ **Documentation**: Complete setup and usage instructions
        - ✅ **Health Monitoring**: API health checks and logging
        
        **System Requirements Check:**
        """)
        
        # Check Docker status
        docker_status = st.session_state.trainer.check_docker_status()
        if docker_status['status'] == 'ready':
            st.success(f"✅ Docker is ready: {docker_status['message']}")
        elif docker_status['status'] == 'not_running':
            st.warning(f"⚠️ {docker_status['message']}")
        elif docker_status['status'] == 'not_installed':
            st.error(f"❌ {docker_status['message']}")
        else:
            st.info(f"ℹ️ {docker_status['message']}")
        
        st.markdown("---")
        
        # Export button
        if st.button("📦 Create Deployment Package", use_container_width=True, type="primary"):
            try:
                with st.spinner("Creating deployment package..."):
                    # Use the new export functionality from ml_trainer
                    result = st.session_state.trainer.export_model_deployment(
                        model_name=selected_model,
                        export_path=f"./exported_model_{selected_model.replace(' ', '_').lower()}"
                    )
                
                if result['success']:
                    st.success("✅ Deployment package created successfully!")
                    
                    # Show package details
                    st.markdown("#### 📋 Package Details")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.info(f"**Model**: {result['model_name']}")
                        st.info(f"**Docker Status**: {result['docker_status']['message']}")
                    
                    with col2:
                        st.info(f"**Package Path**: {os.path.basename(result['zip_path'])}")
                        st.info(f"**Export Path**: {os.path.basename(result['export_path'])}")
                    
                    # Download the ZIP file
                    if os.path.exists(result['zip_path']):
                        with open(result['zip_path'], 'rb') as f:
                            zip_data = f.read()
                        
                        st.download_button(
                            label=f"⬇️ Download {selected_model} Deployment Package",
                            data=zip_data,
                            file_name=os.path.basename(result['zip_path']),
                            mime="application/zip",
                            use_container_width=True
                        )
                    
                    # Show deployment instructions
                    st.markdown("#### 🚀 Deployment Instructions")
                    st.markdown("""
                    **For Windows Users:**
                    1. Extract the downloaded ZIP file
                    2. Double-click `deploy.bat` or run in Command Prompt
                    
                    **For Unix/Linux/macOS Users:**
                    1. Extract the downloaded ZIP file
                    2. Open Terminal in the extracted folder
                    3. Run: `chmod +x deploy.sh && ./deploy.sh`
                    
                    **Manual Docker Setup:**
                    ```bash
                    docker-compose build
                    docker-compose up -d
                    ```
                    
                    **Access Your API:**
                    - API Base: http://localhost:8000
                    - Interactive Docs: http://localhost:8000/docs
                    - Health Check: http://localhost:8000/health
                    """)
                    
                else:
                    st.error(f"❌ Export failed: {result['error']}")
                    
                    if 'Docker' in result['error']:
                        st.markdown("""
                        #### 🐳 Docker Installation Required
                        
                        To use the deployment package, you need Docker installed:
                        
                        **Install Docker Desktop:**
                        - Windows/macOS: https://www.docker.com/products/docker-desktop
                        - Linux: https://docs.docker.com/engine/install/
                        
                        **After installation:**
                        1. Start Docker Desktop
                        2. Try the export again
                        """)
                
            except Exception as e:
                st.error(f"❌ Export failed: {str(e)}")
                # Show the logs for debugging
                if hasattr(st.session_state.trainer, 'get_training_logs'):
                    logs = st.session_state.trainer.get_training_logs()
                    if logs:
                        with st.expander("🔍 Error Details"):
                            for log in logs[-10:]:  # Show last 10 log entries
                                if isinstance(log, dict):
                                    st.text(f"[{log.get('timestamp', 'N/A')}] {log.get('level', 'INFO')}: {log.get('message', str(log))}")
                                else:
                                    st.text(str(log))

def create_model_export_package(model_name, trainer, data, include_dataset, include_inference, include_requirements, include_readme, include_examples, include_metadata):
    """Create a comprehensive model export package"""
    
    with tempfile.TemporaryDirectory() as temp_dir:
        package_name = f"{model_name.replace(' ', '_').lower()}_by_jalendar_reddy"
        package_dir = os.path.join(temp_dir, package_name)
        os.makedirs(package_dir, exist_ok=True)
        
        # Save the model
        model = trainer.trained_models[model_name]
        model_path = os.path.join(package_dir, f"{package_name}_model.joblib")
        
        import joblib
        joblib.dump(model, model_path)
        
        # Model metadata
        if include_metadata:
            metadata = {
                'model_name': model_name,
                'problem_type': trainer.problem_type,
                'feature_columns': trainer.feature_columns,
                'target_column': trainer.target_column,
                'training_date': datetime.now().isoformat(),
                'developer': 'JALENDAR REDDY',
                'metrics': trainer.results[model_name] if model_name in trainer.results else {}
            }
            
            import json
            with open(os.path.join(package_dir, 'metadata.json'), 'w') as f:
                json.dump(metadata, f, indent=2)
        
        # Include dataset
        if include_dataset and data is not None:
            data.to_csv(os.path.join(package_dir, 'training_data.csv'), index=False)
        
        # Inference script
        if include_inference:
            inference_script = f'''import joblib
import pandas as pd
import json
import numpy as np

def load_model():
    """Load the trained model and metadata"""
    model = joblib.load('{package_name}_model.joblib')
    
    with open('metadata.json', 'r') as f:
        metadata = json.load(f)
    
    return model, metadata

def predict(input_data):
    """Make prediction with the loaded model"""
    model, metadata = load_model()
    
    # Prepare input data
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    else:
        input_df = pd.DataFrame(input_data)
    
    # Ensure columns are in correct order
    feature_columns = metadata['feature_columns']
    input_df = input_df[feature_columns]
    
    # Make prediction
    prediction = model.predict(input_df)
    
    return prediction[0] if len(prediction) == 1 else prediction.tolist()

def predict_proba(input_data):
    """Get prediction probabilities (for classification models)"""
    model, metadata = load_model()
    
    if metadata['problem_type'] != 'classification':
        raise ValueError("Probability prediction only available for classification models")
    
    if not hasattr(model, 'predict_proba'):
        raise ValueError("Model does not support probability prediction")
    
    # Prepare input data
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    else:
        input_df = pd.DataFrame(input_data)
    
    # Ensure columns are in correct order
    feature_columns = metadata['feature_columns']
    input_df = input_df[feature_columns]
    
    # Get probabilities
    probabilities = model.predict_proba(input_df)
    
    return probabilities[0] if len(probabilities) == 1 else probabilities.tolist()

if __name__ == "__main__":
    # Example usage
    model, metadata = load_model()
    
    print(f"Model: {{metadata['model_name']}}")
    print(f"Problem Type: {{metadata['problem_type']}}")
    print(f"Features: {{metadata['feature_columns']}}")
    print(f"Developer: {{metadata['developer']}}")
    
    # Interactive prediction
    print("\\nEnter feature values for prediction:")
    input_data = {{}}
    
    for feature in metadata['feature_columns']:
        value = input(f"{{feature}}: ")
        try:
            input_data[feature] = float(value)
        except ValueError:
            input_data[feature] = value
    
    result = predict(input_data)
    print(f"\\nPrediction: {{result}}")
    
    # Try probability prediction for classification
    if metadata['problem_type'] == 'classification':
        try:
            proba = predict_proba(input_data)
            print(f"Prediction Probabilities: {{proba}}")
        except:
            print("Probability prediction not available for this model")
'''
            
            with open(os.path.join(package_dir, 'inference.py'), 'w') as f:
                f.write(inference_script)
        
        # Requirements
        if include_requirements:
            requirements = '''pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
joblib>=1.0.0
'''
            with open(os.path.join(package_dir, 'requirements.txt'), 'w') as f:
                f.write(requirements)
        
        # README
        if include_readme:
            readme = f'''# {model_name} Model Package

## Developed by JALENDAR REDDY

This package contains a trained machine learning model and utilities for making predictions.

## Model Information

- **Model Type**: {model_name}
- **Problem Type**: {trainer.problem_type.title()}
- **Features**: {', '.join(trainer.feature_columns)}
- **Target**: {trainer.target_column}
- **Export Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Performance Metrics

'''
            
            if model_name in trainer.results:
                metrics = trainer.results[model_name]
                for metric, value in metrics.items():
                    if isinstance(value, (int, float)):
                        readme += f"- **{metric.replace('_', ' ').title()}**: {value:.4f}\n"
            
            readme += '''
## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Python Script
```python
from inference import predict

# Make prediction
result = predict({
'''
            
            # Add example features
            for i, feature in enumerate(trainer.feature_columns[:3]):  # Show first 3 features
                readme += f"    '{feature}': 1.0"
                if i < len(trainer.feature_columns[:3]) - 1:
                    readme += ","
                readme += "\n"
            
            readme += '''})
print(f"Prediction: {result}")
```

### Command Line
```bash
python inference.py
```

## Files Included

- `{}_model.joblib`: Trained model
- `metadata.json`: Model metadata
- `inference.py`: Prediction script
- `requirements.txt`: Dependencies
- `README.md`: This documentation
'''.format(package_name)
            
            if include_dataset:
                readme += "- `training_data.csv`: Training dataset\n"
            
            readme += '''
## Support

For questions or issues, contact: JALENDAR REDDY

© 2025 JALENDAR REDDY - All Rights Reserved
'''
            
            with open(os.path.join(package_dir, 'README.md'), 'w') as f:
                f.write(readme)
        
        # Examples
        if include_examples:
            examples = f'''# Usage Examples for {model_name}

## Example 1: Single Prediction
```python
from inference import predict

# Example input
sample_input = {{
'''
            
            # Add sample values for features
            for feature in trainer.feature_columns:
                examples += f"    '{feature}': 1.0,\n"
            
            examples += '''
}

result = predict(sample_input)
print(f"Prediction: {result}")
```

## Example 2: Batch Prediction
```python
from inference import predict
import pandas as pd

# Multiple predictions
batch_data = [
'''
            
            for i in range(2):
                examples += "    {\n"
                for feature in trainer.feature_columns:
                    examples += f"        '{feature}': {i + 1}.0,\n"
                examples += "    },\n"
            
            examples += ''']

for i, data in enumerate(batch_data):
    result = predict(data)
    print(f"Sample {i+1} prediction: {result}")
```
'''
            
            if trainer.problem_type == 'classification':
                examples += '''
## Example 3: Probability Prediction (Classification Only)
```python
from inference import predict_proba

sample_input = {
'''
                for feature in trainer.feature_columns:
                    examples += f"    '{feature}': 1.0,\n"
                
                examples += '''}

probabilities = predict_proba(sample_input)
print(f"Class Probabilities: {probabilities}")
```
'''
            
            with open(os.path.join(package_dir, 'examples.py'), 'w') as f:
                f.write(examples)
        
        # Create ZIP
        zip_filename = f'{package_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.zip'
        zip_path = os.path.join(temp_dir, zip_filename)
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(package_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, temp_dir)
                    zipf.write(file_path, arcname)
        
        # Read ZIP data
        with open(zip_path, 'rb') as f:
            zip_data = f.read()
        
        return zip_data, zip_filename

if __name__ == "__main__":
    main()

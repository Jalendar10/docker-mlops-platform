# 🚀 MLOps Platform with Automated Deployment

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-green.svg)](https://docker.com)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange.svg)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Production-red.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-purple.svg)](https://streamlit.io)

A comprehensive MLOps platform that automates the entire machine learning pipeline from data ingestion to production deployment with one-click model export functionality.

**Developed by JALENDAR REDDY** 🔥

## 🎯 Key Features

### 🤖 **Intelligent ML Pipeline**
- **Automatic Data Type Recognition** - Smart preprocessing that detects numeric, categorical, and mixed data types
- **Multi-Algorithm Training** - Trains 7+ ML algorithms simultaneously and selects the best performer
- **Advanced Preprocessing** - Handles missing values, encoding, scaling, and feature engineering automatically

### 📦 **One-Click Model Deployment**
- **Complete Deployment Packages** - Generates production-ready Docker containers with FastAPI services
- **Cross-Platform Support** - Includes Windows (.bat) and Unix/macOS (.sh) deployment scripts
- **Zero Configuration** - Export any trained model as a complete production package

### 🔧 **Production-Ready Architecture**
- **Containerized Platform** - Docker-based with Streamlit frontend and MLflow backend
- **Experiment Tracking** - Full MLflow integration with model versioning and metrics
- **Health Monitoring** - Built-in health checks and comprehensive logging

## 🚀 Quick Start

### Option 1: Docker (Recommended)
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/docker_mlops.git
cd docker_mlops

# Start the platform
docker-compose up -d

# Access the applications
# Streamlit UI: http://localhost:8501
# MLflow UI: http://localhost:5001
```

### Option 2: Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run streamlit_app.py

# Or run individual components
python ml_trainer.py
```

## � Usage Workflow

### 1. **Data Upload & Training**
- Upload CSV files through the Streamlit interface
- Automatic data type detection and preprocessing
- Train multiple ML algorithms simultaneously
- View real-time training progress and metrics

### 2. **Model Export & Deployment**
- Select your best-performing model
- Click "Export Deployment Package"
- Get a complete ZIP file with:
  - FastAPI prediction service
  - Docker configuration files
  - Deployment scripts for all platforms
  - Complete documentation

### 3. **Production Deployment**
```bash
# Extract the deployment package
unzip model_deployment_package.zip
cd model_deployment/

# Deploy (choose your platform)
./deploy.sh      # Unix/macOS
deploy.bat       # Windows
```

## 🏗️ Architecture

```
📦 MLOps Platform
├── 🎨 Frontend (Streamlit)
│   ├── Data upload & visualization
│   ├── Model training interface
│   └── Export & deployment tools
├── 🧠 ML Engine (ml_trainer.py)
│   ├── Automatic preprocessing
│   ├── Multi-algorithm training
│   └── Model export functionality
├── 📊 Tracking (MLflow)
│   ├── Experiment logging
│   ├── Model versioning
│   └── Metrics visualization
└── 🚀 Deployment (Docker + FastAPI)
    ├── Containerized services
    ├── Production APIs
    └── Health monitoring
```

## 📊 Supported Algorithms

- **Logistic Regression** - Fast and interpretable
- **Random Forest** - Robust ensemble method
- **Gradient Boosting** - High-performance gradient boosting
- **Support Vector Machine** - Powerful for complex patterns
- **Naive Bayes** - Efficient probabilistic classifier
- **K-Neighbors** - Instance-based learning
- **Decision Tree** - Interpretable tree-based model
## 🔧 Tech Stack

- **Backend**: Python 3.11+, FastAPI, MLflow, Scikit-learn
- **Frontend**: Streamlit with modern UI components
- **Deployment**: Docker, Docker Compose
- **ML Pipeline**: Automated preprocessing, feature engineering, model selection
- **DevOps**: Cross-platform deployment automation, health checks

## 📁 Project Structure

```
docker_mlops/
├── ml_trainer.py           # Core ML training engine
├── streamlit_app.py        # Streamlit web interface
├── docker-compose.yml      # Docker services configuration
├── Dockerfile             # Container definition
├── requirements.txt       # Python dependencies
├── demo_export.py         # Export functionality demo
├── health_check.py        # Health monitoring
├── start_services.sh      # Service startup script
├── deploy.sh              # Unix deployment script
├── setup.bat              # Windows setup script
└── templates/             # HTML templates
    ├── index.html
    └── login.html
```

## 🎯 Demo Results

Successfully tested on multiple datasets with:
- **100% Accuracy** on Iris classification
- **Automated Export** generates 9+ deployment files
- **Cross-Platform** deployment verified on Windows, macOS, and Linux
- **Production Ready** with full logging and error handling

## 🔗 API Endpoints

Once deployed, your model exposes these endpoints:

```
POST /predict          # Make predictions
GET /health            # Health check
GET /model/info        # Model metadata
GET /docs              # Interactive API documentation
```

## 🛠️ Development

### Running Tests
```bash
python demo_export.py   # Test export functionality
python health_check.py  # Test health endpoints
```

### Contributing
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Connect

**Developed by JALENDAR REDDY**

- LinkedIn: [Your LinkedIn Profile]
- GitHub: [Your GitHub Profile]
- Email: [Your Email]

---

⭐ **Star this repository if it helped you build better ML pipelines!**

## � Recent Updates

- ✅ Fixed JSON serialization for pandas/numpy data types
- ✅ Enhanced Docker container health checks
- ✅ Improved cross-platform deployment scripts
- ✅ Added comprehensive logging and error handling
- ✅ Streamlined one-click export functionality

---

*Ready to revolutionize your ML deployment workflow? Get started now!* 🚀

#### Prerequisites
- Docker Desktop or Docker Engine
- Docker Compose (optional, for easier management)

#### Quick Start with Docker
```bash
# Clone or download the project
git clone <repository-url>
cd docker_mlops

# Build and run with Docker Compose
docker-compose up --build

# Or build and run manually
docker build -t ml-trainer .
docker run -p 5000:5000 -p 5001:5001 -p 8501:8501 ml-trainer
```

#### Quick Start with Podman
```bash
# Build with Podman
podman build -t ml-trainer .

# Run with Podman
podman run -p 5000:5000 -p 5001:5001 -p 8501:8501 ml-trainer

# Or use podman-compose
podman-compose up --build
```

### Option 2: Local Installation

#### Prerequisites
- Python 3.9 or higher
- pip package manager

#### Setup
```bash
# Clone or download the project
cd docker_mlops

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Generate sample datasets (optional)
python generate_sample_data.py

# Start MLflow UI (in separate terminal)
mlflow ui --port 5001

# Start Streamlit (in separate terminal)
streamlit run streamlit_app.py --server.port 8501

# Run Flask application
python app.py
```

## 🎯 **Access the Platform**

### **Application URLs**
After starting the platform, access these URLs:

- **🌐 Flask Web App**: http://localhost:5000 (Traditional Interface)
- **⚡ Streamlit App**: http://localhost:8501 (Modern Interactive UI)  
- **📊 MLflow UI**: http://localhost:5001 (Experiment Tracking)

### **Login Credentials**
- **Username**: `user`
- **Password**: `password`

### **Platform Selection Guide**
- **Flask App**: Best for traditional web users, stable interface
- **Streamlit App**: Best for data scientists, interactive features
- **MLflow UI**: Best for experiment tracking and model comparison

---

**All platforms developed by JALENDAR REDDY** 🚀

### 2. Load Your Data

#### Option A: Upload CSV File
1. Click "Choose File" and select your CSV file
2. Click "Upload File"
3. Review the data preview

#### Option B: Use Sample Dataset
1. Select a sample dataset from the dropdown:
   - **Diabetes Dataset**: Medical dataset for diabetes progression prediction
   - **Regression Sample**: Synthetic dataset for testing
2. Click "Load Sample Data"

#### Custom Sample Datasets
Generate additional sample datasets:
```bash
python generate_sample_data.py
```
This creates:
- `house_prices.csv`: Real estate price prediction
- `sales_prediction.csv`: Business sales forecasting
- `student_performance.csv`: Academic performance prediction
- `energy_consumption.csv`: Building energy usage prediction

### 3. Select Features and Target
1. **Features**: Check the boxes for columns you want to use as input features
2. **Target**: Select the column you want to predict from the dropdown
3. Click "Train Models"

### 4. Review Model Performance
- View the performance table showing R², RMSE, and MAE for each model
- The best model (highest R²) is highlighted in green
- Check the performance visualization charts

### 5. Make Predictions
1. Select a model (or use the best model automatically)
2. Enter values for each feature
3. Click "Predict" to get the predicted value

### 6. Export Your Model
1. Select which model to export (or use the best model)
2. Click "Create Export Package"
3. Download the ZIP file containing:
   - Trained model file (`.joblib`)
   - Model metadata and configuration
   - Training dataset
   - Inference script (`inference.py`)
   - Requirements file
   - Detailed README

## 📦 Model Export Package

When you export a model, you get a complete package that can be shared and deployed independently:

### Package Contents
```
ml_model_export/
├── model.joblib              # Trained model
├── metadata.json             # Model configuration
├── dataset.csv               # Training data
├── inference.py              # Prediction script
├── requirements.txt          # Dependencies
└── README.md                 # Usage instructions
```

### Using Exported Models

#### Interactive Mode
```bash
cd ml_model_export
pip install -r requirements.txt
python inference.py
```

#### Command Line Mode
```bash
python inference.py '{"feature1": 1.5, "feature2": 2.3, "feature3": 0.8}'
```

#### In Python Code
```python
from inference import predict

# Make prediction
result = predict({"feature1": 1.5, "feature2": 2.3, "feature3": 0.8})
print(f"Prediction: {result}")
```

## 🏗 Project Structure

```
docker_mlops/
├── app.py                    # Flask web application
├── ml_trainer.py             # ML training logic
├── requirements.txt          # Python dependencies
├── Dockerfile               # Docker configuration
├── docker-compose.yml       # Docker Compose setup
├── generate_sample_data.py   # Sample data generator
├── templates/
│   └── index.html           # Web interface
├── uploads/                 # Uploaded files
├── models/                  # Saved models
├── static/                  # Static files and exports
└── sample_data/             # Generated sample datasets
```

## 🔧 Configuration

### Environment Variables
- `FLASK_ENV`: Set to `production` for deployment
- `FLASK_APP`: Application entry point (default: `app.py`)

### Docker Configuration
- **Port**: 5000 (configurable in docker-compose.yml)
- **Volumes**: Mounted for persistent storage of uploads, models, and exports
- **Workers**: 4 Gunicorn workers for production

### File Limits
- Maximum upload size: 16MB
- Supported formats: CSV files only

## 🚨 Troubleshooting

### Common Issues

#### Port Already in Use
```bash
# Check what's using port 5000
lsof -i :5000

# Use a different port
docker run -p 8080:5000 ml-trainer
```

#### Memory Issues with Large Datasets
- Reduce dataset size or increase Docker memory limits
- Use sampling for very large datasets (>100k rows)

#### Model Training Fails
- Ensure target column is numeric
- Check for missing values in the dataset
- Verify feature columns contain numeric data

#### Docker Build Issues
```bash
# Clean Docker cache
docker system prune -a

# Rebuild without cache
docker build --no-cache -t ml-trainer .
```

### Getting Help
- Check the browser console for JavaScript errors
- Review Docker/application logs:
```bash
docker logs <container-name>
```

## 🔄 Development

### Adding New Models
1. Edit `ml_trainer.py`
2. Add new model to the `self.models` dictionary in `MLModelTrainer.__init__()`
3. Ensure the model follows scikit-learn interface (`fit()`, `predict()`)

### Adding New Metrics
1. Import metric from sklearn.metrics
2. Add calculation in `train_all_models()` method
3. Update results storage and web interface

### Customizing UI
- Edit `templates/index.html` for layout changes
- Modify CSS styles in the `<style>` section
- Add new JavaScript functions for additional features

## 📈 Performance Tips

### For Large Datasets
- Use sampling for datasets >50k rows
- Consider feature selection/dimensionality reduction
- Increase Docker memory allocation

### For Better Model Performance
- Normalize/scale features when appropriate
- Handle missing values before training
- Use cross-validation for model evaluation
- Try hyperparameter tuning

## 🛡 Security Considerations

### Production Deployment
- Change the default Flask secret key
- Implement file upload validation
- Add authentication/authorization
- Use HTTPS in production
- Limit file upload sizes
- Validate input data types

### Example Production Settings
```python
# In app.py
app.secret_key = os.environ.get('SECRET_KEY', 'your-secure-secret-key')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB limit
```

## 📜 License

This project is provided as-is for educational and development purposes. Please ensure you have the rights to use any datasets you upload.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📧 Support

For issues and questions:
1. Check the troubleshooting section
2. Review application logs
3. Check Docker container status
4. Verify all dependencies are installed

---

**Happy Machine Learning!** 🚀🤖

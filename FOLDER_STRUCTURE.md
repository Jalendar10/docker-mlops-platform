# 📁 MLOps Platform - Folder Structure

This document describes the organized folder structure of the MLOps platform.

## 🏗️ Project Structure

```
docker_mlops/
├── 📁 src/                          # Source code directory
│   ├── __init__.py
│   ├── config.py                    # Configuration settings
│   ├── 📁 api/                      # FastAPI applications
│   │   ├── __init__.py
│   │   ├── app.py                   # Main FastAPI application
│   │   └── health_check.py          # Health check endpoints
│   ├── 📁 ml/                       # Machine Learning modules
│   │   ├── __init__.py
│   │   └── ml_trainer.py            # ML model training
│   └── 📁 web/                      # Web interfaces
│       ├── __init__.py
│       ├── streamlit_app.py         # Main Streamlit app
│       ├── streamlit_app_new.py     # Updated Streamlit app
│       ├── streamlit_app_old.py     # Legacy Streamlit app
│       ├── 📁 templates/            # HTML templates
│       │   ├── index.html
│       │   └── login.html
│       └── 📁 static/               # Static assets
│           └── 📁 plots/
├── 📁 tests/                        # Test files
│   ├── __init__.py
│   ├── test_enhanced_trainer.py     # ML trainer tests
│   └── test_export.py               # Export functionality tests
├── 📁 scripts/                      # Utility scripts
│   ├── demo.py                      # Demo script
│   ├── demo_export.py               # Export demo
│   ├── generate_sample_data.py      # Sample data generator
│   ├── setup.sh                     # Unix setup script
│   ├── setup.bat                    # Windows setup script
│   ├── start_services.sh            # Service startup script
│   └── deploy.sh                    # Deployment script
├── 📁 docker/                       # Docker configuration
│   ├── Dockerfile                   # Docker image definition
│   └── docker-compose.yml           # Multi-container setup
├── 📁 docs/                         # Documentation
│   ├── README.md                    # Main documentation
│   ├── DOCKER_README.md             # Docker setup guide
│   ├── ENHANCED_ML_TRAINER_README.md # ML trainer documentation
│   ├── QUICKSTART.md                # Quick start guide
│   ├── PROJECT_SUMMARY.md           # Project overview
│   ├── IMPLEMENTATION_COMPLETE.md   # Implementation status
│   ├── LINKEDIN_POST.md             # LinkedIn showcase
│   └── GITHUB_PUSH_INSTRUCTIONS.md  # GitHub setup guide
├── 📁 data/                         # Data directory (empty)
├── 📁 deployment/                   # Deployment packages
│   ├── test_export_demo/            # Export demo package
│   └── logistic_regression_deployment_package.zip
├── 📁 models/                       # Trained models storage
├── 📁 mlruns/                       # MLflow tracking data
├── 📁 logs/                         # Application logs
├── 📁 uploads/                      # File uploads
├── 📁 __pycache__/                  # Python cache
├── 📁 .git/                         # Git repository
├── 📁 .streamlit/                   # Streamlit configuration
├── .gitignore                       # Git ignore rules
├── .dockerignore                    # Docker ignore rules
├── .env.template                    # Environment template
├── requirements.txt                 # Python dependencies
└── mlflow.db                        # MLflow database
```

## 📋 Folder Descriptions

### 🔧 `src/` - Source Code
- **`api/`**: FastAPI applications and API endpoints
- **`ml/`**: Machine learning models, training, and algorithms
- **`web/`**: Streamlit applications and web interfaces
- **`config.py`**: Central configuration management

### 🧪 `tests/` - Testing
- Unit tests for ML components
- Integration tests for API endpoints
- Test data and fixtures

### 🚀 `scripts/` - Automation
- Setup and installation scripts
- Demo and example scripts
- Deployment automation
- Data generation utilities

### 🐳 `docker/` - Containerization
- Docker image definitions
- Multi-container orchestration
- Container configuration

### 📚 `docs/` - Documentation
- Project documentation
- Setup guides
- API documentation
- Usage examples

### 📊 `data/` - Data Storage
- Training datasets
- Sample data
- Data preprocessing outputs

### 🚀 `deployment/` - Deployment Packages
- Exported model packages
- Deployment configurations
- Production-ready artifacts

### 💾 `models/` - Model Storage
- Trained model artifacts
- Model versioning
- Model metadata

## 🎯 Benefits of This Structure

1. **🔍 Clear Separation**: Each component has its dedicated space
2. **📦 Modular Design**: Easy to import and reuse components
3. **🧪 Testable**: Dedicated testing structure
4. **📚 Well Documented**: Comprehensive documentation
5. **🚀 Production Ready**: Organized for deployment
6. **🔧 Developer Friendly**: Easy navigation and maintenance

## 🛠️ Usage

After reorganization, update import statements:

```python
# Before
from ml_trainer import MLTrainer

# After
from src.ml.ml_trainer import MLTrainer
```

```python
# Before
from config import DATABASE_URL

# After
from src.config import DATABASE_URL
```

---

**✨ Organized by JALENDAR REDDY for Professional MLOps Development** 🚀

# 🚀 MLOps Platform - Automated Model Deployment

> **Complete MLOps Platform with One-Click Model Deployment**  
> *Developed by **JALENDAR REDDY*** 🔥

[![GitHub stars](https://img.shields.io/github/stars/YOUR_USERNAME/mlops-platform-automated-deployment?style=social)](#)
[![GitHub forks](https://img.shields.io/github/forks/YOUR_USERNAME/mlops-platform-automated-deployment?style=social)](#)
[![GitHub issues](https://img.shields.io/github/issues/YOUR_USERNAME/mlops-platform-automated-deployment)](#)

## 🎯 Project Overview

A comprehensive MLOps platform that automates the entire machine learning lifecycle from model training to production deployment. Features one-click model export, Docker containerization, and multi-platform deployment support.

## 📁 Project Structure

```
📦 mlops-platform/
├── 📁 src/                    # Source code modules
│   ├── 🔌 api/                # FastAPI applications
│   ├── 🧠 ml/                 # Machine learning components
│   └── 🌐 web/                # Streamlit web interfaces
├── 🧪 tests/                  # Test suite
├── 🚀 scripts/                # Automation scripts
├── 🐳 docker/                 # Container configurations
├── 📚 docs/                   # Documentation
├── 📊 data/                   # Data storage
└── 🚀 deployment/             # Deployment packages
```

> 📖 **Detailed Structure**: See [`FOLDER_STRUCTURE.md`](FOLDER_STRUCTURE.md) for complete organization details.

## ⚡ Quick Start

### 🐳 Docker Deployment (Recommended)
```bash
# Clone and start
git clone <your-repo-url>
cd docker_mlops
chmod +x scripts/start_services.sh
./scripts/start_services.sh
```

### 🔧 Manual Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Start Streamlit app (recommended method)
./scripts/run_streamlit.sh        # Linux/macOS
scripts\run_streamlit.bat         # Windows

# Start FastAPI (in another terminal)
./scripts/run_fastapi.sh          # Linux/macOS  
scripts\run_fastapi.bat           # Windows
```

**Alternative manual method:**
```bash
# Set Python path and run from project root
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
streamlit run src/web/streamlit_app.py
uvicorn src.api.app:app --reload
```

## 🌟 Key Features

- ✅ **One-Click Model Export** - Export trained models with deployment configs
- ✅ **Docker Containerization** - Automated container creation
- ✅ **FastAPI Integration** - RESTful API endpoints
- ✅ **Streamlit Dashboard** - Interactive web interface
- ✅ **MLflow Tracking** - Experiment management
- ✅ **Cross-Platform** - Windows, macOS, Linux support
- ✅ **Production Ready** - Complete deployment pipeline

## 🚀 Access Points

| Service | URL | Description |
|---------|-----|-------------|
| **Streamlit Dashboard** | http://localhost:8501 | Main web interface |
| **FastAPI Docs** | http://localhost:8000/docs | API documentation |
| **MLflow UI** | http://localhost:5000 | Experiment tracking |
| **Health Check** | http://localhost:8000/health | Service status |

## 📖 Documentation

| Document | Description |
|----------|-------------|
| [`docs/README.md`](docs/README.md) | Complete project documentation |
| [`docs/QUICKSTART.md`](docs/QUICKSTART.md) | Quick setup guide |
| [`docs/DOCKER_README.md`](docs/DOCKER_README.md) | Docker deployment guide |
| [`FOLDER_STRUCTURE.md`](FOLDER_STRUCTURE.md) | Project organization |
| [`docs/GITHUB_PUSH_INSTRUCTIONS.md`](docs/GITHUB_PUSH_INSTRUCTIONS.md) | GitHub setup guide |

## 🛠️ Development

### Running Tests
```bash
python -m pytest tests/ -v
```

### Project Scripts
```bash
# Setup environment
./scripts/setup.sh  # Linux/macOS
./scripts/setup.bat # Windows

# Generate sample data
python scripts/generate_sample_data.py

# Run demos
python scripts/demo.py
python scripts/demo_export.py
```

## 🐳 Docker Commands

```bash
# Build and run with Docker Compose
cd docker/
docker-compose up --build

# Individual container
docker build -t mlops-platform .
docker run -p 8501:8501 -p 8000:8000 mlops-platform
```

## 🎯 Usage Examples

### Training a Model
```python
from src.ml.ml_trainer import MLTrainer
from src.config import MODEL_CONFIG

trainer = MLTrainer(config=MODEL_CONFIG)
model = trainer.train(data_path="data/training_data.csv")
```

### Making Predictions
```python
from src.api.app import predict
result = predict({"feature1": 1.0, "feature2": 2.0})
```

## 🔧 Configuration

Key configuration files:
- `src/config.py` - Main application settings
- `requirements.txt` - Python dependencies
- `docker/docker-compose.yml` - Container orchestration
- `.env.template` - Environment variables template

## 🏆 Project Highlights

- 🎯 **Production Ready**: Complete MLOps pipeline
- 🚀 **One-Click Deployment**: Automated export and containerization
- 📊 **Comprehensive Tracking**: MLflow integration
- 🌐 **Multi-Interface**: Web UI + REST API
- 🧪 **Well Tested**: Comprehensive test suite
- 📚 **Documented**: Complete documentation
- 🔄 **CI/CD Ready**: GitHub Actions compatible

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if needed
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**JALENDAR REDDY**
- 🔗 LinkedIn: [Connect with me](https://linkedin.com/in/your-profile)
- 🐙 GitHub: [Follow me](https://github.com/your-username)
- 📧 Email: your.email@example.com

---

⭐ **Star this repository if you find it useful!** ⭐

**🚀 Ready for production deployment and LinkedIn showcase!** 💼

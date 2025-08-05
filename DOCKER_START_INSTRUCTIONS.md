# 🚨 Docker Setup Instructions

## ⚠️ **Docker is not currently running!**

To run your MLOps platform with Docker, please follow these steps:

## 🔧 **Step 1: Start Docker Desktop**

### On macOS:
1. Open **Docker Desktop** application (if not installed, download from https://desktop.docker.com/mac/main/amd64/Docker.dmg)
2. Wait for Docker to fully start (Docker whale icon should be active in menu bar)
3. You should see "Docker Desktop is running" status

### On Windows:
1. Open **Docker Desktop** application
2. Wait for Docker to start completely
3. Docker icon should show as running

## 🚀 **Step 2: Run Your MLOps Platform**

Once Docker is running, execute one of these commands:

### **Option 1: Use the automated script** (Recommended)
```bash
./scripts/run_docker.sh
```

### **Option 2: Manual Docker commands**
```bash
cd docker/
docker-compose up --build
```

### **Option 3: Background mode**
```bash
cd docker/
docker-compose up -d --build
```

## 🎯 **What Docker Will Do:**

1. **Build the container** with all dependencies
2. **Start services**:
   - Streamlit Dashboard (port 8501)
   - FastAPI Server (port 8000) 
   - MLflow UI (port 5000)
3. **Mount volumes** for persistent data
4. **Configure networking** between services

## 🌐 **Access Your Platform:**

Once running, visit these URLs:

| Service | URL | Description |
|---------|-----|-------------|
| **Streamlit Dashboard** | http://localhost:8501 | Main ML interface |
| **FastAPI API** | http://localhost:8000 | REST API endpoints |
| **API Documentation** | http://localhost:8000/docs | Interactive API docs |
| **MLflow Tracking** | http://localhost:5000 | Experiment tracking |

## 🛑 **To Stop Docker:**
```bash
cd docker/
docker-compose down
```

## 📋 **Alternative: Run Without Docker**

If you prefer not to use Docker, you can run locally:
```bash
# Install packages in virtual environment
source .venv/bin/activate
pip install -r requirements.txt

# Start Streamlit
./scripts/run_streamlit.sh

# In another terminal, start FastAPI
./scripts/run_fastapi.sh
```

---

**🔥 Ready for Docker Deployment by JALENDAR REDDY** 🐳

**Next Step: Start Docker Desktop, then run `./scripts/run_docker.sh`** ✨

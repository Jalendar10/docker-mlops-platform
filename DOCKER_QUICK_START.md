# 🐳 Docker Deployment Guide - MLOps Platform

## 🚨 Docker Setup Required

To run your MLOps platform with Docker, you need to start Docker Desktop first.

## 📋 Prerequisites

1. **Docker Desktop**: Make sure Docker Desktop is installed and running
   - **macOS**: Download from [Docker Desktop for Mac](https://desktop.docker.com/mac/main/amd64/Docker.dmg)
   - **Windows**: Download from [Docker Desktop for Windows](https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe)
   - **Linux**: Follow [Docker installation guide](https://docs.docker.com/engine/install/)

## 🚀 Step-by-Step Docker Deployment

### 1. **Start Docker Desktop**
- Open Docker Desktop application
- Wait for it to fully start (Docker icon should be green)
- You should see "Docker Desktop is running" in the status

### 2. **Build and Run the Container**
```bash
# Navigate to docker directory
cd docker/

# Build and start the MLOps platform
docker-compose up --build
```

### 3. **Alternative: Build without cache**
```bash
# If you encounter issues, rebuild without cache
cd docker/
docker-compose down
docker-compose build --no-cache
docker-compose up
```

## 🎯 **Container Services**

Once running, your MLOps platform will be available at:

| Service | URL | Description |
|---------|-----|-------------|
| **Streamlit Dashboard** | http://localhost:8501 | Main ML interface |
| **FastAPI Server** | http://localhost:8000 | REST API endpoints |
| **API Documentation** | http://localhost:8000/docs | Interactive API docs |
| **MLflow UI** | http://localhost:5000 | Experiment tracking |

## 🔧 **Docker Commands Reference**

```bash
# Start containers
docker-compose up

# Start in background
docker-compose up -d

# Stop containers
docker-compose down

# View logs
docker-compose logs

# Rebuild containers
docker-compose build --no-cache

# Remove everything and start fresh
docker-compose down --volumes --remove-orphans
docker-compose up --build
```

## ⚡ **Quick Start (After Docker is Running)**

```bash
# From project root
cd docker/
docker-compose up --build
```

Then open your browser to:
- **Streamlit**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs

## 🐛 **Troubleshooting**

### Docker Not Running Error
```
Cannot connect to the Docker daemon at unix:///Users/jalendarreddy/.docker/run/docker.sock
```
**Solution**: Start Docker Desktop application

### Port Already in Use
```
Error: Port 8501 is already in use
```
**Solution**: 
```bash
# Stop existing processes
docker-compose down
# Or kill processes using the port
lsof -ti:8501 | xargs kill -9
```

### Build Issues
```bash
# Clean rebuild
docker system prune -a
docker-compose build --no-cache
```

## 🎯 **Container Features**

- ✅ **Isolated Environment**: All dependencies included
- ✅ **Multi-Service**: Streamlit + FastAPI + MLflow
- ✅ **Volume Mounting**: Persistent data storage
- ✅ **Health Checks**: Automatic service monitoring
- ✅ **Logging**: Centralized log management
- ✅ **Restart Policies**: Auto-restart on failure

## 🌟 **Production Deployment**

For production deployment:
```bash
# Start in detached mode
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f
```

---

**🔥 Ready for Containerized MLOps by JALENDAR REDDY** 🚀

**Next Step: Start Docker Desktop and run `cd docker && docker-compose up --build`** 🐳

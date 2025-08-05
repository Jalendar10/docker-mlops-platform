#!/bin/bash
# MLOps Platform - Docker Launcher
# Automatically starts Docker containers for the MLOps platform

echo "🐳 MLOps Platform - Docker Deployment"
echo "=====================================\n"

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running!"
    echo "🔧 Please start Docker Desktop and try again"
    echo ""
    echo "📋 Steps:"
    echo "1. Open Docker Desktop application"
    echo "2. Wait for Docker to start (green icon)"
    echo "3. Run this script again"
    exit 1
fi

echo "✅ Docker is running!"

# Navigate to docker directory
cd "$(dirname "$0")"/../docker

# Check if we're in the right directory
if [ ! -f "docker-compose.yml" ]; then
    echo "❌ docker-compose.yml not found!"
    echo "🔧 Please run this script from the project root"
    exit 1
fi

echo "📁 Building and starting MLOps platform containers..."
echo ""

# Stop any existing containers
echo "🛑 Stopping existing containers..."
docker-compose down

# Build and start containers
echo "🔨 Building Docker images..."
docker-compose build

echo "🚀 Starting MLOps platform..."
docker-compose up -d

# Wait a moment for services to start
echo "⏳ Waiting for services to start..."
sleep 10

# Check container status
echo "📊 Container Status:"
docker-compose ps

echo ""
echo "🎉 MLOps Platform is now running!"
echo ""
echo "🌐 Access your services:"
echo "  📊 Streamlit Dashboard: http://localhost:8501"
echo "  🔌 FastAPI Server:      http://localhost:8000"
echo "  📚 API Documentation:   http://localhost:8000/docs"
echo "  📈 MLflow UI:           http://localhost:5000"
echo ""
echo "🛑 To stop the platform: docker-compose down"
echo "📄 To view logs:         docker-compose logs -f"

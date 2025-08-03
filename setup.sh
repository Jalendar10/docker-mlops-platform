#!/bin/bash

echo "🚀 Setting up ML Model Trainer..."

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    echo "Visit: https://docs.docker.com/get-docker/"
    exit 1
fi

# Check if Docker Compose is available
if command -v docker-compose &> /dev/null; then
    COMPOSE_CMD="docker-compose"
elif docker compose version &> /dev/null; then
    COMPOSE_CMD="docker compose"
else
    echo "❌ Docker Compose is not available. Installing using Docker run instead."
    COMPOSE_CMD=""
fi

echo "✅ Docker is installed"

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p uploads models static/plots sample_data

# Generate sample data
if [ -f "generate_sample_data.py" ]; then
    echo "📊 Generating sample datasets..."
    if command -v python3 &> /dev/null; then
        python3 -c "
import sys
try:
    import pandas as pd
    import numpy as np
    print('✅ Python dependencies available for sample data generation')
    exec(open('generate_sample_data.py').read())
except ImportError as e:
    print('⚠️  Some Python packages missing for sample data generation')
    print('Sample data will be available after Docker build')
except Exception as e:
    print(f'⚠️  Could not generate sample data: {e}')
"
    else
        echo "⚠️  Python3 not found. Sample data will be generated in Docker."
    fi
fi

# Build and run the application
echo "🔨 Building Docker image..."
if [ -n "$COMPOSE_CMD" ]; then
    echo "Using Docker Compose..."
    $COMPOSE_CMD up --build -d
    
    if [ $? -eq 0 ]; then
        echo "✅ Application is running!"
        echo ""
        echo "🌐 Access URLs:"
        echo "   📊 Flask App (Login Required): http://localhost:5050"
        echo "   ⚡ Streamlit App (Login Required): http://localhost:8501"
        echo "   📈 MLflow UI: http://localhost:5051"
        echo ""
        echo "🔐 Login Credentials:"
        echo "   Username: user"
        echo "   Password: password"
        echo ""
        echo "👨‍💻 Developed by: JALENDAR REDDY"
        echo ""
        echo "📝 To view logs: $COMPOSE_CMD logs -f"
        echo "🛑 To stop: $COMPOSE_CMD down"
    else
        echo "❌ Failed to start with Docker Compose"
        exit 1
    fi
else
    echo "Using Docker run..."
    docker build -t ml-trainer .
    
    if [ $? -eq 0 ]; then
        echo "🏃 Starting container..."
            docker run -d -p 5050:5000 -p 5051:5001 -p 8501:8501 \
            -v "$(pwd)/uploads:/app/uploads" \
            -v "$(pwd)/models:/app/models" \
            -v "$(pwd)/static:/app/static" \
            --name ml-trainer-container \
            ml-trainer        if [ $? -eq 0 ]; then
            echo "✅ Application is running!"
            echo ""
            echo "🌐 Access URLs:"
            echo "   📊 Flask App (Login Required): http://localhost:5050"
            echo "   ⚡ Streamlit App (Login Required): http://localhost:8501"
            echo "   📈 MLflow UI: http://localhost:5051"
            echo ""
            echo "🔐 Login Credentials:"
            echo "   Username: user"
            echo "   Password: password"
            echo ""
            echo "👨‍💻 Developed by: JALENDAR REDDY"
            echo ""
            echo "📝 To view logs: docker logs -f ml-trainer-container"
            echo "🛑 To stop: docker stop ml-trainer-container"
            echo "🗑️  To remove: docker rm ml-trainer-container"
        else
            echo "❌ Failed to start container"
            exit 1
        fi
    else
        echo "❌ Failed to build Docker image"
        exit 1
    fi
fi

echo ""
echo "🎉 Setup complete!"
echo ""
echo "📚 Quick start guide:"
echo "1. Open one of these URLs in your browser:"
echo "   - Flask App: http://localhost:5050 (Traditional Web UI)"
echo "   - Streamlit App: http://localhost:8501 (Modern Interactive UI)"
echo "   - MLflow UI: http://localhost:5051 (Experiment Tracking)"
echo "2. Login with username: user, password: password"
echo "3. Upload a CSV file or select a sample dataset"
echo "4. Choose features and target column"
echo "5. Train models and compare performance"
echo "6. Make predictions and export your best model"
echo ""
echo "👨‍💻 Developed by: JALENDAR REDDY"
echo "📖 For detailed instructions, see README.md"

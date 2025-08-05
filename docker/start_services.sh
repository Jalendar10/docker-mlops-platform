#!/bin/bash
# MLOps Platform - Container Startup Script

echo "🚀 Starting MLOps Platform Services..."

# Start MLflow server in background
echo "📈 Starting MLflow server on port 5555..."
mlflow server \
    --backend-store-uri file:./mlruns \
    --default-artifact-root ./mlruns \
    --host 0.0.0.0 \
    --port 5555 \
    --serve-artifacts &

# Wait a moment for MLflow to start
sleep 5

# Start Streamlit app
echo "🎯 Starting Streamlit dashboard on port 8501..."
streamlit run src/web/streamlit_app.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true \
    --server.enableCORS=false

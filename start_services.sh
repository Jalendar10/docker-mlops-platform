#!/bin/bash

echo "🚀 Starting Advanced MLOps Platform"
echo "👨‍💻 Developed by JALENDAR REDDY"
echo "© 2025 JALENDAR REDDY - Advanced MLOps Solutions"
echo "=========================================="
echo ""

# Start MLflow UI in background
echo "📊 Starting MLflow UI..."
mlflow ui --host 0.0.0.0 --port 5001 --backend-store-uri file:./mlruns &
MLFLOW_PID=$!

# Wait a moment for MLflow to start
sleep 3

echo ""
echo "✅ MLflow started successfully!"
echo ""
echo "🌐 Access URLs:"
echo "   ⚡ Streamlit App: http://localhost:8501"
echo "   📈 MLflow UI: http://localhost:5001"
echo ""
echo "🔐 Login Credentials:"
echo "   Username: user"
echo "   Password: password"
echo ""
echo "👨‍💻 Platform developed by: JALENDAR REDDY"
echo "🚀 Advanced MLOps with Streamlit & MLflow"
echo ""

# Start Streamlit app (this will keep the container running)
echo "⚡ Starting Streamlit application..."
streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.enableCORS false --server.enableXsrfProtection false

#!/bin/bash
# MLOps Platform - FastAPI Launcher  
# Run this script from the project root to start FastAPI with correct Python path

echo "🚀 Starting MLOps Platform - FastAPI Server..."
echo "📁 Running from: $(pwd)"

# Check if we're in the project root
if [ ! -d "src" ]; then
    echo "❌ Error: Please run this script from the project root directory"
    echo "💡 Tip: cd to the directory containing 'src' folder and run ./scripts/run_fastapi.sh"
    exit 1
fi

# Check if virtual environment exists, if not create it
if [ ! -d ".venv" ]; then
    echo "🐍 Creating virtual environment..."
    python -m venv .venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source .venv/bin/activate

# Install requirements if needed
echo "📦 Ensuring all packages are installed..."
pip install -r requirements.txt > /dev/null 2>&1

# Add current directory to Python path and run FastAPI
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
echo "🐍 Python path set to: $PYTHONPATH"

echo "🌐 Starting FastAPI on http://localhost:8000"
echo "📚 API docs available at http://localhost:8000/docs"
echo "⏹️  Press Ctrl+C to stop"

uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

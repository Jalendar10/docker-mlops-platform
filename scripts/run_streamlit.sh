#!/bin/bash
# MLOps Platform - Streamlit Launcher
# Run this script from the project root to start Streamlit with correct Python path

echo "🚀 Starting MLOps Platform - Streamlit Dashboard..."
echo "📁 Running from: $(pwd)"

# Check if we're in the project root
if [ ! -d "src" ]; then
    echo "❌ Error: Please run this script from the project root directory"
    echo "💡 Tip: cd to the directory containing 'src' folder and run ./scripts/run_streamlit.sh"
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

# Add current directory to Python path and run Streamlit
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
echo "🐍 Python path set to: $PYTHONPATH"

echo "🌐 Starting Streamlit on http://localhost:8501"
echo "⏹️  Press Ctrl+C to stop"

streamlit run src/web/streamlit_app.py

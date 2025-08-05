@echo off
REM MLOps Platform - Streamlit Launcher for Windows
REM Run this script from the project root to start Streamlit with correct Python path

echo 🚀 Starting MLOps Platform - Streamlit Dashboard...
echo 📁 Running from: %CD%

REM Check if we're in the project root
if not exist "src" (
    echo ❌ Error: Please run this script from the project root directory
    echo 💡 Tip: cd to the directory containing 'src' folder and run scripts\run_streamlit.bat
    pause
    exit /b 1
)

REM Add current directory to Python path and run Streamlit
set PYTHONPATH=%PYTHONPATH%;%CD%
echo 🐍 Python path set to: %PYTHONPATH%

echo 🌐 Starting Streamlit on http://localhost:8501
echo ⏹️  Press Ctrl+C to stop

streamlit run src\web\streamlit_app.py
pause

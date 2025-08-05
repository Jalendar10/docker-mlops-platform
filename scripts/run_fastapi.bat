@echo off
REM MLOps Platform - FastAPI Launcher for Windows
REM Run this script from the project root to start FastAPI with correct Python path

echo 🚀 Starting MLOps Platform - FastAPI Server...
echo 📁 Running from: %CD%

REM Check if we're in the project root
if not exist "src" (
    echo ❌ Error: Please run this script from the project root directory
    echo 💡 Tip: cd to the directory containing 'src' folder and run scripts\run_fastapi.bat
    pause
    exit /b 1
)

REM Add current directory to Python path and run FastAPI
set PYTHONPATH=%PYTHONPATH%;%CD%
echo 🐍 Python path set to: %PYTHONPATH%

echo 🌐 Starting FastAPI on http://localhost:8000
echo 📚 API docs available at http://localhost:8000/docs
echo ⏹️  Press Ctrl+C to stop

uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
pause

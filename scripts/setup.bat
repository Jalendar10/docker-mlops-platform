@echo off
echo 🚀 Setting up ML Model Trainer...

REM Check if Docker is installed
docker --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Docker is not installed. Please install Docker first.
    echo Visit: https://docs.docker.com/get-docker/
    pause
    exit /b 1
)

echo ✅ Docker is installed

REM Create necessary directories
echo 📁 Creating directories...
if not exist "uploads" mkdir uploads
if not exist "models" mkdir models
if not exist "static" mkdir static
if not exist "static\plots" mkdir static\plots
if not exist "sample_data" mkdir sample_data

REM Check if Docker Compose is available
docker-compose --version >nul 2>&1
if %errorlevel% equ 0 (
    set COMPOSE_CMD=docker-compose
    goto :compose_available
)

docker compose version >nul 2>&1
if %errorlevel% equ 0 (
    set COMPOSE_CMD=docker compose
    goto :compose_available
)

set COMPOSE_CMD=
echo ⚠️  Docker Compose not available. Using Docker run instead.
goto :docker_run

:compose_available
echo 🔨 Building with Docker Compose...
%COMPOSE_CMD% up --build -d

if %errorlevel% equ 0 (
    echo ✅ Application is running!
    echo.
    echo 🌐 Access URLs:
    echo    📊 Flask App (Login Required): http://localhost:5050
    echo    ⚡ Streamlit App (Login Required): http://localhost:8501
    echo    📈 MLflow UI: http://localhost:5051
    echo.
    echo 🔐 Login Credentials:
    echo    Username: user
    echo    Password: password
    echo.
    echo 👨‍💻 Developed by: JALENDAR REDDY
    echo.
    echo 📝 To view logs: %COMPOSE_CMD% logs -f
    echo 🛑 To stop: %COMPOSE_CMD% down
    goto :success
) else (
    echo ❌ Failed to start with Docker Compose
    pause
    exit /b 1
)

:docker_run
echo 🔨 Building Docker image...
docker build -t ml-trainer .

if %errorlevel% equ 0 (
    echo 🏃 Starting container...
    docker run -d -p 5050:5000 -p 5051:5001 -p 8501:8501 ^
        -v "%cd%\uploads:/app/uploads" ^
        -v "%cd%\models:/app/models" ^
        -v "%cd%\static:/app/static" ^
        --name ml-trainer-container ^
        ml-trainer
    
    if %errorlevel% equ 0 (
        echo ✅ Application is running!
        echo.
        echo 🌐 Access URLs:
        echo    📊 Flask App (Login Required): http://localhost:5050
        echo    ⚡ Streamlit App (Login Required): http://localhost:8501
        echo    📈 MLflow UI: http://localhost:5051
        echo.
        echo 🔐 Login Credentials:
        echo    Username: user
        echo    Password: password
        echo.
        echo 👨‍💻 Developed by: JALENDAR REDDY
        echo.
        echo 📝 To view logs: docker logs -f ml-trainer-container
        echo 🛑 To stop: docker stop ml-trainer-container
        echo 🗑️  To remove: docker rm ml-trainer-container
        goto :success
    ) else (
        echo ❌ Failed to start container
        pause
        exit /b 1
    )
) else (
    echo ❌ Failed to build Docker image
    pause
    exit /b 1
)

:success
echo.
echo 🎉 Setup complete!
echo.
echo 📚 Quick start guide:
echo 1. Open one of these URLs in your browser:
echo    - Flask App: http://localhost:5050 (Traditional Web UI)
echo    - Streamlit App: http://localhost:8501 (Modern Interactive UI)
echo    - MLflow UI: http://localhost:5051 (Experiment Tracking)
echo 2. Login with username: user, password: password
echo 3. Upload a CSV file or select a sample dataset
echo 4. Choose features and target column
echo 5. Train models and compare performance
echo 6. Make predictions and export your best model
echo.
echo 👨‍💻 Developed by: JALENDAR REDDY
echo 📖 For detailed instructions, see README.md
pause
#!/bin/bash

echo "🚀 MLOps Platform Deployment Script"
echo "👨‍💻 Developed by JALENDAR REDDY"
echo "© 2025 JALENDAR REDDY - Advanced MLOps Solutions"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_header() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# Check if Docker is installed
print_header "Checking Docker installation..."
if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed. Please install Docker first."
    echo "Visit: https://docs.docker.com/get-docker/"
    exit 1
fi

if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
    print_error "Docker Compose is not installed. Please install Docker Compose first."
    echo "Visit: https://docs.docker.com/compose/install/"
    exit 1
fi

print_status "Docker and Docker Compose are installed ✅"

# Stop and remove existing containers
print_header "Cleaning up existing containers..."
docker-compose down 2>/dev/null || true
docker container stop mlops_platform_by_jalendar_reddy 2>/dev/null || true
docker container rm mlops_platform_by_jalendar_reddy 2>/dev/null || true

# Create necessary directories
print_header "Creating necessary directories..."
mkdir -p uploads models mlruns logs

# Set proper permissions
chmod 755 uploads models mlruns logs

print_status "Directories created successfully ✅"

# Build the Docker image
print_header "Building Docker image..."
echo "This may take a few minutes on first build..."
if docker-compose build; then
    print_status "Docker image built successfully ✅"
else
    print_error "Failed to build Docker image ❌"
    exit 1
fi

# Start the services
print_header "Starting MLOps platform..."
if docker-compose up -d; then
    print_status "Platform started successfully ✅"
else
    print_error "Failed to start platform ❌"
    exit 1
fi

# Wait for services to be ready
print_header "Waiting for services to be ready..."
echo "Checking Streamlit (may take 30-60 seconds)..."

# Wait for Streamlit to be ready (up to 2 minutes)
STREAMLIT_READY=false
for i in {1..24}; do
    if curl -s http://localhost:8501 >/dev/null 2>&1; then
        STREAMLIT_READY=true
        break
    fi
    echo -n "."
    sleep 5
done

echo ""

if [ "$STREAMLIT_READY" = true ]; then
    print_status "Streamlit is ready ✅"
else
    print_warning "Streamlit may still be starting up..."
fi

# Wait for MLflow to be ready
echo "Checking MLflow..."
MLFLOW_READY=false
for i in {1..12}; do
    if curl -s http://localhost:5001 >/dev/null 2>&1; then
        MLFLOW_READY=true
        break
    fi
    echo -n "."
    sleep 5
done

echo ""

if [ "$MLFLOW_READY" = true ]; then
    print_status "MLflow is ready ✅"
else
    print_warning "MLflow may still be starting up..."
fi

# Show deployment summary
echo ""
echo "=========================================="
echo -e "${GREEN}🎉 DEPLOYMENT COMPLETE! 🎉${NC}"
echo "=========================================="
echo ""
echo -e "${BLUE}📊 MLOps Platform Access URLs:${NC}"
echo "   🌐 Streamlit App: http://localhost:8501"
echo "   📈 MLflow UI: http://localhost:5001"
echo ""
echo -e "${BLUE}🔐 Login Credentials:${NC}"
echo "   Username: user"
echo "   Password: password"
echo ""
echo -e "${BLUE}📁 Data Persistence:${NC}"
echo "   📂 Models: ./models/"
echo "   📊 MLflow Runs: ./mlruns/"
echo "   📁 Uploads: ./uploads/"
echo ""
echo -e "${BLUE}🛠️ Management Commands:${NC}"
echo "   📋 View logs: docker-compose logs -f"
echo "   🔄 Restart: docker-compose restart"
echo "   ⏹️ Stop: docker-compose down"
echo "   🗑️ Clean up: docker-compose down -v --rmi all"
echo ""
echo -e "${BLUE}🏗️ Platform Features:${NC}"
echo "   ✅ 20+ scikit-learn datasets"
echo "   ✅ 15+ ML algorithms (regression & classification)"
echo "   ✅ Real-time training logs with unique ID tracking"
echo "   ✅ Interactive visualizations with Plotly"
echo "   ✅ MLflow experiment tracking"
echo "   ✅ Model export and deployment packages"
echo "   ✅ User authentication system"
echo ""
echo -e "${GREEN}👨‍💻 Developed by: JALENDAR REDDY${NC}"
echo -e "${GREEN}© 2025 JALENDAR REDDY - Advanced MLOps Solutions${NC}"
echo ""

# Open browser (optional)
read -p "🌐 Would you like to open the Streamlit app in your browser? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    if command -v open &> /dev/null; then
        # macOS
        open http://localhost:8501
    elif command -v xdg-open &> /dev/null; then
        # Linux
        xdg-open http://localhost:8501
    elif command -v start &> /dev/null; then
        # Windows (Git Bash/WSL)
        start http://localhost:8501
    else
        print_status "Please open http://localhost:8501 in your browser"
    fi
fi

echo ""
echo -e "${GREEN}🚀 Happy ML Training! 🚀${NC}"

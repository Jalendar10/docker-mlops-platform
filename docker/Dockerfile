FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create app user for security
RUN useradd --create-home --shell /bin/bash app

# Copy requirements first for better Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code with new structure
COPY src ./src
COPY scripts ./scripts
COPY .streamlit ./.streamlit
COPY docker/start_services.sh ./start_services.sh

# Create necessary directories and set permissions
RUN mkdir -p uploads models mlruns logs && \
    chmod +x ./start_services.sh && \
    chown -R app:app /app

# Switch to app user
USER app

# Expose ports for Streamlit and MLflow
EXPOSE 8501 5001 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Set environment variables
ENV PYTHONPATH=/app
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV MLFLOW_TRACKING_URI=file:./mlruns

# Start services
CMD ["./start_services.sh"]

FROM python:3.11-slim

# Application working directory
WORKDIR /app

# Environment configuration
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# TensorFlow resource configuration
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV TF_NUM_INTRAOP_THREADS=2
ENV TF_NUM_INTEROP_THREADS=2
ENV OMP_NUM_THREADS=2

# Default production data source
ENV MARKETPULSE_DATA_SOURCE=azure

# Install required system libraries
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

# Copy application source code
COPY src/ /app/src/

# Create application directories
RUN mkdir -p /app/data /app/artifacts

# Copy trained models and preprocessing artifacts
COPY artifacts/tuned_lstm_model.keras /app/artifacts/
COPY artifacts/xgboost_model.json /app/artifacts/
COPY artifacts/lstm_feature_scaler.joblib /app/artifacts/
COPY artifacts/lstm_target_scaler.joblib /app/artifacts/
COPY artifacts/lstm_metadata.json /app/artifacts/

# Expose FastAPI port
EXPOSE 8000

# Start MarketPulse API
CMD ["uvicorn", "marketpulse.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

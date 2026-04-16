FROM python:3.10-slim

WORKDIR /app

# Install system dependencies for build (e.g., C extensions for scikit-learn, network tools)
RUN apt-get update && apt-get install -y \
    build-essential \
    libpcap-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY src/ /app/src/
COPY main.py /app/

# Expose API port
EXPOSE 8000

# Start FastAPI serving
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]

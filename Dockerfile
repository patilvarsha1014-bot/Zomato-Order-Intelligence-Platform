# Use slim Python base image
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Copy requirements first for dependency-layer caching
COPY requirements.txt .

# Install CPU-only PyTorch and project dependencies
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Copy project code
COPY . .

# Expose API port
EXPOSE 8000

# Start FastAPI using Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
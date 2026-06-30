# InsuranceIQ — base image shared by the API and UI services.
# Skeleton: valid syntax; not yet optimized (multi-stage/caching come later).
FROM python:3.11-slim

# Keep Python lean and unbuffered for readable container logs.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install pinned dependencies first to leverage Docker layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source.
COPY . .

# Default command is overridden per-service in docker-compose.yml.
CMD ["python", "-m", "pipeline.ingest"]

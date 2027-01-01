# InsuranceIQ — one image for the API (which also serves the web UI) and the Streamlit tool.

# --- Web UI: static files, so Node is needed only while building ---
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# --- Runtime ---
FROM python:3.11-slim

# Keep Python lean and unbuffered for readable container logs.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install pinned dependencies first to leverage Docker layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source (.dockerignore keeps .env and data/ out of the image).
COPY . .
COPY --from=web /web/out web/out

# Hosting platforms announce the port to listen on in PORT.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

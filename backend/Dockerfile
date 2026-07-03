# ===== Stage 1: Build React frontend =====
FROM node:20-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ .
# Переопределяем outDir из vite.config.js — в Docker собираем в dist/
RUN npx vite build --outDir dist --emptyOutDir

# ===== Stage 2: Python backend =====
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Собранный фронтенд из Stage 1
COPY --from=frontend /frontend/dist ./app/static

COPY backend/app ./app

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --retries=3 --start-period=10s \
    CMD curl -fsS http://localhost:8080/health || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 8080 --log-level ${LOG_LEVEL:-info}"]

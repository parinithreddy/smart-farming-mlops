# 1) Build the dashboard
FROM node:22-slim AS website
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 2) Train and test. If a test or the model quality gate fails, no image is produced.
FROM python:3.11-slim AS models
WORKDIR /app
COPY backend/requirements.txt backend/
COPY ml/requirements.txt ml/
COPY requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY backend/ backend/
COPY ml/ ml/
COPY tests/ tests/
COPY pytest.ini ./
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT
RUN python ml/train.py && pytest -q

# 3) The image that runs: API, models and dashboard only
FROM python:3.11-slim
WORKDIR /app
COPY backend/requirements.txt backend/
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend/*.py backend/
COPY simulator/ simulator/
COPY --from=models /app/backend/models backend/models
COPY --from=website /app/frontend/dist frontend/dist
RUN useradd --create-home app && mkdir -p backend/data && chown app backend/data
USER app
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

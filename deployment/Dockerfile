# ── Multi-stage Dockerfile for ML Inference API ──────────────────────────

# ── Stage 1: builder ──────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into a virtual env to copy later
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --prefix=/install --no-cache-dir \
    numpy pandas scikit-learn xgboost lightgbm \
    fastapi uvicorn pydantic \
    pyyaml loguru joblib


# ── Stage 2: runtime ──────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Non-root user for security
RUN useradd -m -u 1001 mluser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY src/          src/
COPY deployment/   deployment/
COPY configs/      configs/

# Copy model artifacts (populated by CI/CD or mounted as volume)
# COPY artifacts/  artifacts/

# Permissions
RUN chown -R mluser:mluser /app
USER mluser

# Environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    WORKERS=1 \
    ENV=production \
    CONFIG_PATH=configs/pipeline_config.yaml \
    ARTIFACTS_DIR=artifacts

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "deployment.api.app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "info"]

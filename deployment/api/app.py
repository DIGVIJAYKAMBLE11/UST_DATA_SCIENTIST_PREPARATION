"""
ML Inference REST API
======================
FastAPI application that wraps the InferencePipeline and exposes
prediction endpoints suitable for production serving.

Endpoints
---------
GET  /health          — liveness / readiness probe
GET  /info            — model metadata
POST /predict         — single-observation prediction
POST /predict/batch   — batch prediction (up to 10 000 rows)

Start locally:
    uvicorn deployment.api.app:app --host 0.0.0.0 --port 8000 --reload

Docker:
    docker-compose -f deployment/docker-compose.yml up
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from deployment.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.pipeline.inference_pipeline import InferencePipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ─── Global inference pipeline instance ──────────────────────────────────────
_pipeline: InferencePipeline | None = None
_MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")
_ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
_CONFIG_PATH = os.getenv("CONFIG_PATH", "configs/pipeline_config.yaml")


# ─── Lifespan: load model at startup ─────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts on startup; release on shutdown."""
    global _pipeline
    logger.info("Loading inference pipeline …")
    try:
        _pipeline = InferencePipeline(
            config_path=_CONFIG_PATH,
            artifacts_dir=_ARTIFACTS_DIR,
        ).load()
        logger.info("Model ready.")
    except FileNotFoundError as exc:
        logger.warning(f"Model artifacts not found: {exc}. /predict will return 503.")
    yield
    logger.info("Shutting down.")
    _pipeline = None


# ─── App factory ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="ML Pipeline Inference API",
    description="Production REST API for the end-to-end ML pipeline",
    version=_MODEL_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─── Request timing middleware ────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ─── Helper ──────────────────────────────────────────────────────────────────
def _require_pipeline() -> InferencePipeline:
    if _pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run the training pipeline first.",
        )
    return _pipeline


# ─── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Liveness and readiness probe."""
    return HealthResponse(
        status="ok" if _pipeline is not None else "model_not_loaded",
        model_loaded=_pipeline is not None,
        model_version=_MODEL_VERSION,
    )


@app.get("/info", response_model=ModelInfoResponse, tags=["System"])
def model_info():
    """Return model metadata."""
    pipeline = _require_pipeline()
    return ModelInfoResponse(
        model_name=getattr(pipeline._model, "__class__", type).__name__
        if pipeline._model else "unknown",
        task="classification",
        features_expected=(
            pipeline._feature_selector.selected_features_
            if pipeline._feature_selector
            else []
        ),
        version=_MODEL_VERSION,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_single(request: PredictionRequest):
    """Predict class (and optionally probability) for one observation."""
    pipeline = _require_pipeline()
    try:
        result = pipeline.predict_single(request.features)
    except Exception as exc:
        logger.error(f"Prediction failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )

    prediction = result.pop("prediction")
    proba: dict[str, float] | None = None
    if any(k.startswith("proba_") for k in result):
        proba = {
            f"class_{k.split('_')[-1]}": float(v)
            for k, v in result.items()
            if k.startswith("proba_")
        }

    return PredictionResponse(
        prediction=prediction,
        probabilities=proba,
        model_version=_MODEL_VERSION,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(request: BatchPredictionRequest):
    """Predict classes for a batch of observations."""
    pipeline = _require_pipeline()
    try:
        df = pd.DataFrame(request.observations)
        result_df = pipeline.predict(df, return_proba=request.return_proba)
    except Exception as exc:
        logger.error(f"Batch prediction failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )

    predictions = result_df["prediction"].tolist()
    proba_cols = [c for c in result_df.columns if c.startswith("proba_")]
    probabilities = None
    if proba_cols:
        probabilities = [
            {
                f"class_{col.split('_')[-1]}": float(row[col])
                for col in proba_cols
            }
            for _, row in result_df.iterrows()
        ]

    return BatchPredictionResponse(
        predictions=predictions,
        probabilities=probabilities,
        n_observations=len(predictions),
        model_version=_MODEL_VERSION,
    )


# ─── Global exception handler ─────────────────────────────────────────────────
@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error. Check server logs."},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "deployment.api.app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=os.getenv("ENV", "production") == "development",
        workers=int(os.getenv("WORKERS", 1)),
    )

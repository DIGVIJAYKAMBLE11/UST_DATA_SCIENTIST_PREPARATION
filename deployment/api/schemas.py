"""
Pydantic request/response schemas for the ML inference API.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    """Single-observation prediction request."""
    features: dict[str, Any] = Field(
        ...,
        description="Feature name → value mapping for one observation.",
        example={"age": 35, "income": 75000, "credit_score": 720},
    )

    @field_validator("features")
    @classmethod
    def features_must_not_be_empty(cls, v: dict) -> dict:
        if not v:
            raise ValueError("features dict must not be empty")
        return v


class BatchPredictionRequest(BaseModel):
    """Batch prediction request (list of observations)."""
    observations: list[dict[str, Any]] = Field(
        ...,
        description="List of feature dicts (one per row).",
        min_length=1,
        max_length=10_000,
    )
    return_proba: bool = Field(
        default=False,
        description="If true, include class probability columns in response.",
    )


class PredictionResponse(BaseModel):
    """Single-observation prediction response."""
    prediction: int | float | str
    probabilities: dict[str, float] | None = None
    model_version: str = "v1.0.0"


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: list[int | float | str]
    probabilities: list[dict[str, float]] | None = None
    n_observations: int
    model_version: str = "v1.0.0"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    model_name: str
    task: str
    features_expected: list[str]
    version: str

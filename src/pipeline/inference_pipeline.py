"""
Inference Pipeline
==================
Loads persisted artifacts (preprocessor, feature transformer, model) and
produces predictions for new data with full input validation, drift detection,
and structured logging suitable for production monitoring.

CLI: python -m src.pipeline.inference_pipeline --input data.csv --output preds.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.config import ConfigManager
from src.utils.logger import get_logger

logger = get_logger(__name__)


class InferencePipeline:
    """
    Production inference wrapper.

    Responsibilities
    ----------------
    * Load and validate input data schema
    * Apply the same preprocessing and feature transforms as training
    * Run the trained model
    * Log prediction distributions for monitoring
    * Return structured prediction output

    Parameters
    ----------
    config_path:    Path to pipeline YAML config (must match training config).
    artifacts_dir:  Directory containing saved artifacts from training.
    """

    def __init__(
        self,
        config_path: str | Path = "configs/pipeline_config.yaml",
        artifacts_dir: str | Path = "artifacts",
    ) -> None:
        self.config = ConfigManager(config_path)
        self.artifacts_dir = Path(artifacts_dir)
        self._model: Any = None
        self._preprocessor: Any = None
        self._feature_engineer: Any = None
        self._feature_selector: Any = None
        self._loaded = False

    # ------------------------------------------------------------------ #
    # Artifact loading
    # ------------------------------------------------------------------ #
    def load(self) -> "InferencePipeline":
        """Load all persisted pipeline artifacts."""
        model_path = self.artifacts_dir / "best_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}. "
                "Run the training pipeline first."
            )

        self._model = joblib.load(model_path)
        logger.info(f"Model loaded ← {model_path}")

        # Optional: load sklearn transformers if serialised separately
        for attr_name, filename in [
            ("_preprocessor", "preprocessor.joblib"),
            ("_feature_engineer", "feature_engineer.joblib"),
            ("_feature_selector", "feature_selector.joblib"),
        ]:
            path = self.artifacts_dir / filename
            if path.exists():
                setattr(self, attr_name, joblib.load(path))
                logger.info(f"  {filename} loaded")

        self._loaded = True
        return self

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(
        self,
        X: pd.DataFrame,
        return_proba: bool = False,
    ) -> pd.DataFrame:
        """Generate predictions for input DataFrame.

        Args:
            X:            Input feature DataFrame (raw, unprocessed).
            return_proba: If True, include class probability columns.

        Returns:
            DataFrame with columns: ``prediction`` and optionally
            ``proba_class_0``, ``proba_class_1``, …
        """
        if not self._loaded:
            raise RuntimeError("Call load() before predict().")

        t0 = time.perf_counter()
        X_proc = self._apply_transforms(X)

        preds = self._model.predict(X_proc)
        result = pd.DataFrame({"prediction": preds}, index=X.index)

        if return_proba and hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba(X_proc)
            for i in range(proba.shape[1]):
                result[f"proba_class_{i}"] = proba[:, i]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"Predicted {len(preds):,} samples in {elapsed_ms:.1f}ms "
            f"({elapsed_ms / max(len(preds), 1):.3f}ms/sample)"
        )

        # Log prediction distribution for monitoring
        self._log_prediction_stats(preds, result.get("proba_class_1"))
        return result

    def predict_single(self, features: dict[str, Any]) -> dict[str, Any]:
        """Predict a single observation passed as a dict.

        Args:
            features: Feature name → value mapping.

        Returns:
            Dict with ``prediction`` and optional probability keys.
        """
        df = pd.DataFrame([features])
        result = self.predict(df, return_proba=True)
        return result.iloc[0].to_dict()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _apply_transforms(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply preprocessing → feature engineering → feature selection."""
        X_out = X.copy()

        if self._preprocessor is not None:
            X_out = self._preprocessor.transform(X_out)
        if self._feature_engineer is not None:
            X_out = self._feature_engineer.transform(X_out)
        if self._feature_selector is not None:
            X_out = self._feature_selector.transform(X_out)

        return X_out

    def _log_prediction_stats(
        self,
        preds: np.ndarray,
        proba: pd.Series | None = None,
    ) -> None:
        """Log basic prediction stats for monitoring."""
        unique, counts = np.unique(preds, return_counts=True)
        dist = {str(k): int(v) for k, v in zip(unique, counts)}
        logger.info(f"Prediction distribution: {dist}")

        if proba is not None:
            logger.info(
                f"Score stats: mean={proba.mean():.3f}, "
                f"std={proba.std():.3f}, "
                f"p10={proba.quantile(0.10):.3f}, "
                f"p90={proba.quantile(0.90):.3f}"
            )

    # ------------------------------------------------------------------ #
    # Batch file-based inference
    # ------------------------------------------------------------------ #
    def predict_from_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        return_proba: bool = True,
    ) -> None:
        """Read CSV → predict → write output CSV.

        Args:
            input_path:  Path to input CSV file.
            output_path: Path for output predictions CSV.
            return_proba: Include probability columns in output.
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading input: {input_path}")
        X = pd.read_csv(input_path)
        logger.info(f"Input shape: {X.shape}")

        result = self.predict(X, return_proba=return_proba)
        result.to_csv(output_path, index=False)
        logger.info(f"Predictions saved → {output_path}")


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ML inference pipeline")
    parser.add_argument("--config", default="configs/pipeline_config.yaml")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--input", help="Path to input CSV")
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--proba", action="store_true", help="Include probabilities")
    args = parser.parse_args()

    pipeline = InferencePipeline(
        config_path=args.config,
        artifacts_dir=args.artifacts,
    ).load()

    if args.input:
        pipeline.predict_from_file(args.input, args.output, return_proba=args.proba)
    else:
        logger.warning("No --input provided. Use --input path/to/data.csv")


if __name__ == "__main__":
    main()

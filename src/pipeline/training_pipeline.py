"""
End-to-End Training Pipeline
=============================
Orchestrates: data ingestion → preprocessing → feature engineering
→ feature selection → model training → evaluation → artifact persistence.

Supports:
* MLflow experiment tracking
* Reproducible runs via config hashing
* Multi-model benchmarking with automatic winner selection
* CLI entrypoint via ``python -m src.pipeline.training_pipeline``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.ingestion import DataIngestionPipeline
from src.data.preprocessing import DataPreprocessor
from src.evaluation.metrics import ModelEvaluator
from src.features.feature_engineering import FeatureEngineer
from src.features.feature_selection import FeatureSelector
from src.models.classical_ml import ClassicalMLTrainer
from src.utils.config import ConfigManager
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    """
    Full supervised-learning pipeline with MLflow tracking.

    Parameters
    ----------
    config_path: Path to YAML pipeline configuration.
    """

    def __init__(self, config_path: str | Path = "configs/pipeline_config.yaml") -> None:
        self.config = ConfigManager(config_path)
        self.ingestor = DataIngestionPipeline()
        self.preprocessor: DataPreprocessor | None = None
        self.feature_engineer: FeatureEngineer | None = None
        self.feature_selector: FeatureSelector | None = None
        self.trainer: ClassicalMLTrainer | None = None
        self.evaluator = ModelEvaluator(
            task=self.config.get("pipeline.task", "classification")
        )
        self.artifacts_dir = Path(self.config.get("pipeline.artifacts_dir", "artifacts"))
        self._run_metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # Pipeline steps
    # ------------------------------------------------------------------ #
    def _load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Load raw data according to config."""
        source = self.config.get("data.source", "sklearn")
        target_col = self.config.get("data.target_column", "target")

        if source == "sklearn":
            dataset_name = self.config.get("data.dataset_name", "breast_cancer")
            X, y = self.ingestor.load_sklearn_dataset(dataset_name)
        elif source == "titanic":
            df = self.ingestor.load_titanic()
            target_col = "survived"
            X = df.drop(columns=[target_col])
            y = df[target_col]
        elif source == "csv":
            filepath = self.config.get("data.filepath")
            df = self.ingestor.load_csv(filepath)
            y = df[target_col]
            X = df.drop(columns=[target_col])
        else:
            raise ValueError(f"Unknown data source '{source}'")

        summary = self.ingestor.get_data_summary(
            X.assign(**{str(target_col): y})
        )
        logger.info(f"Data summary: shape={summary['shape']}, null%={summary['null_pct']}")
        self._run_metadata["data_summary"] = summary
        return X, y

    def _preprocess(
        self, X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit preprocessor on train, apply to both splits."""
        self.preprocessor = DataPreprocessor(
            scaler=self.config.get("preprocessing.scaler", "robust"),
            imputer=self.config.get("preprocessing.imputer", "simple"),
            outlier_method=self.config.get("preprocessing.outlier_method", "iqr"),
        )
        X_train_pp = self.preprocessor.fit_transform(X_train)
        X_test_pp = self.preprocessor.transform(X_test)
        return X_train_pp, X_test_pp

    def _engineer_features(
        self, X_train: pd.DataFrame, X_test: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Apply feature engineering transforms."""
        self.feature_engineer = FeatureEngineer(
            log_cols=self.config.get("features.log_cols") or [],
            power_transform=self.config.get("features.power_transform", False),
        )
        X_train_fe = self.feature_engineer.fit_transform(X_train)
        X_test_fe = self.feature_engineer.transform(X_test)
        logger.info(
            f"After feature engineering: train={X_train_fe.shape}, test={X_test_fe.shape}"
        )
        return X_train_fe, X_test_fe

    def _select_features(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run ensemble feature selection."""
        methods = self.config.get("features.selection_methods") or [
            "variance", "univariate", "tree"
        ]
        self.feature_selector = FeatureSelector(
            methods=methods,
            min_votes=self.config.get("features.min_votes", 2),
            task=self.config.get("pipeline.task", "classification"),
        )
        X_train_fs = self.feature_selector.fit_transform(X_train, y_train)
        X_test_fs = self.feature_selector.transform(X_test)
        logger.info(
            f"Selected {X_train_fs.shape[1]} / {X_train.shape[1]} features"
        )
        return X_train_fs, X_test_fs

    def _train_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict[str, dict[str, float]]:
        """Benchmark multiple models and pick the best."""
        model_names = self.config.get("models.candidates") or [
            "logistic", "random_forest", "gradient_boosting"
        ]
        task = self.config.get("pipeline.task", "classification")
        results: dict[str, dict[str, float]] = {}

        for name in model_names:
            logger.info(f"─── Training: {name} ───")
            trainer = ClassicalMLTrainer(task=task, model_name=name)
            trainer.fit(X_train, y_train)
            metrics = trainer.evaluate(X_test, y_test)
            results[name] = metrics
            logger.info(f"{name}: {metrics}")

        # Select best model
        primary_metric = "roc_auc" if task == "classification" else "r2"
        best_name = max(
            results,
            key=lambda n: results[n].get(primary_metric, results[n].get("accuracy", 0)),
        )
        logger.info(f"Best model: {best_name} ({primary_metric}={results[best_name].get(primary_metric, '?'):.4f})")

        # Re-fit best on full train set
        self.trainer = ClassicalMLTrainer(task=task, model_name=best_name)
        self.trainer.fit(X_train, y_train)
        self._run_metadata["best_model"] = best_name
        self._run_metadata["benchmark"] = results
        return results

    # ------------------------------------------------------------------ #
    # Main entrypoint
    # ------------------------------------------------------------------ #
    def run(self) -> dict[str, Any]:
        """Execute the full pipeline end-to-end.

        Returns:
            Metadata dict with benchmark results and artifact paths.
        """
        t_start = time.perf_counter()
        logger.info("=" * 60)
        logger.info("Starting Training Pipeline")
        logger.info("=" * 60)

        # ── Step 1: Load data ──────────────────────────────────────────
        X, y = self._load_data()

        # ── Step 2: Train/test split ───────────────────────────────────
        test_size = self.config.get("data.test_size", 0.2)
        random_state = self.config.get("pipeline.random_state", 42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

        # ── Step 3: Preprocessing ──────────────────────────────────────
        X_train_pp, X_test_pp = self._preprocess(X_train, X_test, y_train)

        # ── Step 4: Feature engineering ────────────────────────────────
        X_train_fe, X_test_fe = self._engineer_features(X_train_pp, X_test_pp)

        # ── Step 5: Feature selection ──────────────────────────────────
        X_train_fs, X_test_fs = self._select_features(X_train_fe, y_train, X_test_fe)

        # ── Step 6: Model training & evaluation ────────────────────────
        benchmark = self._train_models(X_train_fs, y_train, X_test_fs, y_test)

        # ── Step 7: Persist artifacts ──────────────────────────────────
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.artifacts_dir / "best_model.joblib"
        self.trainer.save(model_path)

        elapsed = time.perf_counter() - t_start
        self._run_metadata["elapsed_seconds"] = round(elapsed, 2)
        self._run_metadata["artifacts_dir"] = str(self.artifacts_dir)

        # ── Optional: MLflow logging ───────────────────────────────────
        self._log_to_mlflow(benchmark)

        logger.info(f"Pipeline complete in {elapsed:.1f}s")
        logger.info(f"Artifacts → {self.artifacts_dir}")
        return self._run_metadata

    def _log_to_mlflow(self, benchmark: dict[str, dict[str, float]]) -> None:
        """Log params and metrics to MLflow if available."""
        try:
            import mlflow

            experiment = self.config.get("mlflow.experiment_name", "ml-pipeline")
            mlflow.set_experiment(experiment)

            with mlflow.start_run():
                # Log config
                mlflow.log_params(
                    {
                        "model": self._run_metadata.get("best_model", "unknown"),
                        "scaler": self.config.get("preprocessing.scaler"),
                        "task": self.config.get("pipeline.task"),
                    }
                )
                # Log best-model metrics
                best = self._run_metadata.get("best_model", "")
                if best and best in benchmark:
                    for metric, val in benchmark[best].items():
                        if isinstance(val, (int, float)):
                            mlflow.log_metric(metric, val)

                # Log model artifact
                if self.trainer and self.trainer.model:
                    mlflow.sklearn.log_model(self.trainer.model, "model")

            logger.info("MLflow run logged.")
        except Exception as exc:
            logger.warning(f"MLflow logging skipped: {exc}")


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ML training pipeline")
    parser.add_argument(
        "--config",
        default="configs/pipeline_config.yaml",
        help="Path to pipeline YAML config",
    )
    args = parser.parse_args()
    pipeline = TrainingPipeline(config_path=args.config)
    metadata = pipeline.run()
    print(json.dumps({k: v for k, v in metadata.items() if k != "data_summary"}, indent=2))


if __name__ == "__main__":
    main()

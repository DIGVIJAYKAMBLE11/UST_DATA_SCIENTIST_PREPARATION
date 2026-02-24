"""
Data Ingestion Module
=====================
Handles loading data from CSV, Parquet, SQL databases, and popular
open datasets (sklearn builtins, seaborn, Keras/TF datasets).

Design decisions
----------------
* Every public method logs entry/exit at INFO level and row/column counts.
* Schema validation is decoupled so it can be used independently.
* ``get_data_summary`` produces a portable dict — easy to serialise to JSON
  for MLflow run tagging.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Data Ingestion Pipeline
# ────────────────────────────────────────────────────────────────────────────
class DataIngestionPipeline:
    """
    Unified data loading interface supporting multiple source types.

    Supported sources
    -----------------
    * Local CSV / Parquet files
    * SQL databases (via SQLAlchemy)
    * scikit-learn toy / fetch datasets
    * Seaborn built-in datasets (Titanic, Diamonds, …)
    * Keras image/text datasets (MNIST, CIFAR-10, IMDB, …)
    """

    # ------------------------------------------------------------------ #
    # File-based loaders
    # ------------------------------------------------------------------ #
    def load_csv(self, filepath: str | Path, **kwargs: Any) -> pd.DataFrame:
        """Load a CSV file into a DataFrame.

        Args:
            filepath: Absolute or relative path to the CSV file.
            **kwargs: Forwarded to ``pd.read_csv``.

        Returns:
            Loaded DataFrame.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"CSV not found: {filepath}")

        logger.info(f"Loading CSV → {filepath}")
        df = pd.read_csv(filepath, **kwargs)
        logger.info(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
        return df

    def load_parquet(self, filepath: str | Path, **kwargs: Any) -> pd.DataFrame:
        """Load a Parquet file into a DataFrame."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Parquet not found: {filepath}")

        logger.info(f"Loading Parquet → {filepath}")
        df = pd.read_parquet(filepath, **kwargs)
        logger.info(f"Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
        return df

    def save_parquet(self, df: pd.DataFrame, filepath: str | Path, **kwargs: Any) -> None:
        """Persist a DataFrame to Parquet (preferred storage format)."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(filepath, index=False, **kwargs)
        logger.info(f"Saved Parquet → {filepath}  ({df.shape})")

    # ------------------------------------------------------------------ #
    # SQL loader
    # ------------------------------------------------------------------ #
    def load_from_sql(
        self,
        query: str,
        connection_string: str,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Execute a SQL query and return results as a DataFrame.

        Args:
            query:             SQL query string or table name.
            connection_string: SQLAlchemy-compatible connection URL,
                               e.g. ``"postgresql://user:pw@host/db"``.
            **kwargs:          Forwarded to ``pd.read_sql``.

        Returns:
            Query results as a DataFrame.
        """
        try:
            from sqlalchemy import create_engine, text  # noqa: F401
        except ImportError as exc:
            raise ImportError("Install sqlalchemy: pip install sqlalchemy") from exc

        logger.info("Connecting to database and executing query …")
        engine = create_engine(connection_string)
        with engine.connect() as conn:
            df = pd.read_sql(query, conn, **kwargs)
        logger.info(f"SQL result: {df.shape[0]:,} rows × {df.shape[1]} columns")
        return df

    # ------------------------------------------------------------------ #
    # Open-dataset loaders
    # ------------------------------------------------------------------ #
    def load_sklearn_dataset(
        self, dataset_name: str
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Load a scikit-learn built-in dataset.

        Args:
            dataset_name: One of ``iris``, ``breast_cancer``, ``wine``,
                          ``digits``, ``california_housing``.

        Returns:
            ``(features_df, target_series)`` tuple.
        """
        from sklearn import datasets

        _REGISTRY: dict[str, Any] = {
            "iris": datasets.load_iris,
            "breast_cancer": datasets.load_breast_cancer,
            "wine": datasets.load_wine,
            "digits": datasets.load_digits,
            "california_housing": datasets.fetch_california_housing,
        }

        if dataset_name not in _REGISTRY:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                f"Available: {sorted(_REGISTRY)}"
            )

        logger.info(f"Loading sklearn dataset: {dataset_name}")
        bunch = _REGISTRY[dataset_name]()
        df = pd.DataFrame(bunch.data, columns=bunch.feature_names)
        target = pd.Series(bunch.target, name="target")
        logger.info(f"Dataset shape: {df.shape}")
        return df, target

    def load_titanic(self) -> pd.DataFrame:
        """Load the Titanic dataset via seaborn (no download required)."""
        import seaborn as sns  # type: ignore

        logger.info("Loading Titanic dataset via seaborn …")
        df = sns.load_dataset("titanic")
        logger.info(f"Titanic shape: {df.shape}")
        return df

    def load_keras_dataset(
        self, dataset_name: str
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Load a Keras built-in dataset.

        Args:
            dataset_name: ``mnist``, ``fashion_mnist``, ``cifar10``, or
                          ``imdb``.

        Returns:
            ``((X_train, y_train), (X_test, y_test))`` as numpy arrays.
        """
        try:
            from tensorflow import keras  # type: ignore
        except ImportError as exc:
            raise ImportError("Install TensorFlow: pip install tensorflow") from exc

        _KERAS_DATASETS = {
            "mnist": keras.datasets.mnist,
            "fashion_mnist": keras.datasets.fashion_mnist,
            "cifar10": keras.datasets.cifar10,
            "imdb": keras.datasets.imdb,
        }

        if dataset_name not in _KERAS_DATASETS:
            raise ValueError(
                f"Unknown Keras dataset '{dataset_name}'. "
                f"Available: {sorted(_KERAS_DATASETS)}"
            )

        logger.info(f"Loading Keras dataset: {dataset_name}")
        (X_train, y_train), (X_test, y_test) = _KERAS_DATASETS[dataset_name].load_data()
        logger.info(
            f"Train: {X_train.shape}, Test: {X_test.shape}"
        )
        return (X_train, y_train), (X_test, y_test)

    # ------------------------------------------------------------------ #
    # Schema validation & data summary
    # ------------------------------------------------------------------ #
    def validate_schema(
        self,
        df: pd.DataFrame,
        expected_columns: list[str],
        expected_dtypes: dict[str, str] | None = None,
    ) -> bool:
        """Assert that required columns exist and optionally validate dtypes.

        Args:
            df:               DataFrame to validate.
            expected_columns: Column names that must be present.
            expected_dtypes:  Optional mapping of column → expected dtype string
                              (e.g. ``{"age": "float64"}``).

        Returns:
            ``True`` on success.

        Raises:
            ValueError: If required columns are missing.
        """
        missing = set(expected_columns) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        if expected_dtypes:
            for col, expected in expected_dtypes.items():
                actual = str(df[col].dtype)
                if actual != expected:
                    logger.warning(
                        f"Column '{col}': expected dtype={expected}, got {actual}"
                    )

        logger.info("Schema validation passed.")
        return True

    def get_data_summary(self, df: pd.DataFrame) -> dict[str, Any]:
        """Return a JSON-serialisable summary of a DataFrame.

        Useful for logging data quality metrics to MLflow or similar.
        """
        numeric_df = df.select_dtypes(include="number")
        return {
            "shape": list(df.shape),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "null_counts": df.isnull().sum().to_dict(),
            "null_pct": (df.isnull().mean() * 100).round(2).to_dict(),
            "duplicate_rows": int(df.duplicated().sum()),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 3),
            "numeric_stats": (
                numeric_df.describe().round(4).to_dict() if not numeric_df.empty else {}
            ),
        }

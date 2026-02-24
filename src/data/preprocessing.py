"""
Data Preprocessing Module
==========================
Stateful preprocessing transformers that implement the scikit-learn
``fit`` / ``transform`` interface so they can be dropped into Pipeline objects.

Classes
-------
* ``DataPreprocessor``   — high-level orchestrator
* ``OutlierHandler``     — IQR / Z-score outlier detection & capping
* ``ColumnTypeRouter``   — routes numeric vs categorical columns to distinct transformers
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
    LabelEncoder,
    OrdinalEncoder,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Outlier Handler
# ────────────────────────────────────────────────────────────────────────────
class OutlierHandler(BaseEstimator, TransformerMixin):
    """Cap / remove numeric outliers using IQR or Z-score rules.

    Parameters
    ----------
    method:       ``"iqr"`` or ``"zscore"``.
    threshold:    IQR multiplier (default 1.5) or Z-score threshold (default 3).
    strategy:     ``"clip"`` (winsorise) or ``"remove"`` (drop rows — only useful
                  in the training phase, not for inference).
    columns:      Columns to consider; if ``None`` all numeric columns are used.
    """

    def __init__(
        self,
        method: str = "iqr",
        threshold: float = 1.5,
        strategy: str = "clip",
        columns: list[str] | None = None,
    ) -> None:
        self.method = method
        self.threshold = threshold
        self.strategy = strategy
        self.columns = columns

        self._lower: dict[str, float] = {}
        self._upper: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: Any = None) -> "OutlierHandler":
        cols = self.columns or X.select_dtypes(include="number").columns.tolist()
        for col in cols:
            series = X[col].dropna()
            if self.method == "iqr":
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                self._lower[col] = q1 - self.threshold * iqr
                self._upper[col] = q3 + self.threshold * iqr
            elif self.method == "zscore":
                mu, sigma = series.mean(), series.std()
                self._lower[col] = mu - self.threshold * sigma
                self._upper[col] = mu + self.threshold * sigma
            else:
                raise ValueError(f"Unknown method '{self.method}'")
        logger.info(f"OutlierHandler fitted on {len(cols)} columns (method={self.method})")
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        X = X.copy()
        for col, lower in self._lower.items():
            upper = self._upper[col]
            if self.strategy == "clip":
                X[col] = X[col].clip(lower=lower, upper=upper)
            elif self.strategy == "remove":
                mask = X[col].between(lower, upper, inclusive="both") | X[col].isna()
                X = X[mask].reset_index(drop=True)
        return X


# ────────────────────────────────────────────────────────────────────────────
# Column Type Router
# ────────────────────────────────────────────────────────────────────────────
class ColumnTypeRouter(BaseEstimator, TransformerMixin):
    """Apply separate sklearn transformers to numeric and categorical columns.

    Parameters
    ----------
    numeric_transformer:      sklearn transformer for numeric columns.
    categorical_transformer:  sklearn transformer for categorical columns.
    numeric_cols:             Explicit list; auto-detected if ``None``.
    categorical_cols:         Explicit list; auto-detected if ``None``.
    """

    def __init__(
        self,
        numeric_transformer: Any = StandardScaler(),
        categorical_transformer: Any = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ),
        numeric_cols: list[str] | None = None,
        categorical_cols: list[str] | None = None,
    ) -> None:
        self.numeric_transformer = numeric_transformer
        self.categorical_transformer = categorical_transformer
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ColumnTypeRouter":
        self._num_cols = self.numeric_cols or X.select_dtypes(
            include="number"
        ).columns.tolist()
        self._cat_cols = self.categorical_cols or X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        if self._num_cols:
            self.numeric_transformer.fit(X[self._num_cols])
        if self._cat_cols:
            self.categorical_transformer.fit(X[self._cat_cols])
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        X = X.copy()
        if self._num_cols:
            X[self._num_cols] = self.numeric_transformer.transform(X[self._num_cols])
        if self._cat_cols:
            X[self._cat_cols] = self.categorical_transformer.transform(X[self._cat_cols])
        return X


# ────────────────────────────────────────────────────────────────────────────
# High-level DataPreprocessor
# ────────────────────────────────────────────────────────────────────────────
class DataPreprocessor:
    """
    Orchestrates the full preprocessing workflow:

    1. Drop constant / near-constant columns.
    2. Handle missing values (numeric → median/mean/KNN, categorical → mode).
    3. Cap outliers (IQR-based by default).
    4. Scale numeric features.
    5. Encode categorical features.

    Parameters
    ----------
    scaler:         ``"standard"``, ``"robust"``, or ``"minmax"``.
    imputer:        ``"simple"`` or ``"knn"``.
    outlier_method: ``"iqr"`` or ``"zscore"`` or ``None`` to skip.
    drop_threshold: Drop columns where > this fraction of values are missing.
    """

    _SCALERS = {
        "standard": StandardScaler,
        "robust": RobustScaler,
        "minmax": MinMaxScaler,
    }

    def __init__(
        self,
        scaler: str = "robust",
        imputer: str = "simple",
        outlier_method: str | None = "iqr",
        drop_threshold: float = 0.90,
    ) -> None:
        self.scaler = scaler
        self.imputer = imputer
        self.outlier_method = outlier_method
        self.drop_threshold = drop_threshold

        self._dropped_cols: list[str] = []
        self._num_pipeline: Pipeline | None = None
        self._cat_pipeline: Pipeline | None = None
        self._num_cols: list[str] = []
        self._cat_cols: list[str] = []
        self._fitted = False

    # ------------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame, target_col: str | None = None) -> "DataPreprocessor":
        """Fit all preprocessing steps on training data.

        Args:
            df:         Training DataFrame (including target column if present).
            target_col: Name of the target column to exclude from transforms.
        """
        work = df.drop(columns=[target_col], errors="ignore") if target_col else df.copy()

        # Step 1: drop high-missingness columns
        miss_frac = work.isnull().mean()
        self._dropped_cols = miss_frac[miss_frac > self.drop_threshold].index.tolist()
        if self._dropped_cols:
            logger.info(f"Dropping high-missingness columns: {self._dropped_cols}")
        work = work.drop(columns=self._dropped_cols)

        # Step 2: identify column types
        self._num_cols = work.select_dtypes(include="number").columns.tolist()
        self._cat_cols = work.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        # Step 3: numeric pipeline
        num_imputer = (
            KNNImputer(n_neighbors=5)
            if self.imputer == "knn"
            else SimpleImputer(strategy="median")
        )
        scaler_cls = self._SCALERS.get(self.scaler, RobustScaler)
        num_steps = [("imputer", num_imputer), ("scaler", scaler_cls())]
        if self.outlier_method:
            num_steps.insert(0, ("outliers", OutlierHandler(method=self.outlier_method)))
        self._num_pipeline = Pipeline(num_steps)

        if self._num_cols:
            self._num_pipeline.fit(work[self._num_cols])

        # Step 4: categorical pipeline
        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
        self._cat_pipeline = Pipeline(cat_steps)
        if self._cat_cols:
            self._cat_pipeline.fit(work[self._cat_cols])

        self._fitted = True
        logger.info(
            f"DataPreprocessor fitted — "
            f"{len(self._num_cols)} numeric, {len(self._cat_cols)} categorical columns"
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted preprocessing to new data."""
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        out = df.drop(columns=self._dropped_cols, errors="ignore").copy()

        if self._num_cols and self._num_pipeline:
            num_data = self._num_pipeline.transform(
                out[self._num_cols].reindex(columns=self._num_cols)
            )
            out[self._num_cols] = num_data

        if self._cat_cols and self._cat_pipeline:
            cat_data = self._cat_pipeline.transform(
                out[self._cat_cols].reindex(columns=self._cat_cols)
            )
            out[self._cat_cols] = cat_data

        return out

    def fit_transform(
        self, df: pd.DataFrame, target_col: str | None = None
    ) -> pd.DataFrame:
        """Fit then transform in one step."""
        return self.fit(df, target_col=target_col).transform(df)

    def get_feature_names(self) -> list[str]:
        """Return list of output feature column names."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return self._num_cols + self._cat_cols

    @staticmethod
    def encode_target(series: pd.Series) -> tuple[np.ndarray, LabelEncoder]:
        """Encode a classification target to integers.

        Returns:
            Encoded array and the fitted LabelEncoder.
        """
        le = LabelEncoder()
        encoded = le.fit_transform(series)
        return encoded, le

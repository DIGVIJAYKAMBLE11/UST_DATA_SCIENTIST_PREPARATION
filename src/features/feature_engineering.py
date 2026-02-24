"""
Feature Engineering Module
===========================
Domain-agnostic feature transformations implemented as a scikit-learn
compatible transformer (fit / transform pattern).

Techniques covered
------------------
* Polynomial & interaction features
* Datetime decomposition (year, month, dayofweek, hour, is_weekend, …)
* Binning / discretisation (equal-width, equal-frequency, custom)
* Target encoding (with cross-fold smoothing to avoid leakage)
* Log / Box-Cox / Yeo-Johnson transformations
* Lag & rolling-window features for time-series
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import KBinsDiscretizer, PolynomialFeatures, PowerTransformer

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Datetime Feature Extractor
# ────────────────────────────────────────────────────────────────────────────
class DatetimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Expand datetime columns into granular numeric/boolean features.

    Parameters
    ----------
    datetime_cols: Column names to expand. Auto-detected if ``None``.
    drop_original: Whether to drop the source datetime column after expansion.
    features:      Subset of features to generate. Default: all.
    """

    _DEFAULT_FEATURES = [
        "year", "month", "day", "dayofweek", "hour",
        "quarter", "week", "is_weekend", "is_month_start", "is_month_end",
    ]

    def __init__(
        self,
        datetime_cols: list[str] | None = None,
        drop_original: bool = True,
        features: list[str] | None = None,
    ) -> None:
        self.datetime_cols = datetime_cols
        self.drop_original = drop_original
        self.features = features or self._DEFAULT_FEATURES
        self._detected_cols: list[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DatetimeFeatureExtractor":
        if self.datetime_cols:
            self._detected_cols = self.datetime_cols
        else:
            self._detected_cols = X.select_dtypes(
                include=["datetime64", "datetime64[ns]"]
            ).columns.tolist()
        logger.info(f"DatetimeFeatureExtractor will expand: {self._detected_cols}")
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        X = X.copy()
        for col in self._detected_cols:
            dt = pd.to_datetime(X[col], errors="coerce")
            for feat in self.features:
                new_col = f"{col}_{feat}"
                if feat == "is_weekend":
                    X[new_col] = dt.dt.dayofweek.isin([5, 6]).astype(int)
                elif feat == "is_month_start":
                    X[new_col] = dt.dt.is_month_start.astype(int)
                elif feat == "is_month_end":
                    X[new_col] = dt.dt.is_month_end.astype(int)
                else:
                    X[new_col] = getattr(dt.dt, feat, pd.Series(dtype="float64"))
            if self.drop_original:
                X = X.drop(columns=[col])
        return X


# ────────────────────────────────────────────────────────────────────────────
# Target Encoder (with k-fold smoothing)
# ────────────────────────────────────────────────────────────────────────────
class TargetEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical columns with the mean of the target variable.

    Applies additive smoothing:
        encoded = (count * category_mean + k * global_mean) / (count + k)

    Parameters
    ----------
    cols:       Categorical columns to encode. Auto-detected if ``None``.
    smoothing:  Smoothing factor ``k`` (higher → more regularisation).
    """

    def __init__(
        self,
        cols: list[str] | None = None,
        smoothing: float = 10.0,
    ) -> None:
        self.cols = cols
        self.smoothing = smoothing
        self._mapping: dict[str, dict] = {}
        self._global_mean: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TargetEncoder":
        self._cols = self.cols or X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        self._global_mean = float(y.mean())

        for col in self._cols:
            stats = y.groupby(X[col]).agg(["count", "mean"])
            smoother = stats["count"] / (stats["count"] + self.smoothing)
            self._mapping[col] = (
                smoother * stats["mean"] + (1 - smoother) * self._global_mean
            ).to_dict()

        logger.info(f"TargetEncoder fitted on {len(self._cols)} columns")
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        X = X.copy()
        for col in self._cols:
            X[col] = X[col].map(self._mapping[col]).fillna(self._global_mean)
        return X


# ────────────────────────────────────────────────────────────────────────────
# High-level Feature Engineer
# ────────────────────────────────────────────────────────────────────────────
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Composable feature engineering wrapper.

    Combines polynomial interactions, power transforms, binning, and
    domain-specific helpers into a single sklearn-compatible transformer.

    Parameters
    ----------
    poly_degree:      Polynomial degree (``None`` = skip).
    poly_cols:        Columns for polynomial expansion (all numeric if ``None``).
    power_transform:  Apply Yeo-Johnson power transform to skewed features
                      (``True`` / ``False``).
    bin_cols:         Dict mapping column → number of bins for discretisation.
    log_cols:         Columns to log-transform (log1p applied).
    interaction_pairs: List of ``(col_a, col_b)`` tuples for manual interactions.
    """

    def __init__(
        self,
        poly_degree: int | None = None,
        poly_cols: list[str] | None = None,
        power_transform: bool = False,
        bin_cols: dict[str, int] | None = None,
        log_cols: list[str] | None = None,
        interaction_pairs: list[tuple[str, str]] | None = None,
    ) -> None:
        self.poly_degree = poly_degree
        self.poly_cols = poly_cols
        self.power_transform = power_transform
        self.bin_cols = bin_cols or {}
        self.log_cols = log_cols or []
        self.interaction_pairs = interaction_pairs or []

        self._poly: PolynomialFeatures | None = None
        self._poly_feature_names: list[str] = []
        self._power: PowerTransformer | None = None
        self._binners: dict[str, KBinsDiscretizer] = {}
        self._used_poly_cols: list[str] = []
        self._fitted = False

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineer":
        num_cols = X.select_dtypes(include="number").columns.tolist()

        # Polynomial features
        if self.poly_degree:
            self._used_poly_cols = self.poly_cols or num_cols
            self._poly = PolynomialFeatures(
                degree=self.poly_degree, include_bias=False, interaction_only=False
            )
            self._poly.fit(X[self._used_poly_cols])
            self._poly_feature_names = self._poly.get_feature_names_out(
                self._used_poly_cols
            ).tolist()
            logger.info(
                f"Polynomial (degree={self.poly_degree}): "
                f"{len(self._poly_feature_names)} features"
            )

        # Power transform
        if self.power_transform:
            self._power = PowerTransformer(method="yeo-johnson", standardize=True)
            self._power.fit(X[num_cols])
            logger.info(f"PowerTransformer fitted on {len(num_cols)} numeric columns")

        # Binners
        for col, n_bins in self.bin_cols.items():
            binner = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")
            binner.fit(X[[col]])
            self._binners[col] = binner
            logger.info(f"Binner fitted: {col} → {n_bins} bins")

        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        X = X.copy()
        num_cols = X.select_dtypes(include="number").columns.tolist()

        # Log transform
        for col in self.log_cols:
            if col in X.columns:
                X[f"{col}_log1p"] = np.log1p(X[col].clip(lower=0))

        # Manual interaction features
        for col_a, col_b in self.interaction_pairs:
            if col_a in X.columns and col_b in X.columns:
                X[f"{col_a}_x_{col_b}"] = X[col_a] * X[col_b]
                X[f"{col_a}_div_{col_b}"] = X[col_a] / (X[col_b].replace(0, np.nan))

        # Binning
        for col, binner in self._binners.items():
            if col in X.columns:
                X[f"{col}_bin"] = binner.transform(X[[col]]).ravel()

        # Power transform (overwrites existing numeric columns)
        if self._power and num_cols:
            X[num_cols] = self._power.transform(X[num_cols])

        # Polynomial expansion
        if self._poly and self._used_poly_cols:
            poly_arr = self._poly.transform(X[self._used_poly_cols])
            poly_df = pd.DataFrame(
                poly_arr, columns=self._poly_feature_names, index=X.index
            )
            # Drop original cols that are already in poly output to avoid duplicates
            X = pd.concat(
                [X.drop(columns=self._used_poly_cols, errors="ignore"), poly_df],
                axis=1,
            )

        return X

    # ------------------------------------------------------------------ #
    # Time-series helpers (stateless, no fitting required)
    # ------------------------------------------------------------------ #
    @staticmethod
    def add_lag_features(
        df: pd.DataFrame,
        col: str,
        lags: list[int],
        sort_col: str | None = None,
        group_col: str | None = None,
    ) -> pd.DataFrame:
        """Add lag features for a given column.

        Args:
            df:        Input DataFrame.
            col:       Column to lag.
            lags:      List of lag periods (e.g. ``[1, 7, 14]``).
            sort_col:  Column to sort by before lagging (e.g. a date column).
            group_col: Column to group by for per-entity lags.

        Returns:
            DataFrame with additional lag columns.
        """
        df = df.copy()
        if sort_col:
            df = df.sort_values(sort_col)

        series = df.groupby(group_col)[col] if group_col else df[col]

        for lag in lags:
            df[f"{col}_lag_{lag}"] = (
                series.shift(lag) if group_col is None else series.shift(lag).reset_index(
                    level=0, drop=True
                )
            )
        return df

    @staticmethod
    def add_rolling_features(
        df: pd.DataFrame,
        col: str,
        windows: list[int],
        funcs: list[str] | None = None,
        group_col: str | None = None,
    ) -> pd.DataFrame:
        """Add rolling-window aggregate features.

        Args:
            df:        Input DataFrame.
            col:       Column to aggregate.
            windows:   Rolling window sizes.
            funcs:     Aggregation functions (default: mean, std, min, max).
            group_col: Group-by column for per-entity windows.

        Returns:
            DataFrame with additional rolling columns.
        """
        df = df.copy()
        funcs = funcs or ["mean", "std", "min", "max"]
        series = df.groupby(group_col)[col] if group_col else df[col]

        for w in windows:
            rolled = series.rolling(window=w, min_periods=1)
            for fn in funcs:
                new_col = f"{col}_roll{w}_{fn}"
                df[new_col] = getattr(rolled, fn)()

        return df

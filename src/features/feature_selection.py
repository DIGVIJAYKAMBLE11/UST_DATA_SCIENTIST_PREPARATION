"""
Feature Selection Module
========================
Provides multiple selection strategies that can be composed via an ensemble
"vote" approach — features surviving ≥ N independent methods are kept.

Strategies
----------
1. Variance threshold       — remove near-zero-variance features
2. Univariate statistics    — chi², ANOVA F, mutual information
3. L1 (Lasso) regularisation
4. Tree-based importance    — RandomForest / GradientBoosting
5. Recursive Feature Elimination with Cross-Validation (RFECV)
6. Correlation-based pruning — remove highly correlated pairs
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import (
    RFECV,
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    f_classif,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import LassoCV
from sklearn.model_selection import StratifiedKFold

from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Ensemble feature selector.

    Each enabled method votes on whether a feature should be retained.
    Features whose vote count ≥ ``min_votes`` are kept.

    Parameters
    ----------
    methods:           List of methods to use. Choices:
                       ``variance``, ``univariate``, ``lasso``,
                       ``tree``, ``rfecv``, ``correlation``.
    min_votes:         Minimum votes (out of enabled methods) to keep a feature.
    variance_threshold: Features with var < this are dropped.
    k_best:            Number of features for univariate SelectKBest.
    task:              ``"classification"`` or ``"regression"``.
    corr_threshold:    Drop one of each pair with |corr| > this.
    random_state:      RNG seed for reproducibility.
    """

    _ALL_METHODS = ("variance", "univariate", "lasso", "tree", "rfecv", "correlation")

    def __init__(
        self,
        methods: list[str] | None = None,
        min_votes: int = 2,
        variance_threshold: float = 0.01,
        k_best: int = 20,
        task: str = "classification",
        corr_threshold: float = 0.95,
        random_state: int = 42,
    ) -> None:
        self.methods = methods or ["variance", "univariate", "tree"]
        self.min_votes = min_votes
        self.variance_threshold = variance_threshold
        self.k_best = k_best
        self.task = task
        self.corr_threshold = corr_threshold
        self.random_state = random_state

        self.selected_features_: list[str] = []
        self.votes_: pd.DataFrame | None = None
        self._fitted = False

    # ------------------------------------------------------------------ #
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureSelector":
        """Run every enabled method and compute vote counts."""
        feature_names = X.columns.tolist()
        votes = pd.DataFrame(0, index=feature_names, columns=self.methods)

        # 1. Variance threshold
        if "variance" in self.methods:
            sel = VarianceThreshold(threshold=self.variance_threshold).fit(X)
            mask = sel.get_support()
            votes.loc[np.array(feature_names)[mask], "variance"] = 1
            logger.info(f"[variance] kept {mask.sum()} / {len(mask)} features")

        # 2. Univariate
        if "univariate" in self.methods:
            score_fn = (
                f_classif if self.task == "classification" else mutual_info_regression
            )
            k = min(self.k_best, X.shape[1])
            sel = SelectKBest(score_fn, k=k).fit(X, y)
            mask = sel.get_support()
            votes.loc[np.array(feature_names)[mask], "univariate"] = 1
            logger.info(f"[univariate] selected top-{k} features")

        # 3. Lasso (L1)
        if "lasso" in self.methods:
            lasso = LassoCV(cv=5, random_state=self.random_state, max_iter=5000).fit(X, y)
            sel = SelectFromModel(lasso, prefit=True)
            mask = sel.get_support()
            votes.loc[np.array(feature_names)[mask], "lasso"] = 1
            logger.info(f"[lasso] kept {mask.sum()} features (α={lasso.alpha_:.4f})")

        # 4. Tree importance
        if "tree" in self.methods:
            rf = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1,
            ).fit(X, y)
            sel = SelectFromModel(rf, prefit=True, threshold="mean")
            mask = sel.get_support()
            votes.loc[np.array(feature_names)[mask], "tree"] = 1
            logger.info(f"[tree] kept {mask.sum()} features above mean importance")

        # 5. RFECV
        if "rfecv" in self.methods:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
            estimator = GradientBoostingClassifier(
                n_estimators=100, random_state=self.random_state
            )
            rfecv = RFECV(estimator, step=1, cv=cv, scoring="roc_auc", n_jobs=-1)
            rfecv.fit(X, y)
            mask = rfecv.support_
            votes.loc[np.array(feature_names)[mask], "rfecv"] = 1
            logger.info(f"[rfecv] optimal n_features={rfecv.n_features_}")

        # 6. Correlation pruning
        if "correlation" in self.methods:
            corr = X.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            to_drop = {
                col for col in upper.columns if (upper[col] > self.corr_threshold).any()
            }
            keep = [f for f in feature_names if f not in to_drop]
            votes.loc[keep, "correlation"] = 1
            logger.info(
                f"[correlation] removed {len(to_drop)} correlated features "
                f"(threshold={self.corr_threshold})"
            )

        # Aggregate votes
        votes["total_votes"] = votes.sum(axis=1)
        self.votes_ = votes
        self.selected_features_ = votes[
            votes["total_votes"] >= self.min_votes
        ].index.tolist()

        logger.info(
            f"FeatureSelector: {len(self.selected_features_)} / {len(feature_names)} "
            f"features selected (min_votes={self.min_votes})"
        )
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        available = [c for c in self.selected_features_ if c in X.columns]
        return X[available]

    def get_importance_report(self) -> pd.DataFrame:
        """Return a sorted vote summary for all features."""
        if self.votes_ is None:
            raise RuntimeError("Call fit() first.")
        return self.votes_.sort_values("total_votes", ascending=False)

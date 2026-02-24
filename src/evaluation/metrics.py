"""
Model Evaluation & Monitoring
==============================
Comprehensive evaluation utilities for classification and regression tasks.

Covers
------
* Classification: accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
  confusion matrix, calibration curve, lift curve
* Regression: RMSE, MAE, MAPE, R², adjusted R², residual diagnostics
* Threshold optimisation (F1 / Youden J / custom)
* Bias & fairness metrics across protected groups
* Model monitoring: PSI (Population Stability Index), data drift detection
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Classification Evaluator
# ────────────────────────────────────────────────────────────────────────────
class ModelEvaluator:
    """
    Unified evaluation interface for both classification and regression.

    Parameters
    ----------
    task:        ``"classification"`` or ``"regression"``.
    threshold:   Decision threshold for binary classification (default 0.5).
    """

    def __init__(self, task: str = "classification", threshold: float = 0.5) -> None:
        self.task = task
        self.threshold = threshold

    # ------------------------------------------------------------------ #
    # Classification
    # ------------------------------------------------------------------ #
    def classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray | None = None,
        class_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute a comprehensive classification metric dict.

        Args:
            y_true:      Ground-truth labels.
            y_pred:      Predicted class labels.
            y_proba:     Predicted probabilities (N, C) — enables AUC metrics.
            class_names: Label names for the confusion matrix.

        Returns:
            Dict with all scalar metrics and the confusion matrix DataFrame.
        """
        metrics: dict[str, Any] = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        }

        if y_proba is not None:
            try:
                n_classes = y_proba.shape[1] if y_proba.ndim > 1 else 2
                if n_classes == 2:
                    p = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
                    metrics["roc_auc"] = roc_auc_score(y_true, p)
                    metrics["pr_auc"] = average_precision_score(y_true, p)
                    metrics["log_loss"] = log_loss(y_true, y_proba)
                else:
                    metrics["roc_auc_ovr_weighted"] = roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="weighted"
                    )
                    metrics["log_loss"] = log_loss(y_true, y_proba)
            except Exception as exc:
                logger.warning(f"AUC computation failed: {exc}")

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        labels = class_names or [str(i) for i in sorted(np.unique(y_true))]
        metrics["confusion_matrix"] = pd.DataFrame(cm, index=labels, columns=labels)

        for k, v in metrics.items():
            if isinstance(v, float):
                logger.info(f"  {k}: {v:.4f}")

        return metrics

    def optimise_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        metric: str = "f1",
        n_thresholds: int = 100,
    ) -> tuple[float, float]:
        """Find the decision threshold that maximises a given binary metric.

        Args:
            y_true:       Ground-truth binary labels.
            y_proba:      Positive-class probabilities.
            metric:       ``"f1"``, ``"youden"``, or ``"precision"``.
            n_thresholds: Number of candidate thresholds.

        Returns:
            ``(best_threshold, best_metric_value)``
        """
        thresholds = np.linspace(0.01, 0.99, n_thresholds)
        best_thr, best_val = 0.5, 0.0

        for thr in thresholds:
            preds = (y_proba >= thr).astype(int)
            if metric == "f1":
                val = f1_score(y_true, preds, zero_division=0)
            elif metric == "youden":
                tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
                val = tp / (tp + fn) - fp / (fp + tn)  # sensitivity - (1-specificity)
            elif metric == "precision":
                val = precision_score(y_true, preds, zero_division=0)
            else:
                raise ValueError(f"Unknown metric '{metric}'")

            if val > best_val:
                best_val = val
                best_thr = float(thr)

        logger.info(f"Optimal threshold ({metric}): {best_thr:.3f} → {best_val:.4f}")
        return best_thr, best_val

    # ------------------------------------------------------------------ #
    # Regression
    # ------------------------------------------------------------------ #
    def regression_report(
        self, y_true: np.ndarray, y_pred: np.ndarray, n_features: int = 1
    ) -> dict[str, float]:
        """Compute regression evaluation metrics.

        Args:
            y_true:     Ground-truth values.
            y_pred:     Model predictions.
            n_features: Number of features (for adjusted R²).

        Returns:
            Dict of metrics.
        """
        n = len(y_true)
        r2 = r2_score(y_true, y_pred)
        adj_r2 = 1 - (1 - r2) * (n - 1) / max(n - n_features - 1, 1)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mape = mean_absolute_percentage_error(y_true, y_pred)

        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "mape": float(mape),
            "r2": float(r2),
            "adj_r2": float(adj_r2),
            "residual_mean": float(np.mean(y_pred - y_true)),
            "residual_std": float(np.std(y_pred - y_true)),
        }
        for k, v in metrics.items():
            logger.info(f"  {k}: {v:.4f}")
        return metrics

    # ------------------------------------------------------------------ #
    # Fairness / Bias
    # ------------------------------------------------------------------ #
    def fairness_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        protected: pd.Series,
    ) -> pd.DataFrame:
        """Compute per-group performance metrics for fairness analysis.

        Args:
            y_true:    Ground-truth labels.
            y_pred:    Predicted labels.
            protected: Series with protected attribute values (e.g. gender).

        Returns:
            DataFrame with accuracy, F1, and positive-rate per group.
        """
        rows = []
        for group in protected.unique():
            mask = protected == group
            rows.append(
                {
                    "group": group,
                    "n": int(mask.sum()),
                    "accuracy": accuracy_score(y_true[mask], y_pred[mask]),
                    "f1": f1_score(y_true[mask], y_pred[mask], zero_division=0),
                    "positive_rate": float(y_pred[mask].mean()),
                }
            )

        df = pd.DataFrame(rows).set_index("group")

        # Demographic parity difference
        max_pr = df["positive_rate"].max()
        min_pr = df["positive_rate"].min()
        logger.info(
            f"Demographic parity gap: {max_pr - min_pr:.4f} "
            f"(ideal = 0)"
        )
        return df

    # ------------------------------------------------------------------ #
    # Monitoring / Drift
    # ------------------------------------------------------------------ #
    @staticmethod
    def population_stability_index(
        expected: np.ndarray,
        actual: np.ndarray,
        buckets: int = 10,
    ) -> float:
        """Compute PSI to detect distribution shift between train and prod.

        PSI < 0.10  → no significant shift
        PSI 0.10–0.25 → moderate shift, monitor
        PSI > 0.25  → significant shift, retrain

        Args:
            expected: Reference (training) score distribution.
            actual:   Current (production) score distribution.
            buckets:  Number of equal-width bins.

        Returns:
            PSI value.
        """
        breaks = np.linspace(0, 1, buckets + 1)
        breaks[0] -= 1e-8
        breaks[-1] += 1e-8

        exp_pct = np.histogram(expected, breaks)[0] / len(expected)
        act_pct = np.histogram(actual, breaks)[0] / len(actual)

        # Avoid log(0) with small epsilon
        eps = 1e-8
        psi = np.sum(
            (act_pct - exp_pct) * np.log((act_pct + eps) / (exp_pct + eps))
        )
        logger.info(f"PSI = {psi:.4f}")
        return float(psi)

    @staticmethod
    def feature_drift_report(
        ref: pd.DataFrame,
        curr: pd.DataFrame,
        threshold_psi: float = 0.1,
    ) -> pd.DataFrame:
        """Compute PSI for every numeric column to flag drifted features.

        Args:
            ref:            Reference (training) DataFrame.
            curr:           Current (production) DataFrame.
            threshold_psi:  PSI threshold for flagging drift.

        Returns:
            DataFrame with PSI per feature and drift flag.
        """
        numeric_cols = ref.select_dtypes(include="number").columns
        rows = []
        for col in numeric_cols:
            ref_vals = ref[col].dropna().values
            curr_vals = curr[col].dropna().values
            if len(ref_vals) < 10 or len(curr_vals) < 10:
                continue

            # Normalise to [0, 1] using reference range
            lo, hi = ref_vals.min(), ref_vals.max()
            if hi == lo:
                continue
            ref_n = np.clip((ref_vals - lo) / (hi - lo), 0, 1)
            curr_n = np.clip((curr_vals - lo) / (hi - lo), 0, 1)
            psi = ModelEvaluator.population_stability_index(ref_n, curr_n)
            rows.append({"feature": col, "psi": psi, "drifted": psi > threshold_psi})

        return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)

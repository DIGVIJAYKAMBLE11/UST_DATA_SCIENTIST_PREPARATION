"""
pytest fixtures shared across the test suite.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression


# ── Classification dataset ────────────────────────────────────────────────
@pytest.fixture(scope="session")
def clf_dataset():
    """Binary classification dataset (200 samples, 10 features)."""
    X, y = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    return df, pd.Series(y, name="target")


# ── Regression dataset ────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def reg_dataset():
    """Regression dataset (200 samples, 8 features)."""
    X, y = make_regression(
        n_samples=200,
        n_features=8,
        n_informative=5,
        noise=0.1,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    return df, pd.Series(y, name="target")


# ── Dirty DataFrame (with NaN, outliers, categoricals) ───────────────────
@pytest.fixture(scope="session")
def dirty_df():
    """DataFrame simulating real-world messiness."""
    rng = np.random.default_rng(42)
    n = 150
    df = pd.DataFrame(
        {
            "age":      rng.normal(35, 10, n),
            "income":   rng.exponential(50_000, n),
            "score":    rng.uniform(300, 850, n),
            "category": rng.choice(["A", "B", "C", None], n),
            "region":   rng.choice(["North", "South", "East", "West"], n),
        }
    )
    # Inject 10% missing values in numeric columns
    for col in ["age", "income", "score"]:
        idx = rng.choice(n, size=int(n * 0.10), replace=False)
        df.loc[idx, col] = np.nan

    # Inject outliers
    df.loc[0, "income"] = 5_000_000
    df.loc[1, "age"] = -5

    target = pd.Series(rng.integers(0, 2, n), name="target")
    return df, target


# ── Sequence data (for RNN tests) ─────────────────────────────────────────
@pytest.fixture(scope="session")
def seq_dataset():
    """Padded integer sequences for RNN unit tests."""
    rng = np.random.default_rng(42)
    n, max_len, vocab = 100, 50, 500
    X = rng.integers(1, vocab, size=(n, max_len))
    y = rng.integers(0, 2, size=n)
    return X, y


# ── Pipeline config fixture ───────────────────────────────────────────────
@pytest.fixture(scope="session")
def pipeline_config(tmp_path_factory):
    """Write a minimal pipeline config to a temp directory."""
    import yaml

    cfg = {
        "pipeline": {"task": "classification", "random_state": 42, "artifacts_dir": ""},
        "data": {
            "source": "sklearn",
            "dataset_name": "breast_cancer",
            "target_column": "target",
            "test_size": 0.2,
        },
        "preprocessing": {
            "scaler": "robust",
            "imputer": "simple",
            "outlier_method": "iqr",
            "drop_threshold": 0.9,
        },
        "features": {
            "log_cols": [],
            "power_transform": False,
            "selection_methods": ["variance", "univariate"],
            "min_votes": 1,
            "k_best": 10,
        },
        "models": {"candidates": ["logistic", "random_forest"], "calibrate": False},
        "mlflow": {"experiment_name": "test-run"},
        "logging": {"level": "WARNING", "log_dir": "/tmp/logs", "log_file": "test.log"},
    }

    tmp = tmp_path_factory.mktemp("configs")
    config_path = tmp / "pipeline_config.yaml"
    config_path.write_text(yaml.dump(cfg))

    # Update artifacts_dir to a temp location
    cfg["pipeline"]["artifacts_dir"] = str(tmp / "artifacts")
    config_path.write_text(yaml.dump(cfg))

    return str(config_path)

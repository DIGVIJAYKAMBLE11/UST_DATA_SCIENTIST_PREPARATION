"""
Unit tests for src/data/ingestion.py
"""
import numpy as np
import pandas as pd
import pytest

from src.data.ingestion import DataIngestionPipeline


@pytest.fixture
def ingestor():
    return DataIngestionPipeline()


# ── load_sklearn_dataset ──────────────────────────────────────────────────

class TestLoadSklearnDataset:
    def test_breast_cancer_returns_correct_shape(self, ingestor):
        X, y = ingestor.load_sklearn_dataset("breast_cancer")
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert X.shape == (569, 30)
        assert len(y) == 569

    def test_iris_returns_correct_shape(self, ingestor):
        X, y = ingestor.load_sklearn_dataset("iris")
        assert X.shape == (150, 4)

    def test_unknown_dataset_raises(self, ingestor):
        with pytest.raises(ValueError, match="Unknown dataset"):
            ingestor.load_sklearn_dataset("nonexistent_dataset")

    def test_target_series_named(self, ingestor):
        _, y = ingestor.load_sklearn_dataset("wine")
        assert y.name == "target"

    def test_no_null_values(self, ingestor):
        X, y = ingestor.load_sklearn_dataset("breast_cancer")
        assert X.isnull().sum().sum() == 0


# ── load_csv ──────────────────────────────────────────────────────────────

class TestLoadCsv:
    def test_loads_valid_csv(self, ingestor, tmp_path):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        path = tmp_path / "test.csv"
        df.to_csv(path, index=False)
        result = ingestor.load_csv(path)
        pd.testing.assert_frame_equal(result, df)

    def test_missing_file_raises(self, ingestor):
        with pytest.raises(FileNotFoundError):
            ingestor.load_csv("/nonexistent/path/file.csv")

    def test_kwargs_forwarded(self, ingestor, tmp_path):
        """sep and nrows kwargs should be passed through."""
        data = "a|b|c\n1|2|3\n4|5|6\n7|8|9\n"
        path = tmp_path / "pipe.csv"
        path.write_text(data)
        result = ingestor.load_csv(path, sep="|", nrows=2)
        assert result.shape == (2, 3)


# ── load_parquet ──────────────────────────────────────────────────────────

class TestLoadParquet:
    def test_roundtrip(self, ingestor, tmp_path):
        df = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]})
        path = tmp_path / "test.parquet"
        ingestor.save_parquet(df, path)
        result = ingestor.load_parquet(path)
        pd.testing.assert_frame_equal(result, df)

    def test_missing_file_raises(self, ingestor):
        with pytest.raises(FileNotFoundError):
            ingestor.load_parquet("/no/such/file.parquet")


# ── validate_schema ───────────────────────────────────────────────────────

class TestValidateSchema:
    def test_passes_for_correct_columns(self, ingestor):
        df = pd.DataFrame({"a": [1], "b": [2]})
        assert ingestor.validate_schema(df, ["a", "b"]) is True

    def test_raises_for_missing_columns(self, ingestor):
        df = pd.DataFrame({"a": [1]})
        with pytest.raises(ValueError, match="Missing required columns"):
            ingestor.validate_schema(df, ["a", "b", "c"])

    def test_warns_for_wrong_dtype(self, ingestor, caplog):
        import logging
        df = pd.DataFrame({"age": ["30", "40"]})
        with caplog.at_level(logging.WARNING):
            ingestor.validate_schema(df, ["age"], {"age": "int64"})
        assert any("dtype mismatch" in rec.message for rec in caplog.records)


# ── get_data_summary ──────────────────────────────────────────────────────

class TestGetDataSummary:
    def test_summary_keys(self, ingestor):
        df = pd.DataFrame({"a": [1, 2, None], "b": ["x", "y", "z"]})
        summary = ingestor.get_data_summary(df)
        for key in ("shape", "dtypes", "null_counts", "null_pct", "duplicate_rows", "memory_mb"):
            assert key in summary

    def test_null_counts_correct(self, ingestor):
        df = pd.DataFrame({"a": [1, None, None]})
        summary = ingestor.get_data_summary(df)
        assert summary["null_counts"]["a"] == 2

    def test_shape_is_list(self, ingestor):
        df = pd.DataFrame({"a": range(10)})
        assert ingestor.get_data_summary(df)["shape"] == [10, 1]

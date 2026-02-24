"""
Integration tests for the training and inference pipelines.

Marked as 'slow' so they can be excluded from fast CI runs:
    pytest -m "not slow"
"""
import numpy as np
import pandas as pd
import pytest

from src.pipeline.training_pipeline import TrainingPipeline


@pytest.mark.slow
class TestTrainingPipeline:
    def test_pipeline_runs_end_to_end(self, pipeline_config):
        """Full pipeline should complete without errors and return metadata."""
        pipeline = TrainingPipeline(config_path=pipeline_config)
        metadata = pipeline.run()

        assert "best_model" in metadata
        assert "benchmark" in metadata
        assert "elapsed_seconds" in metadata
        assert metadata["elapsed_seconds"] > 0

    def test_pipeline_produces_artifacts(self, pipeline_config):
        """Best model joblib should be written to artifacts_dir."""
        import yaml
        from pathlib import Path

        with open(pipeline_config) as f:
            cfg = yaml.safe_load(f)
        artifacts_dir = Path(cfg["pipeline"]["artifacts_dir"])

        pipeline = TrainingPipeline(config_path=pipeline_config)
        pipeline.run()

        assert (artifacts_dir / "best_model.joblib").exists()

    def test_benchmark_contains_expected_models(self, pipeline_config):
        """Benchmark dict should have entries for all candidate models."""
        import yaml

        with open(pipeline_config) as f:
            cfg = yaml.safe_load(f)
        candidates = cfg["models"]["candidates"]

        pipeline = TrainingPipeline(config_path=pipeline_config)
        metadata = pipeline.run()

        for model_name in candidates:
            assert model_name in metadata["benchmark"]

    def test_best_model_accuracy_above_baseline(self, pipeline_config):
        """Best model should achieve >60% accuracy on breast_cancer."""
        pipeline = TrainingPipeline(config_path=pipeline_config)
        metadata = pipeline.run()
        best = metadata["best_model"]
        benchmark = metadata["benchmark"]
        acc = benchmark[best].get("accuracy", 0)
        assert acc > 0.60, f"Expected accuracy > 0.60, got {acc:.4f}"


# ════════════════════════════════════════════════════════════════════════════
# InferencePipeline unit tests (with mocked artifacts)
# ════════════════════════════════════════════════════════════════════════════
class TestInferencePipeline:
    @pytest.fixture
    def trained_artifacts(self, pipeline_config, tmp_path):
        """Run the training pipeline to produce real artifacts, then return the dir."""
        import yaml
        from pathlib import Path

        with open(pipeline_config) as f:
            cfg = yaml.safe_load(f)

        artifacts_dir = Path(cfg["pipeline"]["artifacts_dir"])
        pipeline = TrainingPipeline(config_path=pipeline_config)
        pipeline.run()
        return artifacts_dir, pipeline_config

    @pytest.mark.slow
    def test_inference_loads_model(self, trained_artifacts):
        from src.pipeline.inference_pipeline import InferencePipeline

        artifacts_dir, config_path = trained_artifacts
        inf = InferencePipeline(
            config_path=config_path, artifacts_dir=artifacts_dir
        )
        inf.load()
        assert inf._loaded is True

    @pytest.mark.slow
    def test_inference_predict_shape(self, trained_artifacts, clf_dataset):
        from src.pipeline.inference_pipeline import InferencePipeline

        artifacts_dir, config_path = trained_artifacts
        X, _ = clf_dataset

        inf = InferencePipeline(
            config_path=config_path, artifacts_dir=artifacts_dir
        ).load()
        result = inf.predict(X.head(10))
        assert len(result) == 10
        assert "prediction" in result.columns

    @pytest.mark.slow
    def test_inference_predict_single(self, trained_artifacts, clf_dataset):
        from src.pipeline.inference_pipeline import InferencePipeline

        artifacts_dir, config_path = trained_artifacts
        X, _ = clf_dataset
        sample = X.iloc[0].to_dict()

        inf = InferencePipeline(
            config_path=config_path, artifacts_dir=artifacts_dir
        ).load()
        result = inf.predict_single(sample)
        assert "prediction" in result

    def test_inference_load_missing_model_raises(self, tmp_path, pipeline_config):
        from src.pipeline.inference_pipeline import InferencePipeline

        inf = InferencePipeline(
            config_path=pipeline_config, artifacts_dir=str(tmp_path / "nonexistent")
        )
        with pytest.raises(FileNotFoundError):
            inf.load()

    def test_predict_before_load_raises(self, pipeline_config, clf_dataset):
        from src.pipeline.inference_pipeline import InferencePipeline

        X, _ = clf_dataset
        inf = InferencePipeline(config_path=pipeline_config, artifacts_dir="artifacts")
        with pytest.raises(RuntimeError, match="load"):
            inf.predict(X)

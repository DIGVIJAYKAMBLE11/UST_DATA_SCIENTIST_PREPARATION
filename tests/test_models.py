"""
Unit tests for src/models/classical_ml.py and deep learning models.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.models.classical_ml import ClassicalMLTrainer


# ════════════════════════════════════════════════════════════════════════════
# ClassicalMLTrainer — Classification
# ════════════════════════════════════════════════════════════════════════════
class TestClassicalMLClassification:
    @pytest.fixture
    def split_clf(self, clf_dataset):
        X, y = clf_dataset
        return train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    def test_logistic_fit_predict(self, split_clf):
        X_tr, X_te, y_tr, y_te = split_clf
        trainer = ClassicalMLTrainer(task="classification", model_name="logistic")
        trainer.fit(X_tr, y_tr)
        preds = trainer.predict(X_te)
        assert len(preds) == len(y_te)
        assert set(preds).issubset({0, 1})

    def test_random_forest_fit_predict(self, split_clf):
        X_tr, X_te, y_tr, y_te = split_clf
        trainer = ClassicalMLTrainer(task="classification", model_name="random_forest")
        trainer.fit(X_tr, y_tr)
        preds = trainer.predict(X_te)
        assert preds.shape == y_te.shape

    def test_predict_proba_shape(self, split_clf):
        X_tr, X_te, y_tr, y_te = split_clf
        trainer = ClassicalMLTrainer(task="classification", model_name="logistic")
        trainer.fit(X_tr, y_tr)
        proba = trainer.predict_proba(X_te)
        assert proba.shape == (len(X_te), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_predict_proba_in_0_1(self, split_clf):
        X_tr, X_te, y_tr, y_te = split_clf
        trainer = ClassicalMLTrainer(task="classification", model_name="logistic")
        trainer.fit(X_tr, y_tr)
        proba = trainer.predict_proba(X_te)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_evaluate_returns_expected_keys(self, split_clf):
        X_tr, X_te, y_tr, y_te = split_clf
        trainer = ClassicalMLTrainer(task="classification", model_name="logistic")
        trainer.fit(X_tr, y_tr)
        metrics = trainer.evaluate(X_te, y_te)
        assert "accuracy" in metrics
        assert "f1_weighted" in metrics

    def test_accuracy_above_baseline(self, split_clf):
        """A trained classifier should beat random (>50% on balanced data)."""
        X_tr, X_te, y_tr, y_te = split_clf
        trainer = ClassicalMLTrainer(task="classification", model_name="random_forest")
        trainer.fit(X_tr, y_tr)
        metrics = trainer.evaluate(X_te, y_te)
        assert metrics["accuracy"] > 0.65

    def test_predict_before_fit_raises(self, split_clf):
        X_tr, X_te, y_tr, y_te = split_clf
        trainer = ClassicalMLTrainer()
        with pytest.raises(RuntimeError, match="fit"):
            trainer.predict(X_te)

    def test_save_and_load(self, split_clf, tmp_path):
        X_tr, X_te, y_tr, y_te = split_clf
        trainer = ClassicalMLTrainer(task="classification", model_name="logistic")
        trainer.fit(X_tr, y_tr)
        path = tmp_path / "model.joblib"
        trainer.save(path)
        assert path.exists()
        loaded = ClassicalMLTrainer.load(path)
        loaded_preds = loaded.predict(X_te)
        assert len(loaded_preds) == len(y_te)

    def test_save_before_fit_raises(self, tmp_path):
        trainer = ClassicalMLTrainer()
        with pytest.raises(RuntimeError, match="Fit"):
            trainer.save(tmp_path / "model.joblib")

    def test_cross_validate_returns_dict(self, clf_dataset):
        X, y = clf_dataset
        trainer = ClassicalMLTrainer(task="classification", model_name="logistic", cv_folds=3)
        results = trainer.cross_validate(X, y, scoring=["accuracy"])
        assert "test_accuracy" in results

    def test_cross_validate_correct_fold_count(self, clf_dataset):
        X, y = clf_dataset
        trainer = ClassicalMLTrainer(task="classification", model_name="logistic", cv_folds=3)
        results = trainer.cross_validate(X, y, scoring=["accuracy"])
        assert len(results["test_accuracy"]) == 3

    def test_feature_importance_returns_dataframe(self, split_clf):
        X_tr, _, y_tr, _ = split_clf
        trainer = ClassicalMLTrainer(task="classification", model_name="random_forest")
        trainer.fit(X_tr, y_tr)
        fi = trainer.get_feature_importance(X_tr.columns.tolist())
        assert isinstance(fi, pd.DataFrame)
        assert "feature" in fi.columns
        assert "importance" in fi.columns
        assert len(fi) == X_tr.shape[1]


# ════════════════════════════════════════════════════════════════════════════
# ClassicalMLTrainer — Regression
# ════════════════════════════════════════════════════════════════════════════
class TestClassicalMLRegression:
    @pytest.fixture
    def split_reg(self, reg_dataset):
        X, y = reg_dataset
        return train_test_split(X, y, test_size=0.25, random_state=42)

    def test_ridge_fit_predict(self, split_reg):
        X_tr, X_te, y_tr, y_te = split_reg
        trainer = ClassicalMLTrainer(task="regression", model_name="ridge")
        trainer.fit(X_tr, y_tr)
        preds = trainer.predict(X_te)
        assert preds.shape == y_te.shape
        assert preds.dtype == np.float64

    def test_evaluate_regression_keys(self, split_reg):
        X_tr, X_te, y_tr, y_te = split_reg
        trainer = ClassicalMLTrainer(task="regression", model_name="ridge")
        trainer.fit(X_tr, y_tr)
        metrics = trainer.evaluate(X_te, y_te)
        assert "rmse" in metrics
        assert "r2" in metrics

    def test_r2_positive(self, split_reg):
        X_tr, X_te, y_tr, y_te = split_reg
        trainer = ClassicalMLTrainer(task="regression", model_name="random_forest")
        trainer.fit(X_tr, y_tr)
        metrics = trainer.evaluate(X_te, y_te)
        assert metrics["r2"] > 0


# ════════════════════════════════════════════════════════════════════════════
# ModelEvaluator
# ════════════════════════════════════════════════════════════════════════════
class TestModelEvaluator:
    from src.evaluation.metrics import ModelEvaluator

    def test_classification_report_keys(self):
        from src.evaluation.metrics import ModelEvaluator
        ev = ModelEvaluator(task="classification")
        y_true = np.array([0, 1, 0, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        report = ev.classification_report(y_true, y_pred)
        assert "accuracy" in report
        assert "f1_weighted" in report
        assert "confusion_matrix" in report

    def test_regression_report_keys(self):
        from src.evaluation.metrics import ModelEvaluator
        ev = ModelEvaluator(task="regression")
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.2])
        report = ev.regression_report(y_true, y_pred)
        assert "rmse" in report
        assert "r2" in report
        assert "mae" in report

    def test_psi_no_shift(self):
        from src.evaluation.metrics import ModelEvaluator
        dist = np.random.default_rng(0).uniform(0, 1, 10_000)
        psi = ModelEvaluator.population_stability_index(dist, dist)
        assert psi < 0.05  # same distribution → near-zero PSI

    def test_psi_large_shift(self):
        from src.evaluation.metrics import ModelEvaluator
        ref = np.random.default_rng(0).uniform(0, 0.3, 5_000)
        cur = np.random.default_rng(1).uniform(0.7, 1.0, 5_000)
        psi = ModelEvaluator.population_stability_index(ref, cur)
        assert psi > 0.25  # large shift → high PSI

    def test_optimise_threshold_returns_float(self):
        from src.evaluation.metrics import ModelEvaluator
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, 200)
        y_proba = rng.uniform(0, 1, 200)
        ev = ModelEvaluator()
        thr, val = ev.optimise_threshold(y_true, y_proba, metric="f1")
        assert 0.0 < thr < 1.0
        assert 0.0 <= val <= 1.0

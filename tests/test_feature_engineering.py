"""
Unit tests for src/features/feature_engineering.py and feature_selection.py
"""
import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import DataPreprocessor, OutlierHandler
from src.features.feature_engineering import (
    DatetimeFeatureExtractor,
    FeatureEngineer,
    TargetEncoder,
)
from src.features.feature_selection import FeatureSelector


# ════════════════════════════════════════════════════════════════════════════
# OutlierHandler
# ════════════════════════════════════════════════════════════════════════════
class TestOutlierHandler:
    def test_clip_strategy_does_not_change_shape(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4, 1000], "y": [5, 6, 7, 8, 9]})
        oh = OutlierHandler(method="iqr", strategy="clip")
        result = oh.fit_transform(df)
        assert result.shape == df.shape

    def test_outlier_is_capped(self):
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 1000.0]})
        oh = OutlierHandler(method="iqr", strategy="clip")
        result = oh.fit_transform(df)
        assert result["x"].max() < 1000.0

    def test_zscore_method(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 100).tolist() + [100.0]
        df = pd.DataFrame({"x": x})
        oh = OutlierHandler(method="zscore", threshold=3, strategy="clip")
        result = oh.fit_transform(df)
        assert result["x"].max() < 100.0

    def test_remove_strategy_reduces_rows(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4, 1000]})
        oh = OutlierHandler(method="iqr", strategy="remove")
        result = oh.fit_transform(df)
        assert len(result) < len(df)

    def test_transform_before_fit_raises(self):
        oh = OutlierHandler()
        with pytest.raises(AttributeError):
            oh.transform(pd.DataFrame({"x": [1, 2, 3]}))


# ════════════════════════════════════════════════════════════════════════════
# DataPreprocessor
# ════════════════════════════════════════════════════════════════════════════
class TestDataPreprocessor:
    def test_fit_transform_returns_dataframe(self, dirty_df):
        X, _ = dirty_df
        pp = DataPreprocessor()
        result = pp.fit_transform(X)
        assert isinstance(result, pd.DataFrame)

    def test_no_nulls_after_transform(self, dirty_df):
        X, _ = dirty_df
        pp = DataPreprocessor()
        result = pp.fit_transform(X)
        assert result.isnull().sum().sum() == 0

    def test_transform_without_fit_raises(self, dirty_df):
        X, _ = dirty_df
        pp = DataPreprocessor()
        with pytest.raises(RuntimeError, match="fit"):
            pp.transform(X)

    def test_high_missingness_column_dropped(self):
        df = pd.DataFrame({"a": [1, 2, 3], "bad": [None, None, None]})
        pp = DataPreprocessor(drop_threshold=0.5)
        result = pp.fit_transform(df)
        assert "bad" not in result.columns

    def test_fit_transform_same_as_fit_then_transform(self, dirty_df):
        X, _ = dirty_df
        pp1 = DataPreprocessor()
        pp2 = DataPreprocessor()
        r1 = pp1.fit_transform(X)
        r2 = pp2.fit(X).transform(X)
        pd.testing.assert_frame_equal(r1, r2)


# ════════════════════════════════════════════════════════════════════════════
# DatetimeFeatureExtractor
# ════════════════════════════════════════════════════════════════════════════
class TestDatetimeFeatureExtractor:
    @pytest.fixture
    def dt_df(self):
        return pd.DataFrame({
            "created_at": pd.to_datetime([
                "2023-01-15 10:30:00",
                "2023-06-20 15:45:00",
                "2023-12-31 08:00:00",
            ]),
            "value": [1, 2, 3],
        })

    def test_expands_datetime_columns(self, dt_df):
        dte = DatetimeFeatureExtractor(datetime_cols=["created_at"])
        result = dte.fit_transform(dt_df)
        assert "created_at_month" in result.columns
        assert "created_at_dayofweek" in result.columns
        assert "created_at_is_weekend" in result.columns

    def test_original_column_dropped(self, dt_df):
        dte = DatetimeFeatureExtractor(datetime_cols=["created_at"], drop_original=True)
        result = dte.fit_transform(dt_df)
        assert "created_at" not in result.columns

    def test_is_weekend_correct(self, dt_df):
        dte = DatetimeFeatureExtractor(datetime_cols=["created_at"])
        result = dte.fit_transform(dt_df)
        # 2023-01-15 is Sunday → is_weekend=1
        assert result["created_at_is_weekend"].iloc[0] == 1

    def test_month_extraction(self, dt_df):
        dte = DatetimeFeatureExtractor(datetime_cols=["created_at"])
        result = dte.fit_transform(dt_df)
        assert result["created_at_month"].tolist() == [1, 6, 12]


# ════════════════════════════════════════════════════════════════════════════
# TargetEncoder
# ════════════════════════════════════════════════════════════════════════════
class TestTargetEncoder:
    @pytest.fixture
    def cat_df(self):
        df = pd.DataFrame({"cat": ["A", "A", "B", "B", "C"] * 4})
        y = pd.Series([1, 1, 0, 0, 1] * 4, name="target")
        return df, y

    def test_encodes_categories_as_floats(self, cat_df):
        df, y = cat_df
        te = TargetEncoder(cols=["cat"])
        result = te.fit_transform(df, y)
        assert result["cat"].dtype in [float, np.float64]

    def test_unseen_category_gets_global_mean(self, cat_df):
        df, y = cat_df
        te = TargetEncoder(cols=["cat"])
        te.fit(df, y)
        new_df = pd.DataFrame({"cat": ["Z"]})
        result = te.transform(new_df)
        assert abs(result["cat"].iloc[0] - y.mean()) < 0.01

    def test_smoothing_prevents_overfitting(self, cat_df):
        """High smoothing → encoded value closer to global mean."""
        df, y = cat_df
        te_low = TargetEncoder(cols=["cat"], smoothing=0.001)
        te_high = TargetEncoder(cols=["cat"], smoothing=1000)
        te_low.fit(df, y)
        te_high.fit(df, y)
        r_low = te_low.transform(df)
        r_high = te_high.transform(df)
        global_mean = y.mean()
        assert r_high["cat"].std() < r_low["cat"].std()


# ════════════════════════════════════════════════════════════════════════════
# FeatureEngineer
# ════════════════════════════════════════════════════════════════════════════
class TestFeatureEngineer:
    def test_log_transform_adds_column(self, clf_dataset):
        X, _ = clf_dataset
        fe = FeatureEngineer(log_cols=["f0"])
        result = fe.fit_transform(X)
        assert "f0_log1p" in result.columns

    def test_interaction_pairs_added(self, clf_dataset):
        X, _ = clf_dataset
        fe = FeatureEngineer(interaction_pairs=[("f0", "f1")])
        result = fe.fit_transform(X)
        assert "f0_x_f1" in result.columns

    def test_binning_adds_bin_column(self, clf_dataset):
        X, _ = clf_dataset
        fe = FeatureEngineer(bin_cols={"f0": 5})
        result = fe.fit_transform(X)
        assert "f0_bin" in result.columns
        assert result["f0_bin"].nunique() <= 5

    def test_transform_before_fit_raises(self, clf_dataset):
        X, _ = clf_dataset
        fe = FeatureEngineer(log_cols=["f0"])
        with pytest.raises(RuntimeError, match="fit"):
            fe.transform(X)

    def test_add_lag_features(self):
        df = pd.DataFrame({"sales": [10, 20, 30, 40, 50]})
        result = FeatureEngineer.add_lag_features(df, col="sales", lags=[1, 2])
        assert "sales_lag_1" in result.columns
        assert "sales_lag_2" in result.columns
        assert np.isnan(result["sales_lag_1"].iloc[0])

    def test_add_rolling_features(self):
        df = pd.DataFrame({"sales": range(20)})
        result = FeatureEngineer.add_rolling_features(df, "sales", windows=[3], funcs=["mean"])
        assert "sales_roll3_mean" in result.columns


# ════════════════════════════════════════════════════════════════════════════
# FeatureSelector
# ════════════════════════════════════════════════════════════════════════════
class TestFeatureSelector:
    def test_reduces_feature_count(self, clf_dataset):
        X, y = clf_dataset
        fs = FeatureSelector(methods=["variance", "univariate"], min_votes=2, k_best=5)
        fs.fit(X, y)
        result = fs.transform(X)
        assert result.shape[1] <= X.shape[1]

    def test_selected_features_subset_of_input(self, clf_dataset):
        X, y = clf_dataset
        fs = FeatureSelector(methods=["variance"], min_votes=1)
        fs.fit(X, y)
        assert all(c in X.columns for c in fs.selected_features_)

    def test_transform_before_fit_raises(self, clf_dataset):
        X, _ = clf_dataset
        fs = FeatureSelector()
        with pytest.raises(RuntimeError, match="fit"):
            fs.transform(X)

    def test_votes_dataframe_populated(self, clf_dataset):
        X, y = clf_dataset
        fs = FeatureSelector(methods=["variance", "univariate"], min_votes=1)
        fs.fit(X, y)
        assert fs.votes_ is not None
        assert "total_votes" in fs.votes_.columns

    def test_get_importance_report(self, clf_dataset):
        X, y = clf_dataset
        fs = FeatureSelector(methods=["variance"], min_votes=1)
        fs.fit(X, y)
        report = fs.get_importance_report()
        assert isinstance(report, pd.DataFrame)
        assert len(report) == X.shape[1]

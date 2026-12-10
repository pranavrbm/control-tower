"""Tests for the ML training and prediction modules."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.data import FEATURE_COLUMNS, TARGET_COLUMN
from ml.predict import predict_risk
from ml.train import (
    create_preprocessor,
    detect_gpu,
    evaluate_model,
    generate_shap_summary,
    get_feature_names_after_preprocessing,
    prepare_features,
    train_isolation_forest,
    train_xgboost,
)
from schemas import RiskResult


@pytest.fixture(scope="session")
def sample_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create small synthetic dataset for testing."""
    np.random.seed(42)
    n_train, n_val, n_test = 100, 30, 30

    def create_df(n: int, start_date: str) -> pd.DataFrame:
        dates = pd.date_range(start_date, periods=n, freq="h")
        return pd.DataFrame(
            {
                "scheduled_shipping_days": np.random.randint(1, 10, n),
                "shipping_mode": np.random.choice(["Standard", "Express", "Overnight"], n),
                "market": np.random.choice(["US", "EU", "APAC"], n),
                "order_region": np.random.choice(["North", "South", "East", "West"], n),
                "order_country": np.random.choice(["USA", "Germany", "Japan"], n),
                "category": np.random.choice(["Electronics", "Mechanical", "Chemicals"], n),
                "quantity": np.random.randint(1, 100, n),
                "sales": np.random.uniform(10, 10000, n),
                "discount": np.random.uniform(0, 500, n),
                "discount_rate": np.random.uniform(0, 0.3, n),
                "order_month": dates.month,
                "order_day_of_week": dates.dayofweek,
                "order_hour": dates.hour,
                TARGET_COLUMN: np.random.randint(0, 2, n),
                "order_datetime": dates,
            }
        )

    train_df = create_df(n_train, "2020-01-01")
    val_df = create_df(n_val, "2020-02-01")
    test_df = create_df(n_test, "2020-03-01")

    return train_df, val_df, test_df


class TestCreatePreprocessor:
    """Tests for create_preprocessor function."""

    def test_preprocessor_created(self) -> None:
        """Test that preprocessor is created with correct transformers."""
        preprocessor = create_preprocessor()
        assert preprocessor is not None
        assert len(preprocessor.transformers) == 2

        # Check transformers
        names = [t[0] for t in preprocessor.transformers]
        assert "cat" in names
        assert "num" in names

    def test_preprocessor_fit_transform(self, sample_data: tuple) -> None:
        """Test that preprocessor can fit and transform data."""
        train_df, _, _ = sample_data
        preprocessor = create_preprocessor()
        X = preprocessor.fit_transform(train_df[FEATURE_COLUMNS])
        assert X.shape[0] == len(train_df)
        assert X.shape[1] > 0


class TestPrepareFeatures:
    """Tests for prepare_features function."""

    def test_prepare_features_shapes(self, sample_data: tuple) -> None:
        """Test that feature preparation returns correct shapes."""
        train_df, val_df, test_df = sample_data
        X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_features(
            train_df, val_df, test_df
        )

        assert X_train.shape[0] == len(train_df)
        assert X_val.shape[0] == len(val_df)
        assert X_test.shape[0] == len(test_df)
        assert y_train.shape[0] == len(train_df)
        assert y_val.shape[0] == len(val_df)
        assert y_test.shape[0] == len(test_df)
        assert preprocessor is not None


class TestTrainXGBoost:
    """Tests for train_xgboost function."""

    def test_train_xgboost_cpu(self, sample_data: tuple) -> None:
        """Test XGBoost training on CPU."""
        train_df, val_df, _ = sample_data
        X_train, y_train, X_val, y_val, _, _, _ = prepare_features(train_df, val_df, train_df)

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)

        assert model is not None
        assert isinstance(model, xgb.Booster)
        assert model.best_iteration is not None
        assert model.best_iteration > 0


class TestEvaluateModel:
    """Tests for evaluate_model function."""

    def test_evaluate_model_returns_metrics(self, sample_data: tuple) -> None:
        """Test that evaluate_model returns all expected metrics."""
        train_df, val_df, _ = sample_data
        X_train, y_train, X_val, y_val, _, _, _ = prepare_features(train_df, val_df, train_df)

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        metrics = evaluate_model(model, X_val, y_val, "test_")

        expected_keys = {"test_auc", "test_precision", "test_recall", "test_f1", "test_avg_precision", "test_pr_auc"}
        assert set(metrics.keys()) == expected_keys
        for v in metrics.values():
            assert 0.0 <= v <= 1.0


class TestTrainIsolationForest:
    """Tests for train_isolation_forest function."""

    def test_train_isolation_forest(self, sample_data: tuple) -> None:
        """Test IsolationForest training."""
        train_df, val_df, _ = sample_data
        X_train, _, _, _, _, _, _ = prepare_features(train_df, val_df, train_df)

        iso_forest = train_isolation_forest(X_train)

        assert iso_forest is not None
        assert isinstance(iso_forest, IsolationForest)
        # Test that it can score
        scores = iso_forest.score_samples(X_train[:5])
        assert scores.shape == (5,)


class TestGetFeatureNames:
    """Tests for get_feature_names_after_preprocessing function."""

    def test_get_feature_names(self, sample_data: tuple) -> None:
        """Test that feature names are returned correctly."""
        train_df, val_df, _ = sample_data
        _, _, _, _, _, _, preprocessor = prepare_features(train_df, val_df, train_df)

        feature_names = get_feature_names_after_preprocessing(preprocessor)

        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        assert all(isinstance(name, str) for name in feature_names)


class TestGenerateSHAPSummary:
    """Tests for generate_shap_summary function."""

    def test_generate_shap_summary(self, sample_data: tuple, tmp_path: Path) -> None:
        """Test SHAP summary plot generation."""
        train_df, val_df, _ = sample_data
        X_train, y_train, X_val, y_val, _, _, preprocessor = prepare_features(train_df, val_df, train_df)

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        feature_names = get_feature_names_after_preprocessing(preprocessor)

        output_path = tmp_path / "shap_summary.png"
        generate_shap_summary(model, X_train, feature_names, output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0


class TestDetectGPU:
    """Tests for detect_gpu function."""

    @patch("ml.train.xgb.train")
    def test_detect_gpu_false_on_error(self, mock_train: MagicMock) -> None:
        """Test GPU detection returns False when CUDA not available."""
        mock_train.side_effect = Exception("CUDA not available")

        result = detect_gpu()

        assert result is False
        mock_train.assert_called_once()


class TestPredictRisk:
    """Tests for predict_risk function."""

    @patch("ml.predict.load_raw_data")
    @patch("ml.predict.joblib.load")
    @patch("ml.predict.xgb.Booster")
    @patch("ml.predict.shap.TreeExplainer")
    def test_predict_risk_output_shape(
        self,
        mock_explainer: MagicMock,
        mock_booster: MagicMock,
        mock_joblib_load: MagicMock,
        mock_load_raw: MagicMock,
    ) -> None:
        """Test that predict_risk returns RiskResult with correct structure."""
        # Create mock data
        n_rows = 10
        dates = pd.date_range("2020-01-01", periods=n_rows, freq="h")
        mock_df = pd.DataFrame(
            {
                "scheduled_shipping_days": [4] * n_rows,
                "shipping_mode": ["Standard"] * n_rows,
                "market": ["US"] * n_rows,
                "order_region": ["North"] * n_rows,
                "order_country": ["USA"] * n_rows,
                "category": ["Electronics"] * n_rows,
                "quantity": [10] * n_rows,
                "sales": [100.0] * n_rows,
                "discount": [5.0] * n_rows,
                "discount_rate": [0.05] * n_rows,
                "order_month": [1] * n_rows,
                "order_day_of_week": [0] * n_rows,
                "order_hour": [10] * n_rows,
                TARGET_COLUMN: [0] * n_rows,
                "order_datetime": dates,
            }
        )

        # Mock the raw data loading and feature engineering pipeline
        mock_clean = mock_df.copy()
        mock_features = mock_df.copy()
        mock_load_raw.return_value = mock_df

        # Mock preprocessor
        mock_preprocessor = MagicMock()
        mock_preprocessor.transform.return_value = np.array([[1.0] * 20])
        mock_preprocessor.get_feature_names_out.return_value = [f"feat_{i}" for i in range(20)]

        # Mock booster
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0.75])

        # Mock isolation forest
        mock_iso = MagicMock()
        mock_iso.score_samples.return_value = np.array([-0.1])

        # Mock SHAP explainer
        mock_shap_explainer = MagicMock()
        mock_shap_explainer.shap_values.return_value = np.array([[0.1] * 20])

        # Set up joblib.load to return different mocks for different files
        def joblib_load_side_effect(path):
            if "preprocessor" in str(path):
                return mock_preprocessor
            elif "isolation_forest" in str(path):
                return mock_iso
            return MagicMock()

        mock_joblib_load.side_effect = joblib_load_side_effect
        mock_booster.return_value = mock_model
        mock_explainer.return_value = mock_shap_explainer

        # Also need to mock drop_leakage_columns and engineer_features
        with patch("ml.predict.drop_leakage_columns", return_value=mock_clean):
            with patch("ml.predict.engineer_features", return_value=mock_features):
                result = predict_risk(0)

        assert isinstance(result, RiskResult)
        assert result.order_id == 0
        assert 0.0 <= result.probability <= 1.0
        assert isinstance(result.anomaly_score, float)
        assert isinstance(result.top_3_shap_reasons, list)
        assert 1 <= len(result.top_3_shap_reasons) <= 3
        assert all(isinstance(r, str) for r in result.top_3_shap_reasons)


class TestIntegration:
    """Integration tests using sample data."""

    def test_full_training_pipeline(self, sample_data: tuple, tmp_path: Path) -> None:
        """Test the full training pipeline end-to-end."""
        train_df, val_df, test_df = sample_data

        # Prepare features
        X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_features(
            train_df, val_df, test_df
        )

        # Train XGBoost
        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)

        # Evaluate
        val_metrics = evaluate_model(model, X_val, y_val, "val_")
        test_metrics = evaluate_model(model, X_test, y_test, "test_")

        # Train IsolationForest
        iso_forest = train_isolation_forest(X_train)

        # Get feature names
        feature_names = get_feature_names_after_preprocessing(preprocessor)

        # Generate SHAP summary
        output_path = tmp_path / "shap_summary.png"
        generate_shap_summary(model, X_train, feature_names, output_path)

        # Verify outputs
        assert output_path.exists()
        assert model.best_iteration is not None
        assert all(0 <= v <= 1 for v in val_metrics.values())
        assert all(0 <= v <= 1 for v in test_metrics.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
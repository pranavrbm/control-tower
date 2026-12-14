"""Tests for the ML training and prediction modules."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from control_tower.ml.calibration import (
    IsotonicCalibratedModel,
    PlattCalibratedModel,
    XGBoostWrapper,
)
from control_tower.ml.data import FEATURE_COLUMNS, TARGET_COLUMN
from control_tower.ml.predict import (
    ISOLATION_FOREST_PATH,
    PREPROCESSOR_PATH,
    XGBOOST_CALIBRATED_PATH,
    predict_risk,
)
from control_tower.ml.train import (
    CalibrationPlotParams,
    calibrate_probabilities,
    create_preprocessor,
    detect_gpu,
    evaluate_model_at_threshold,
    generate_calibration_plot,
    generate_shap_summary,
    get_feature_names_after_preprocessing,
    prepare_features,
    select_optimal_threshold,
    train_isolation_forest,
    train_xgboost,
)
from control_tower.optimizer.assumptions import C_FALSE_DEFAULT
from control_tower.schemas import RiskResult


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


class TestXGBoostWrapper:
    """Tests for XGBoostWrapper class."""

    def test_wrapper_predict_proba(self, sample_data: tuple) -> None:
        """Test that wrapper returns correct probability shape."""
        train_df, val_df, _ = sample_data
        X_train, y_train, X_val, y_val, _, _, _ = prepare_features(train_df, val_df, train_df)

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        wrapper = XGBoostWrapper(model)

        proba = wrapper.predict_proba(X_val)
        assert proba.shape == (X_val.shape[0], 2)
        assert np.allclose(proba.sum(axis=1), 1.0)


class TestCalibration:
    """Tests for probability calibration."""

    def test_calibrate_probabilities_isotonic(self, sample_data: tuple) -> None:
        """Test isotonic calibration on validation split."""
        train_df, val_df, test_df = sample_data
        X_train, y_train, X_val, y_val, X_test, y_test, _ = prepare_features(
            train_df, val_df, test_df
        )

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        calibrated_model, val_metrics, test_metrics = calibrate_probabilities(
            model, X_val, y_val, X_test, y_test
        )

        # Check calibrated model is returned
        assert calibrated_model is not None
        assert hasattr(calibrated_model, "predict_proba")

        # Check metrics structure
        assert "val_brier_uncalibrated" in val_metrics
        assert "val_brier_calibrated" in val_metrics
        assert "test_brier_uncalibrated" in test_metrics
        assert "test_brier_calibrated" in test_metrics

        # Brier score should be valid
        assert 0.0 <= val_metrics["val_brier_uncalibrated"] <= 1.0
        assert 0.0 <= val_metrics["val_brier_calibrated"] <= 1.0

    def test_calibration_plot_generation(self, sample_data: tuple, tmp_path: Path) -> None:
        """Test calibration plot generation."""
        train_df, val_df, test_df = sample_data
        X_train, y_train, X_val, y_val, X_test, y_test, _ = prepare_features(
            train_df, val_df, test_df
        )

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        calibrated_model, _, _ = calibrate_probabilities(model, X_val, y_val, X_test, y_test)

        output_path = tmp_path / "calibration.png"
        generate_calibration_plot(
            CalibrationPlotParams(
                calibrated_model=calibrated_model,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                output_path=output_path,
            )
        )

        assert output_path.exists()
        assert output_path.stat().st_size > 0


class TestThresholdSelection:
    """Tests for optimal threshold selection."""

    def test_select_optimal_threshold(self, sample_data: tuple) -> None:
        """Test threshold selection by cost break-even plus capacity constraint."""
        train_df, val_df, test_df = sample_data
        X_train, y_train, X_val, y_val, X_test, y_test, _ = prepare_features(
            train_df, val_df, test_df
        )

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        calibrated_model, _, _ = calibrate_probabilities(model, X_val, y_val, X_test, y_test)

        c_miss = 2500.0
        c_false = C_FALSE_DEFAULT
        threshold, cost_curve = select_optimal_threshold(
            calibrated_model, X_val, y_val, c_miss=c_miss, c_false=c_false
        )

        # Check threshold is valid
        assert 0.0 < threshold < 1.0

        # Check cost curve structure
        assert "thresholds" in cost_curve
        assert "costs" in cost_curve
        assert "optimal_threshold" in cost_curve
        assert "c_miss" in cost_curve
        assert "c_false" in cost_curve
        assert "cost_threshold" in cost_curve
        assert "capacity_threshold" in cost_curve

        # Costs should match the explicitly supplied parameters
        assert cost_curve["c_miss"] == c_miss
        assert cost_curve["c_false"] == c_false

        # Final threshold must satisfy both the cost break-even and capacity constraints
        assert threshold == cost_curve["optimal_threshold"]
        assert threshold >= cost_curve["cost_threshold"]
        assert threshold >= cost_curve["capacity_threshold"]

    def test_capacity_threshold_advances_past_tied_probabilities(self) -> None:
        """A tied calibrated block must not exceed the planner review capacity."""
        # 65% at 0.1, 25% at 0.4, 10% at 0.9: the 80th percentile falls inside
        # the 0.4 block (flag rate 35%), so the threshold must move to 0.9.
        probabilities = np.array([0.1] * 65 + [0.4] * 25 + [0.9] * 10)
        model = MagicMock()
        model.predict_proba.return_value = np.column_stack([1.0 - probabilities, probabilities])
        y_val = np.array([0] * 65 + [1] * 25 + [1] * 10)

        threshold, cost_curve = select_optimal_threshold(
            model,
            np.zeros((100, 1)),
            y_val,
            c_miss=1000.0,
            c_false=10.0,
            review_capacity_share=0.20,
        )

        assert cost_curve["capacity_threshold"] == 0.9
        assert threshold == 0.9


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
        X_train, y_train, X_val, y_val, _, _, preprocessor = prepare_features(
            train_df, val_df, train_df
        )

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        feature_names = get_feature_names_after_preprocessing(preprocessor)

        output_path = tmp_path / "shap_summary.png"
        generate_shap_summary(model, X_train, feature_names, output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0


class TestDetectGPU:
    """Tests for detect_gpu function."""

    @patch("control_tower.ml.train.xgb.train")
    def test_detect_gpu_false_on_error(self, mock_train: MagicMock) -> None:
        """Test GPU detection returns False when CUDA not available."""
        mock_train.side_effect = Exception("CUDA not available")

        result = detect_gpu()

        assert result is False
        mock_train.assert_called_once()


class TestPredictRisk:
    """Tests for predict_risk function."""

    @patch("control_tower.ml.predict.load_raw_data")
    @patch("control_tower.ml.predict.joblib.load")
    @patch("control_tower.ml.predict.xgb.Booster")
    @patch("control_tower.ml.predict.shap.TreeExplainer")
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
                "delay_days": [0] * n_rows,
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
            elif "calibrated" in str(path):
                # Return a mock calibrated model
                mock_cal = MagicMock()
                mock_cal.predict_proba.return_value = np.array([[0.25, 0.75]])
                return mock_cal
            return MagicMock()

        mock_joblib_load.side_effect = joblib_load_side_effect
        mock_booster.return_value = mock_model
        mock_explainer.return_value = mock_shap_explainer

        # Also need to mock drop_leakage_columns, compute_delay_days, and engineer_features
        with (
            patch("control_tower.ml.predict.drop_leakage_columns", return_value=mock_clean),
            patch("control_tower.ml.predict.compute_delay_days", return_value=mock_df),
            patch("control_tower.ml.predict.engineer_features", return_value=mock_features),
        ):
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

        # Calibrate
        calibrated_model, val_cal_metrics, test_cal_metrics = calibrate_probabilities(
            model, X_val, y_val, X_test, y_test
        )

        # Select threshold
        threshold, cost_curve = select_optimal_threshold(
            calibrated_model,
            X_val,
            y_val,
            c_miss=2500.0,
            c_false=C_FALSE_DEFAULT,
        )

        # Evaluate at threshold
        val_metrics = evaluate_model_at_threshold(calibrated_model, X_val, y_val, threshold, "val_")
        test_metrics = evaluate_model_at_threshold(
            calibrated_model, X_test, y_test, threshold, "test_"
        )

        # Train IsolationForest
        train_isolation_forest(X_train)

        # Get feature names
        feature_names = get_feature_names_after_preprocessing(preprocessor)

        # Generate SHAP summary
        output_path = tmp_path / "shap_summary.png"
        generate_shap_summary(model, X_train, feature_names, output_path)

        # Verify outputs
        assert output_path.exists()
        assert model.best_iteration is not None
        assert 0.0 < threshold < 1.0
        assert "val_auc" in val_metrics
        assert "test_auc" in test_metrics


class TestCalibrationModelsPickling:
    """Tests that calibration model classes can be pickled/unpickled."""

    def test_isotonic_calibrated_model_pickling(self, sample_data: tuple) -> None:
        """Test IsotonicCalibratedModel can be pickled and unpickled."""
        train_df, val_df, _ = sample_data
        X_train, y_train, X_val, y_val, _, _, _ = prepare_features(train_df, val_df, train_df)

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        wrapper = XGBoostWrapper(model)

        iso_reg = IsotonicRegression(out_of_bounds="clip")
        proba = wrapper.predict_proba(X_val)[:, 1]
        iso_reg.fit(proba, y_val)

        calibrated_model = IsotonicCalibratedModel(wrapper, iso_reg)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            temp_path = Path(f.name)

        try:
            joblib.dump(calibrated_model, temp_path)
            loaded_model = joblib.load(temp_path)

            # Test that loaded model works
            proba = loaded_model.predict_proba(X_val[:5])
            assert proba.shape == (5, 2)
            assert np.allclose(proba.sum(axis=1), 1.0)
        finally:
            temp_path.unlink(missing_ok=True)

    def test_platt_calibrated_model_pickling(self, sample_data: tuple) -> None:
        """Test PlattCalibratedModel can be pickled and unpickled."""
        train_df, val_df, _ = sample_data
        X_train, y_train, X_val, y_val, _, _, _ = prepare_features(train_df, val_df, train_df)

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        wrapper = XGBoostWrapper(model)

        platt = LogisticRegression(solver="lbfgs", max_iter=1000)
        proba = wrapper.predict_proba(X_val)[:, 1].reshape(-1, 1)
        platt.fit(proba, y_val)

        calibrated_model = PlattCalibratedModel(wrapper, platt)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            temp_path = Path(f.name)

        try:
            joblib.dump(calibrated_model, temp_path)
            loaded_model = joblib.load(temp_path)

            # Test that loaded model works
            proba = loaded_model.predict_proba(X_val[:5])
            assert proba.shape == (5, 2)
            assert np.allclose(proba.sum(axis=1), 1.0)
        finally:
            temp_path.unlink(missing_ok=True)


class TestCalibrationModelPicklingAcrossProcesses:
    """Regression tests for pickling calibrated models across module boundaries."""

    def test_calibrated_model_pickling_across_processes(
        self, sample_data: tuple, tmp_path: Path
    ) -> None:
        """Test that a calibrated model saved in one process can be loaded in a subprocess
        that imports only ml.predict (not ml.train).

        This is a regression test for the issue where calibration model classes were defined
        in ml.train (run as __main__) and couldn't be unpickled from ml.predict.
        """
        train_df, val_df, test_df = sample_data
        X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_features(
            train_df, val_df, test_df
        )

        model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu=False)
        calibrated_model, _, _ = calibrate_probabilities(model, X_val, y_val, X_test, y_test)

        # Save all artifacts needed for prediction
        model_path = tmp_path / "calibrated_model.joblib"
        preprocessor_path = tmp_path / "preprocessor.joblib"
        iso_forest_path = tmp_path / "isolation_forest.joblib"

        joblib.dump(calibrated_model, model_path)
        joblib.dump(preprocessor, preprocessor_path)

        # Train and save a simple isolation forest
        iso_forest = train_isolation_forest(X_train)
        joblib.dump(iso_forest, iso_forest_path)

        # Run a subprocess that imports only ml.predict and ml.calibration
        # and loads the model without importing ml.train
        subprocess_code = f"""
import sys
sys.path.insert(0, r"{Path.cwd()}")
import joblib
import numpy as np
from pathlib import Path

# Import calibration classes first (so they're available for unpickling)
from control_tower.ml.calibration import IsotonicCalibratedModel, PlattCalibratedModel, XGBoostWrapper

# Load the artifacts
calibrated_model = joblib.load(r"{model_path}")
preprocessor = joblib.load(r"{preprocessor_path}")

# Transform test data
X_val_transformed = preprocessor.transform(joblib.load(r"{tmp_path}/val_features.joblib"))

# Test prediction
proba = calibrated_model.predict_proba(X_val_transformed[:5])
assert proba.shape == (5, 2)
assert np.allclose(proba.sum(axis=1), 1.0)
print("SUCCESS")
"""

        # Save validation features for the subprocess
        joblib.dump(val_df[FEATURE_COLUMNS].iloc[:10], tmp_path / "val_features.joblib")

        result = subprocess.run(
            [sys.executable, "-c", subprocess_code],
            check=False,
            capture_output=True,
            text=True,
            cwd=Path.cwd(),
        )
        assert result.returncode == 0, f"Subprocess failed: {result.stderr}\n{result.stdout}"
        assert "SUCCESS" in result.stdout

    def test_predict_risk_returns_valid_probability_with_real_artifacts(self) -> None:
        """Test that predict_risk returns a probability in [0, 1] when real artifacts exist.

        This test is skipped if the real model artifacts don't exist (e.g., in CI).
        """
        # Skip if artifacts don't exist
        if not (
            PREPROCESSOR_PATH.exists()
            and XGBOOST_CALIBRATED_PATH.exists()
            and ISOLATION_FOREST_PATH.exists()
        ):
            pytest.skip("Real model artifacts not found, skipping integration test")

        # Test with a known valid order index from the data
        # The raw data has 180519 rows, index 0 should be valid
        result = predict_risk(0)

        assert isinstance(result.probability, float)
        assert 0.0 <= result.probability <= 1.0, f"Probability {result.probability} not in [0, 1]"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

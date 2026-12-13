"""Training pipeline for late delivery risk prediction.

This module trains an XGBoost classifier with early stopping, calibrates probabilities
using isotonic regression (with Platt scaling fallback), selects optimal decision
threshold via cost minimization, logs to MLflow, trains an IsolationForest for anomaly
detection, and generates SHAP explanations.
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.data import FEATURE_COLUMNS, TARGET_COLUMN
from optimizer.assumptions import (
    C_FALSE_DEFAULT,
    REVIEW_CAPACITY_SHARE,
    compute_c_miss_from_train,
    compute_cost_based_threshold,
)

log = logging.getLogger(__name__)

# Categorical and numerical feature columns
CATEGORICAL_FEATURES: Final[list[str]] = [
    "shipping_mode",
    "market",
    "order_region",
    "order_country",
    "category",
]

NUMERICAL_FEATURES: Final[list[str]] = [
    "scheduled_shipping_days",
    "quantity",
    "sales",
    "discount",
    "discount_rate",
    "order_month",
    "order_day_of_week",
    "order_hour",
]

# MLflow experiment name
MLFLOW_EXPERIMENT_NAME: Final[str] = "late-delivery-risk"

# Model artifact paths
MODEL_DIR: Final[Path] = Path("models")
PREPROCESSOR_PATH: Final[Path] = MODEL_DIR / "preprocessor.joblib"
XGBOOST_MODEL_PATH: Final[Path] = MODEL_DIR / "xgboost_model.json"
XGBOOST_CALIBRATED_PATH: Final[Path] = MODEL_DIR / "xgboost_calibrated.joblib"
ISOLATION_FOREST_PATH: Final[Path] = MODEL_DIR / "isolation_forest.joblib"
SHAP_SUMMARY_PATH: Final[Path] = Path("reports") / "shap_summary.png"
CALIBRATION_PLOT_PATH: Final[Path] = Path("reports") / "calibration.png"
COST_CURVE_PLOT_PATH: Final[Path] = Path("reports") / "cost_curve.png"
METRICS_JSON_PATH: Final[Path] = MODEL_DIR / "metrics.json"

# Model version - increment when model format changes
MODEL_VERSION: Final[str] = "2.0.0"


@dataclass(frozen=True)
class CalibrationPlotParams:
    """Parameters for generating calibration plot."""

    calibrated_model: Any
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    output_path: Path


@dataclass(frozen=True)
class CostCurvePlotParams:
    """Parameters for generating cost curve plot."""

    cost_curve_data: dict[str, Any]
    output_path: Path


@dataclass(frozen=True)
class SaveArtifactsParams:
    """Parameters for saving model artifacts."""

    preprocessor: ColumnTransformer
    xgboost_model: xgb.Booster
    calibrated_model: Any
    iso_forest: IsolationForest
    optimal_threshold: float
    val_calibration_metrics: dict[str, float]
    test_calibration_metrics: dict[str, float]
    val_metrics_at_thresh: dict[str, float]
    test_metrics_at_thresh: dict[str, float]
    cost_curve_data: dict[str, Any]


@dataclass(frozen=True)
class LogToMLflowParams:
    """Parameters for logging to MLflow."""

    params: dict[str, Any]
    val_calibration_metrics: dict[str, float]
    test_calibration_metrics: dict[str, float]
    val_metrics_at_thresh: dict[str, float]
    test_metrics_at_thresh: dict[str, float]
    cost_curve_data: dict[str, Any]
    preprocessor: ColumnTransformer
    xgboost_model: xgb.Booster
    calibrated_model: Any
    iso_forest: IsolationForest
    feature_names: list[str]


def detect_gpu() -> bool:
    """Detect if CUDA GPU is available for XGBoost.

    Returns:
        True if CUDA GPU is available, False otherwise.
    """
    try:
        # Try to create a DMatrix with GPU - if it fails, no GPU
        dtrain = xgb.DMatrix(np.array([[1.0, 2.0]]), label=np.array([1]))
        xgb.train(
            {"tree_method": "hist", "device": "cuda"},
            dtrain,
            num_boost_round=1,
        )
    except Exception as e:
        log.info("CUDA GPU not available for XGBoost: %s", e)
        return False
    else:
        log.info("CUDA GPU detected for XGBoost")
        return True


def create_preprocessor() -> ColumnTransformer:
    """Create the preprocessing pipeline for features.

    Returns:
        ColumnTransformer with OneHotEncoder for categorical and StandardScaler for numerical.
    """
    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
            ),
        ]
    )

    numerical_transformer = Pipeline(steps=[("scaler", StandardScaler())])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("num", numerical_transformer, NUMERICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, and test data from parquet files.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    data_dir = Path("data/processed")

    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    log.info("Loaded train: %s, val: %s, test: %s", train_df.shape, val_df.shape, test_df.shape)
    return train_df, val_df, test_df


def prepare_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer
]:
    """Prepare features and targets for training.

    Args:
        train_df: Training DataFrame.
        val_df: Validation DataFrame.
        test_df: Test DataFrame.

    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test, preprocessor).
    """
    preprocessor = create_preprocessor()

    # Fit on training data only
    X_train = preprocessor.fit_transform(train_df[FEATURE_COLUMNS])
    y_train = train_df[TARGET_COLUMN].values

    X_val = preprocessor.transform(val_df[FEATURE_COLUMNS])
    y_val = val_df[TARGET_COLUMN].values

    X_test = preprocessor.transform(test_df[FEATURE_COLUMNS])
    y_test = test_df[TARGET_COLUMN].values

    log.info(
        "Feature shapes - train: %s, val: %s, test: %s",
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )

    return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor


def train_xgboost(  # noqa: N803 - ML convention uses X_train, X_val
    X_train: np.ndarray,  # noqa: N803
    y_train: np.ndarray,
    X_val: np.ndarray,  # noqa: N803
    y_val: np.ndarray,
    use_gpu: bool,
) -> xgb.Booster:
    """Train XGBoost classifier with early stopping.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        use_gpu: Whether to use GPU acceleration.

    Returns:
        Trained XGBoost Booster model.
    """
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        "objective": "binary:logistic",
        "eval_metric": ["auc", "logloss"],
        "tree_method": "hist",
        "device": "cuda" if use_gpu else "cpu",
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "nthread": -1,
    }

    # Early stopping
    evals = [(dtrain, "train"), (dval, "val")]
    evals_result: dict[str, Any] = {}

    log.info("Training XGBoost with params: %s", params)
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=500,
        evals=evals,
        early_stopping_rounds=50,
        evals_result=evals_result,
        verbose_eval=50,
    )

    log.info("Best iteration: %d", model.best_iteration)
    log.info("Best validation AUC: %.4f", evals_result["val"]["auc"][model.best_iteration])

    return model


class _XGBoostWrapper:
    """Wrapper to make XGBoost Booster compatible with sklearn's CalibratedClassifierCV."""

    def __init__(self, booster: xgb.Booster) -> None:
        self.booster = booster

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: N803 - ML convention
        """Predict class probabilities.

        Args:
            X: Feature matrix.

        Returns:
            Array of shape (n_samples, 2) with probabilities for class 0 and 1.
        """
        dmatrix = xgb.DMatrix(X)
        proba_pos = self.booster.predict(dmatrix)
        proba_neg = 1.0 - proba_pos
        return np.column_stack([proba_neg, proba_pos])

    def fit(self, _X: np.ndarray, _y: np.ndarray) -> _XGBoostWrapper:  # noqa: N803 - ML convention
        """No-op fit method (already trained)."""
        return self


class _IsotonicCalibratedModel:
    """Isotonic regression calibrated model wrapper (module-level for pickling)."""

    def __init__(self, base_wrapper: _XGBoostWrapper, iso_reg: Any) -> None:
        self.base_wrapper = base_wrapper
        self.iso_reg = iso_reg

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        proba = self.base_wrapper.predict_proba(X)[:, 1]
        cal_proba = self.iso_reg.predict(proba)
        return np.column_stack([1.0 - cal_proba, cal_proba])


class _PlattCalibratedModel:
    """Platt scaling (logistic regression) calibrated model wrapper (module-level for pickling)."""

    def __init__(self, base_wrapper: _XGBoostWrapper, platt: Any) -> None:
        self.base_wrapper = base_wrapper
        self.platt = platt

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        proba = self.base_wrapper.predict_proba(X)[:, 1].reshape(-1, 1)
        cal_proba = self.platt.predict_proba(proba)[:, 1]
        return np.column_stack([1.0 - cal_proba, cal_proba])


def calibrate_probabilities(
    xgboost_model: xgb.Booster,
    X_val: np.ndarray,  # noqa: N803
    y_val: np.ndarray,
    X_test: np.ndarray,  # noqa: N803
    y_test: np.ndarray,
) -> tuple[Any, dict[str, float], dict[str, float]]:
    """Calibrate XGBoost probabilities using isotonic regression (Platt scaling fallback).

    Fits calibrator on VALIDATION split only. Reports Brier score and log loss
    before and after calibration on both validation and test splits.

    Args:
        xgboost_model: Trained XGBoost Booster model.
        X_val: Validation features.
        y_val: Validation labels.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        Tuple of (calibrated_model, val_calibration_metrics, test_calibration_metrics).
    """
    log.info("Calibrating probabilities on validation split...")

    # Wrap XGBoost model for sklearn compatibility
    xgb_wrapper = _XGBoostWrapper(xgboost_model)

    # Get uncalibrated probabilities on validation
    val_proba_uncal = xgb_wrapper.predict_proba(X_val)[:, 1]
    test_proba_uncal = xgb_wrapper.predict_proba(X_test)[:, 1]

    # Uncalibrated metrics
    val_brier_uncal = brier_score_loss(y_val, val_proba_uncal)
    val_logloss_uncal = log_loss(y_val, val_proba_uncal)
    test_brier_uncal = brier_score_loss(y_test, test_proba_uncal)
    test_logloss_uncal = log_loss(y_test, test_proba_uncal)

    log.info(
        "Uncalibrated Validation - Brier: %.4f, LogLoss: %.4f", val_brier_uncal, val_logloss_uncal
    )
    log.info("Uncalibrated Test - Brier: %.4f, LogLoss: %.4f", test_brier_uncal, test_logloss_uncal)

    # Try isotonic regression first using IsotonicRegression directly
    calibrated_model: Any = None
    calibration_method = "isotonic"

    try:
        # Fit isotonic regression on validation probabilities
        iso_reg = IsotonicRegression(out_of_bounds="clip")
        iso_reg.fit(val_proba_uncal, y_val)

        calibrated_model = _IsotonicCalibratedModel(xgb_wrapper, iso_reg)
        log.info("Isotonic calibration successful")
    except Exception as e:
        log.warning("Isotonic calibration failed (%s), falling back to Platt scaling (sigmoid)", e)
        calibration_method = "sigmoid"
        try:
            # Fit Platt scaling (logistic regression) on validation probabilities
            val_proba_2d = val_proba_uncal.reshape(-1, 1)

            platt = LogisticRegression(solver="lbfgs", max_iter=1000)
            platt.fit(val_proba_2d, y_val)

            calibrated_model = _PlattCalibratedModel(xgb_wrapper, platt)
            log.info("Platt scaling (sigmoid) calibration successful")
        except Exception:
            log.exception("Both calibration methods failed")
            # Return uncalibrated wrapper as fallback
            calibrated_model = xgb_wrapper
            calibration_method = "none"

    # Get calibrated probabilities
    if calibration_method != "none":
        val_proba_cal = calibrated_model.predict_proba(X_val)[:, 1]
        test_proba_cal = calibrated_model.predict_proba(X_test)[:, 1]
    else:
        val_proba_cal = val_proba_uncal
        test_proba_cal = test_proba_uncal

    # Calibrated metrics
    val_brier_cal = brier_score_loss(y_val, val_proba_cal)
    val_logloss_cal = log_loss(y_val, val_proba_cal)
    test_brier_cal = brier_score_loss(y_test, test_proba_cal)
    test_logloss_cal = log_loss(y_test, test_proba_cal)

    log.info("Calibrated Validation - Brier: %.4f, LogLoss: %.4f", val_brier_cal, val_logloss_cal)
    log.info("Calibrated Test - Brier: %.4f, LogLoss: %.4f", test_brier_cal, test_logloss_cal)

    val_calibration_metrics = {
        "val_brier_uncalibrated": val_brier_uncal,
        "val_logloss_uncalibrated": val_logloss_uncal,
        "val_brier_calibrated": val_brier_cal,
        "val_logloss_calibrated": val_logloss_cal,
        "val_brier_improvement": val_brier_uncal - val_brier_cal,
        "val_logloss_improvement": val_logloss_uncal - val_logloss_cal,
    }

    test_calibration_metrics = {
        "test_brier_uncalibrated": test_brier_uncal,
        "test_logloss_uncalibrated": test_logloss_uncal,
        "test_brier_calibrated": test_brier_cal,
        "test_logloss_calibrated": test_logloss_cal,
        "test_brier_improvement": test_brier_uncal - test_brier_cal,
        "test_logloss_improvement": test_logloss_uncal - test_logloss_cal,
    }

    return calibrated_model, val_calibration_metrics, test_calibration_metrics


def generate_calibration_plot(params: CalibrationPlotParams) -> None:
    """Generate and save reliability diagram (calibration plot)."""
    try:
        # Get probabilities
        val_proba = params.calibrated_model.predict_proba(params.X_val)[:, 1]
        test_proba = params.calibrated_model.predict_proba(params.X_test)[:, 1]

        # Compute calibration curves
        val_fraction_pos, val_mean_pred = calibration_curve(
            params.y_val, val_proba, n_bins=10, strategy="uniform"
        )
        test_fraction_pos, test_mean_pred = calibration_curve(
            params.y_test, test_proba, n_bins=10, strategy="uniform"
        )

        # Create plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Validation calibration curve
        ax1.plot(
            val_mean_pred, val_fraction_pos, "o-", label="Validation (calibrated)", color="blue"
        )
        ax1.plot([0, 1], [0, 1], "k--", label="Perfect calibration", alpha=0.5)
        ax1.set_xlabel("Mean Predicted Probability")
        ax1.set_ylabel("Fraction of Positives")
        ax1.set_title("Reliability Diagram - Validation")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Test calibration curve
        ax2.plot(test_mean_pred, test_fraction_pos, "o-", label="Test (calibrated)", color="green")
        ax2.plot([0, 1], [0, 1], "k--", label="Perfect calibration", alpha=0.5)
        ax2.set_xlabel("Mean Predicted Probability")
        ax2.set_ylabel("Fraction of Positives")
        ax2.set_title("Reliability Diagram - Test")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        params.output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(params.output_path, dpi=150, bbox_inches="tight")
        plt.close()

        log.info("Saved calibration plot to %s", params.output_path)
    except Exception as e:
        log.warning("Failed to generate calibration plot: %s", e)
        params.output_path.parent.mkdir(parents=True, exist_ok=True)
        params.output_path.write_text(f"Calibration plot generation failed: {e}")


def generate_cost_curve_plot(params: CostCurvePlotParams) -> None:
    """Generate and save a cost-curve plot showing expected cost and flag rate.

    Args:
        params: CostCurvePlotParams with cost_curve_data and output_path.
    """
    try:
        data = params.cost_curve_data
        thresholds = data["thresholds"]
        costs = data["costs"]
        flag_rates = data["flag_rates"]
        optimal_threshold = data["optimal_threshold"]
        min_cost_threshold = data["min_cost_threshold"]
        cost_threshold = data["cost_threshold"]
        capacity_threshold = data["capacity_threshold"]
        capacity_target = 1.0 - data["review_capacity_share"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Cost vs threshold
        ax1.plot(thresholds, costs, "b-", label="Expected cost (C_miss*FN + C_false*FP)")
        ax1.axvline(
            optimal_threshold,
            color="red",
            linestyle="--",
            label=f"Final ({optimal_threshold:.3f})",
        )
        ax1.axvline(
            min_cost_threshold,
            color="orange",
            linestyle=":",
            label=f"Cost-curve minimum ({min_cost_threshold:.3f})",
        )
        ax1.axvline(
            cost_threshold,
            color="green",
            linestyle="-.",
            label=f"Cost break-even ({cost_threshold:.3f})",
        )
        ax1.axvline(
            capacity_threshold,
            color="purple",
            linestyle="-.",
            label=f"Capacity quantile ({capacity_threshold:.3f})",
        )
        ax1.set_xlabel("Decision Threshold")
        ax1.set_ylabel("Expected Cost (USD)")
        ax1.set_title("Cost Curve")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Flag rate vs threshold
        ax2.plot(thresholds, flag_rates, "g-", label="Flag rate")
        ax2.axvline(
            optimal_threshold,
            color="red",
            linestyle="--",
            label=f"Final ({optimal_threshold:.3f})",
        )
        ax2.axvline(
            capacity_threshold,
            color="purple",
            linestyle="-.",
            label=f"Capacity quantile ({capacity_threshold:.3f})",
        )
        ax2.axhline(
            capacity_target,
            color="gray",
            linestyle=":",
            label=f"Capacity target ({capacity_target * 100:.0f}%)",
        )
        ax2.set_xlabel("Decision Threshold")
        ax2.set_ylabel("Flag Rate")
        ax2.set_title("Flag Rate vs Threshold")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        params.output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(params.output_path, dpi=150, bbox_inches="tight")
        plt.close()

        log.info("Saved cost curve plot to %s", params.output_path)
    except Exception as e:
        log.warning("Failed to generate cost curve plot: %s", e)
        params.output_path.parent.mkdir(parents=True, exist_ok=True)
        params.output_path.write_text(f"Cost curve plot generation failed: {e}")


def _capacity_adjusted_threshold(
    probabilities: np.ndarray,
    review_capacity_share: float,
) -> tuple[float, float]:
    """Return a quantile threshold that respects the review-capacity flag rate.

    Calibrated probabilities are often tied (isotonic regression produces long
    constant blocks), so a raw quantile can fall inside a block and flag more
    orders than planners can review. This advances to the next distinct
    probability until the validation flag rate is at or below the capacity share.

    Args:
        probabilities: Calibrated validation probabilities.
        review_capacity_share: Share of orders planners can review, in (0, 1).

    Returns:
        Tuple of (capacity_threshold, capacity_quantile).
    """
    capacity_quantile = 1.0 - review_capacity_share
    raw_threshold = float(np.quantile(probabilities, capacity_quantile))
    unique_probas = np.unique(probabilities)
    position = int(np.searchsorted(unique_probas, raw_threshold, side="left"))

    while position < len(unique_probas):
        threshold = float(unique_probas[position])
        if float(np.mean(probabilities >= threshold)) <= review_capacity_share:
            return threshold, capacity_quantile
        position += 1

    # Every observed probability exceeds the cap; fall back to a threshold just
    # below 1.0 so the decision remains a valid probability threshold.
    return float(np.nextafter(1.0, 0.0)), capacity_quantile


def select_optimal_threshold(  # noqa: PLR0913 - explicit cost parameters are part of the API
    calibrated_model: Any,
    X_val: np.ndarray,  # noqa: N803
    y_val: np.ndarray,
    *,
    c_miss: float | None = None,
    c_false: float = C_FALSE_DEFAULT,
    review_capacity_share: float = REVIEW_CAPACITY_SHARE,
) -> tuple[float, dict[str, Any]]:
    """Select a decision threshold from cost break-even and review capacity.

    The final threshold is the maximum of:
    1. Cost-based break-even threshold: C_false / (C_false + C_miss)
    2. Capacity-based threshold: (1 - REVIEW_CAPACITY_SHARE) quantile of calibrated
       validation probabilities

    C_miss is derived from the TRAIN split as
    penalty_rate * avg_expected_delay_days * avg_order_value unless provided.
    C_false defaults to 10 USD (illustrative assumption, no source).

    Args:
        calibrated_model: Calibrated model with predict_proba method.
        X_val: Validation features.
        y_val: Validation labels.
        c_miss: Cost of a false negative. If None, derived from the TRAIN split.
        c_false: Cost of a false positive (unnecessary investigation).
        review_capacity_share: Share of orders planners can review, in (0, 1).

    Returns:
        Tuple of (optimal_threshold, cost_curve_data).

    Raises:
        ValueError: If review_capacity_share is outside (0, 1).
    """
    if not 0.0 < review_capacity_share < 1.0:
        raise ValueError(f"review_capacity_share must be in (0, 1), got {review_capacity_share}")

    resolved_c_miss = compute_c_miss_from_train() if c_miss is None else c_miss

    # Cost-based break-even threshold
    cost_threshold = compute_cost_based_threshold(resolved_c_miss, c_false)

    # Calibrated validation probabilities
    val_proba = calibrated_model.predict_proba(X_val)[:, 1]

    # Capacity-based threshold: (1 - REVIEW_CAPACITY_SHARE) quantile, advanced
    # past tied calibrated probabilities so the flag rate honors the cap.
    capacity_threshold, capacity_quantile = _capacity_adjusted_threshold(
        val_proba, review_capacity_share
    )

    # Final threshold is the higher (more conservative) of the two
    optimal_threshold = max(cost_threshold, capacity_threshold)

    log.info(
        "Threshold selection: cost_break_even=%.4f, capacity=%.4f (quantile=%.2f), final=%.4f",
        cost_threshold,
        capacity_threshold,
        capacity_quantile,
        optimal_threshold,
    )

    # Evaluate cost across threshold grid for the cost curve (diagnostic)
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = []
    fns = []
    fps = []
    flag_rates = []

    for thresh in thresholds:
        y_pred = (val_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
        cost = resolved_c_miss * fn + c_false * fp
        costs.append(cost)
        fns.append(fn)
        fps.append(fp)
        flag_rates.append(float(np.mean(y_pred)))

    # Find threshold minimizing cost on the grid (for reference only)
    min_cost_idx = np.argmin(costs)
    min_cost_threshold = float(thresholds[min_cost_idx])
    min_cost = costs[min_cost_idx]
    min_fn = fns[min_cost_idx]
    min_fp = fps[min_cost_idx]

    log.info(
        "Cost-curve minimum: threshold=%.3f (cost=%.2f, FN=%d, FP=%d)",
        min_cost_threshold,
        min_cost,
        min_fn,
        min_fp,
    )

    cost_curve_data = {
        "thresholds": thresholds.tolist(),
        "costs": costs,
        "false_negatives": fns,
        "false_positives": fps,
        "flag_rates": flag_rates,
        "optimal_threshold": optimal_threshold,
        "min_cost_threshold": min_cost_threshold,
        "min_cost": float(min_cost),
        "min_fn": int(min_fn),
        "min_fp": int(min_fp),
        "cost_threshold": cost_threshold,
        "capacity_threshold": capacity_threshold,
        "capacity_quantile": capacity_quantile,
        "review_capacity_share": review_capacity_share,
        "c_miss": resolved_c_miss,
        "c_false": c_false,
    }

    return optimal_threshold, cost_curve_data


def evaluate_model_at_threshold(  # noqa: N803 - ML convention uses X
    calibrated_model: Any,
    X: np.ndarray,  # noqa: N803
    y: np.ndarray,
    threshold: float,
    prefix: str = "",
) -> dict[str, float]:
    """Evaluate calibrated model at a specific threshold.

    Args:
        calibrated_model: Calibrated model with predict_proba method.
        X: Features.
        y: True labels.
        threshold: Decision threshold.
        prefix: Prefix for metric names.

    Returns:
        Dictionary of metrics.
    """
    proba = calibrated_model.predict_proba(X)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    metrics = {
        f"{prefix}auc": roc_auc_score(y, proba),
        f"{prefix}precision": precision_score(y, y_pred, zero_division=0),
        f"{prefix}recall": recall_score(y, y_pred, zero_division=0),
        f"{prefix}f1": f1_score(y, y_pred, zero_division=0),
        f"{prefix}avg_precision": average_precision_score(y, proba),
        f"{prefix}threshold": threshold,
    }

    # PR-AUC
    precision, recall, _ = precision_recall_curve(y, proba)
    metrics[f"{prefix}pr_auc"] = auc(recall, precision)

    # Share of orders flagged
    metrics[f"{prefix}flag_rate"] = float(np.mean(y_pred))

    log.info(
        "%s Metrics at threshold %.3f: %s",
        prefix.upper(),
        threshold,
        {k: f"{v:.4f}" for k, v in metrics.items()},
    )
    return metrics


def train_isolation_forest(X_train: np.ndarray) -> IsolationForest:  # noqa: N803 - ML convention
    """Train IsolationForest anomaly detector on training features.

    Args:
        X_train: Training features (already preprocessed).

    Returns:
        Trained IsolationForest model.
    """
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train)
    log.info("Trained IsolationForest on %d samples", X_train.shape[0])
    return iso_forest


def generate_shap_summary(  # noqa: N803 - ML convention uses X_train
    model: xgb.Booster,
    X_train: np.ndarray,  # noqa: N803
    feature_names: list[str],
    output_path: Path,
) -> None:
    """Generate and save SHAP summary plot.

    Args:
        model: Trained XGBoost model.
        X_train: Training features (preprocessed).
        feature_names: List of feature names after preprocessing.
        output_path: Path to save the plot.
    """
    try:
        # Sample data for SHAP (use subset for speed)
        sample_size = min(1000, X_train.shape[0])
        indices = np.random.default_rng(42).choice(X_train.shape[0], sample_size, replace=False)
        X_sample = X_train[indices]

        # Create SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # Create summary plot
        output_path.parent.mkdir(parents=True, exist_ok=True)

        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=feature_names,
            plot_type="bar",
            show=False,
        )

        import matplotlib.pyplot as plt  # noqa: PLC0415 - optional dependency for plotting

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info("Saved SHAP summary plot to %s", output_path)
    except ImportError as e:
        if "_cext" in str(e) or "DLL load failed" in str(e):
            log.warning(
                "SHAP C extension not available (Windows App Control), skipping SHAP summary plot: %s",
                e,
            )
            # Create a placeholder file so MLflow logging doesn't fail
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                "SHAP summary plot skipped - C extension not available on Windows"
            )
        else:
            raise
    except Exception as e:
        log.warning("Failed to generate SHAP summary plot: %s", e)
        # Create a placeholder file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(f"SHAP summary plot generation failed: {e}")


def get_feature_names_after_preprocessing(preprocessor: ColumnTransformer) -> list[str]:
    """Get feature names after preprocessing.

    Args:
        preprocessor: Fitted ColumnTransformer.

    Returns:
        List of feature names.
    """
    # Get feature names from the column transformer
    feature_names = preprocessor.get_feature_names_out()
    return list(feature_names)


def save_artifacts(params: SaveArtifactsParams) -> None:
    """Save model artifacts and metrics to disk.

    Args:
        preprocessor: Fitted preprocessor.
        xgboost_model: Trained XGBoost Booster model.
        calibrated_model: Calibrated model.
        iso_forest: Trained IsolationForest model.
        optimal_threshold: Selected optimal threshold.
        val_calibration_metrics: Calibration metrics on validation.
        test_calibration_metrics: Calibration metrics on test.
        val_metrics_at_thresh: Validation metrics at optimal threshold.
        test_metrics_at_thresh: Test metrics at optimal threshold.
        cost_curve_data: Cost curve data from threshold selection.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(params.preprocessor, PREPROCESSOR_PATH)
    params.xgboost_model.save_model(str(XGBOOST_MODEL_PATH))
    joblib.dump(params.calibrated_model, XGBOOST_CALIBRATED_PATH)
    joblib.dump(params.iso_forest, ISOLATION_FOREST_PATH)

    log.info("Saved preprocessor to %s", PREPROCESSOR_PATH)
    log.info("Saved XGBoost model to %s", XGBOOST_MODEL_PATH)
    log.info("Saved calibrated model to %s", XGBOOST_CALIBRATED_PATH)
    log.info("Saved IsolationForest to %s", ISOLATION_FOREST_PATH)

    # Extract cost parameters from cost_curve_data
    cost_data = params.cost_curve_data

    # Save metrics.json with threshold and version
    metrics_data = {
        "model_version": MODEL_VERSION,
        "optimal_threshold": params.optimal_threshold,
        "cost_based_threshold": cost_data["cost_threshold"],
        "capacity_threshold": cost_data["capacity_threshold"],
        "review_capacity_share": cost_data["review_capacity_share"],
        "c_miss": cost_data["c_miss"],
        "c_false": cost_data["c_false"],
        "val_flag_rate": params.val_metrics_at_thresh["val_flag_rate"],
        "val_precision": params.val_metrics_at_thresh["val_precision"],
        "val_recall": params.val_metrics_at_thresh["val_recall"],
        "val_f1": params.val_metrics_at_thresh["val_f1"],
        "test_flag_rate": params.test_metrics_at_thresh["test_flag_rate"],
        "test_precision": params.test_metrics_at_thresh["test_precision"],
        "test_recall": params.test_metrics_at_thresh["test_recall"],
        "test_f1": params.test_metrics_at_thresh["test_f1"],
        "val_calibration": params.val_calibration_metrics,
        "test_calibration": params.test_calibration_metrics,
        "val_metrics_at_threshold": params.val_metrics_at_thresh,
        "test_metrics_at_threshold": params.test_metrics_at_thresh,
        "cost_curve": params.cost_curve_data,
    }

    METRICS_JSON_PATH.write_text(json.dumps(metrics_data, indent=2, default=str))
    log.info("Saved metrics to %s", METRICS_JSON_PATH)


def log_to_mlflow(params: LogToMLflowParams) -> None:
    """Log parameters, metrics, and models to MLflow."""
    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

        with mlflow.start_run() as run:
            # Log parameters
            mlflow.log_params(params.params)
            mlflow.log_param("model_version", MODEL_VERSION)
            mlflow.log_param("c_miss", params.cost_curve_data["c_miss"])
            mlflow.log_param("c_false", params.cost_curve_data["c_false"])
            mlflow.log_param("cost_based_threshold", params.cost_curve_data["cost_threshold"])
            mlflow.log_param("capacity_threshold", params.cost_curve_data["capacity_threshold"])
            mlflow.log_param(
                "review_capacity_share", params.cost_curve_data["review_capacity_share"]
            )
            mlflow.log_param("optimal_threshold", params.cost_curve_data["optimal_threshold"])

            # Log calibration metrics
            mlflow.log_metrics(params.val_calibration_metrics)
            mlflow.log_metrics(params.test_calibration_metrics)

            # Log metrics at optimal threshold
            mlflow.log_metrics(params.val_metrics_at_thresh)
            mlflow.log_metrics(params.test_metrics_at_thresh)

            # Log cost curve as JSON artifact
            cost_curve_path = Path("cost_curve.json")
            cost_curve_path.write_text(json.dumps(params.cost_curve_data, indent=2, default=str))
            mlflow.log_artifact(str(cost_curve_path))

            # Log preprocessor
            mlflow.sklearn.log_model(params.preprocessor, "preprocessor")

            # Log XGBoost model
            mlflow.xgboost.log_model(params.xgboost_model, "xgboost_model")

            # Log calibrated model
            mlflow.sklearn.log_model(params.calibrated_model, "xgboost_calibrated")

            # Log IsolationForest
            mlflow.sklearn.log_model(params.iso_forest, "isolation_forest")

            # Log feature names as artifact
            feature_names_path = Path("feature_names.json")
            feature_names_path.write_text(json.dumps(params.feature_names))
            mlflow.log_artifact(str(feature_names_path))

            # Log SHAP summary plot
            if SHAP_SUMMARY_PATH.exists():
                mlflow.log_artifact(str(SHAP_SUMMARY_PATH))

            # Log calibration plot
            if CALIBRATION_PLOT_PATH.exists():
                mlflow.log_artifact(str(CALIBRATION_PLOT_PATH))

            log.info("Logged to MLflow run: %s", run.info.run_id)
    except (ImportError, Exception) as e:
        if "_row_cy" in str(e) or "_cext" in str(e) or "DLL load failed" in str(e):
            log.warning(
                "MLflow/SQLAlchemy C extension not available (Windows App Control), skipping MLflow logging: %s",
                e,
            )
        else:
            log.warning("Failed to log to MLflow: %s", e)


def train_pipeline() -> dict[str, Any]:
    """Run the complete training pipeline.

    Returns:
        Dictionary with training results and metrics.
    """
    log.info("Starting training pipeline")

    # Detect GPU
    use_gpu = detect_gpu()

    # Load data
    train_df, val_df, test_df = load_data()

    # Prepare features
    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = prepare_features(
        train_df, val_df, test_df
    )

    # Train XGBoost
    xgboost_model = train_xgboost(X_train, y_train, X_val, y_val, use_gpu)

    # Calibrate probabilities on validation split
    calibrated_model, val_calibration_metrics, test_calibration_metrics = calibrate_probabilities(
        xgboost_model, X_val, y_val, X_test, y_test
    )

    # Generate calibration plot
    generate_calibration_plot(
        CalibrationPlotParams(
            calibrated_model=calibrated_model,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            output_path=CALIBRATION_PLOT_PATH,
        )
    )

    # Derive cost assumptions (single source of truth) and report the break-even probability
    derived_c_miss = compute_c_miss_from_train()
    break_even_probability = compute_cost_based_threshold(derived_c_miss, C_FALSE_DEFAULT)
    log.info(
        "Cost assumptions: c_miss=$%.2f, c_false=$%.2f, break-even=%.4f, capacity share=%.2f",
        derived_c_miss,
        C_FALSE_DEFAULT,
        break_even_probability,
        REVIEW_CAPACITY_SHARE,
    )

    # Select decision threshold: max(cost break-even, review-capacity quantile)
    optimal_threshold, cost_curve_data = select_optimal_threshold(
        calibrated_model,
        X_val,
        y_val,
        c_miss=derived_c_miss,
        c_false=C_FALSE_DEFAULT,
        review_capacity_share=REVIEW_CAPACITY_SHARE,
    )

    # Generate cost-curve plot
    generate_cost_curve_plot(
        CostCurvePlotParams(
            cost_curve_data=cost_curve_data,
            output_path=COST_CURVE_PLOT_PATH,
        )
    )

    # Evaluate at optimal threshold
    val_metrics_at_thresh = evaluate_model_at_threshold(
        calibrated_model, X_val, y_val, optimal_threshold, "val_"
    )
    test_metrics_at_thresh = evaluate_model_at_threshold(
        calibrated_model, X_test, y_test, optimal_threshold, "test_"
    )

    # Train IsolationForest
    iso_forest = train_isolation_forest(X_train)

    # Get feature names for SHAP
    feature_names = get_feature_names_after_preprocessing(preprocessor)

    # Generate SHAP summary plot (using original XGBoost model for SHAP)
    generate_shap_summary(xgboost_model, X_train, feature_names, SHAP_SUMMARY_PATH)

    # Save artifacts
    save_artifacts(
        SaveArtifactsParams(
            preprocessor=preprocessor,
            xgboost_model=xgboost_model,
            calibrated_model=calibrated_model,
            iso_forest=iso_forest,
            optimal_threshold=optimal_threshold,
            val_calibration_metrics=val_calibration_metrics,
            test_calibration_metrics=test_calibration_metrics,
            val_metrics_at_thresh=val_metrics_at_thresh,
            test_metrics_at_thresh=test_metrics_at_thresh,
            cost_curve_data=cost_curve_data,
        )
    )

    # Prepare params for MLflow
    params = {
        "tree_method": "hist",
        "device": "cuda" if use_gpu else "cpu",
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_estimators_isolation_forest": 100,
        "contamination_isolation_forest": "auto",
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "n_features": X_train.shape[1],
    }

    # Log to MLflow
    log_to_mlflow(
        LogToMLflowParams(
            params=params,
            val_calibration_metrics=val_calibration_metrics,
            test_calibration_metrics=test_calibration_metrics,
            val_metrics_at_thresh=val_metrics_at_thresh,
            test_metrics_at_thresh=test_metrics_at_thresh,
            cost_curve_data=cost_curve_data,
            preprocessor=preprocessor,
            xgboost_model=xgboost_model,
            calibrated_model=calibrated_model,
            iso_forest=iso_forest,
            feature_names=feature_names,
        )
    )

    log.info("Training pipeline completed successfully")
    return {
        "val_calibration_metrics": val_calibration_metrics,
        "test_calibration_metrics": test_calibration_metrics,
        "val_metrics_at_threshold": val_metrics_at_thresh,
        "test_metrics_at_threshold": test_metrics_at_thresh,
        "optimal_threshold": optimal_threshold,
        "cost_based_threshold": cost_curve_data["cost_threshold"],
        "capacity_threshold": cost_curve_data["capacity_threshold"],
        "review_capacity_share": cost_curve_data["review_capacity_share"],
        "break_even_probability": break_even_probability,
        "c_miss": cost_curve_data["c_miss"],
        "c_false": cost_curve_data["c_false"],
        "model_version": MODEL_VERSION,
        "best_iteration": xgboost_model.best_iteration,
        "use_gpu": use_gpu,
    }


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # Suppress warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
    warnings.filterwarnings("ignore", category=FutureWarning)

    try:
        result = train_pipeline()
        print(json.dumps(result, indent=2, default=str))
    except Exception:
        log.exception("Training pipeline failed")
        sys.exit(1)

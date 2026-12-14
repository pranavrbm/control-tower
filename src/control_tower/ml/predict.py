"""Prediction module for late delivery risk.

Provides inference functionality using trained models.
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path
from typing import Any, Final, Literal

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from control_tower.core.config import (
    DATA_RAW_DIR,
    MODELS_DIR,
    get_risk_threshold,
)
from control_tower.ml.calibration import (
    IsotonicCalibratedModel,  # noqa: F401 - needed for unpickling
    PlattCalibratedModel,  # noqa: F401 - needed for unpickling
    XGBoostWrapper,  # noqa: F401 - needed for unpickling
)
from control_tower.ml.data import (
    FEATURE_COLUMNS,
    compute_delay_days,
    drop_leakage_columns,
    engineer_features,
    load_raw_data,
)
from control_tower.schemas import RiskResult, ShapDriver

log = logging.getLogger(__name__)

# Model artifact paths
PREPROCESSOR_PATH: Final[Path] = MODELS_DIR / "preprocessor.joblib"
XGBOOST_MODEL_PATH: Final[Path] = MODELS_DIR / "xgboost_model.json"
XGBOOST_CALIBRATED_PATH: Final[Path] = MODELS_DIR / "xgboost_calibrated.joblib"
ISOLATION_FOREST_PATH: Final[Path] = MODELS_DIR / "isolation_forest.joblib"
METRICS_JSON_PATH: Final[Path] = MODELS_DIR / "metrics.json"

# CLI argument constant
MIN_CLI_ARGS: Final[int] = 2

# Global model cache (loaded on first use) - using dict to avoid PLW0603
_model_cache: dict[str, Any] = {}


def _extract_xgb_booster(calibrated_model: Any) -> Any:
    """Extract the underlying xgb.Booster from a calibrated model.

    Handles custom calibrated model classes (IsotonicCalibratedModel, PlattCalibratedModel)
    which wrap XGBoostWrapper -> xgb.Booster.

    Args:
        calibrated_model: The loaded calibrated model.

    Returns:
        xgb.Booster instance or None if not found.
    """
    try:
        # Handle custom calibrated model classes (IsotonicCalibratedModel, PlattCalibratedModel)
        # They have a base_wrapper attribute which is XGBoostWrapper
        if hasattr(calibrated_model, "base_wrapper"):
            base_wrapper = calibrated_model.base_wrapper
            if hasattr(base_wrapper, "booster") and isinstance(base_wrapper.booster, xgb.Booster):
                return base_wrapper.booster

        # Handle sklearn's CalibratedClassifierCV (if ever used)
        if (
            hasattr(calibrated_model, "calibrated_classifiers_")
            and calibrated_model.calibrated_classifiers_
        ):
            base_estimator = calibrated_model.calibrated_classifiers_[0].estimator
            # The base_estimator might be a Pipeline
            if hasattr(base_estimator, "named_steps"):
                # It's a Pipeline; look for XGBClassifier in steps
                for _step_name, step_estimator in base_estimator.named_steps.items():
                    if isinstance(step_estimator, xgb.XGBClassifier):
                        return step_estimator.get_booster()
            elif isinstance(base_estimator, xgb.XGBClassifier):
                return base_estimator.get_booster()

        # Handle direct XGBoostWrapper
        if hasattr(calibrated_model, "booster") and isinstance(
            calibrated_model.booster, xgb.Booster
        ):
            return calibrated_model.booster

    except Exception:
        log.exception("Failed to extract xgb.Booster from calibrated model")
    return None


def _create_shap_explainer(xgb_booster: Any) -> Any:
    """Create SHAP TreeExplainer with proper error handling.

    Args:
        xgb_booster: The xgb.Booster to create explainer for.

    Returns:
        SHAP TreeExplainer or None if creation fails.
    """
    if xgb_booster is None:
        log.info("SHAP explainer not created (no xgb.Booster available)")
        return None

    try:
        explainer = shap.TreeExplainer(xgb_booster)
        log.info("SHAP explainer created successfully")
    except (ImportError, Exception) as e:
        if "_cext" in str(e) or "DLL load failed" in str(e):
            log.warning(
                "SHAP C extension not available (Windows App Control), SHAP explanations will use fallback: %s",
                e,
            )
        else:
            log.exception("Failed to create SHAP explainer")
        return None
    else:
        return explainer


def _load_models() -> None:
    """Load all model artifacts into global cache."""
    if _model_cache.get("_preprocessor") is not None:
        return  # Already loaded

    log.info("Loading model artifacts from %s", MODELS_DIR)

    _model_cache["_preprocessor"] = joblib.load(PREPROCESSOR_PATH)

    # Load calibrated model if available, otherwise fall back to XGBoost Booster
    if XGBOOST_CALIBRATED_PATH.exists():
        _model_cache["_calibrated_model"] = joblib.load(XGBOOST_CALIBRATED_PATH)
        _model_cache["_xgboost_model"] = None  # Not needed for prediction
        log.info("Loaded calibrated model from %s", XGBOOST_CALIBRATED_PATH)
    else:
        # Fallback to raw XGBoost model
        _model_cache["_xgboost_model"] = xgb.Booster()
        _model_cache["_xgboost_model"].load_model(str(XGBOOST_MODEL_PATH))
        _model_cache["_calibrated_model"] = None
        log.info("Loaded raw XGBoost model from %s (no calibrated model found)", XGBOOST_MODEL_PATH)

    _model_cache["_iso_forest"] = joblib.load(ISOLATION_FOREST_PATH)

    # Get feature names after preprocessing
    _model_cache["_feature_names"] = list(_model_cache["_preprocessor"].get_feature_names_out())

    # Load threshold from the single source of truth
    _model_cache["_threshold"] = get_risk_threshold()

    # Create SHAP explainer (may fail on Windows due to App Control)
    # For calibrated model, extract the underlying xgb.Booster
    xgb_booster = None
    if _model_cache["_xgboost_model"] is not None:
        xgb_booster = _model_cache["_xgboost_model"]
    elif _model_cache["_calibrated_model"] is not None:
        xgb_booster = _extract_xgb_booster(_model_cache["_calibrated_model"])

    _model_cache["_shap_explainer"] = _create_shap_explainer(xgb_booster)

    log.info("Models loaded successfully")


def _get_order_features(order_id: int | str) -> pd.Series:
    """Get features for a specific order ID from the raw data.

    Args:
        order_id: Order identifier (can be int or string).

    Returns:
        Series with engineered features for the order.

    Raises:
        ValueError: If order_id not found in data.
    """
    # Load raw data and engineer features (must compute delay_days before dropping leakage)
    raw_df = load_raw_data(DATA_RAW_DIR / "DataCoSupplyChainDataset.csv")
    raw_df = compute_delay_days(raw_df)
    df_clean = drop_leakage_columns(raw_df)
    df_features = engineer_features(df_clean)

    # Find the order - try Order Id column if it exists, otherwise use index
    order_row = None

    # Check if we have an index match
    try:
        order_idx = int(order_id)
        if order_idx < len(df_features):
            order_row = df_features.iloc[order_idx]
    except (ValueError, IndexError):
        pass

    if order_row is None:
        raise ValueError(f"Order with id '{order_id}' not found in data")

    return order_row[FEATURE_COLUMNS]


def predict_risk(order_id: int | str) -> RiskResult:
    """Predict late delivery risk for a given order.

    Args:
        order_id: Order identifier (int or string).

    Returns:
        RiskResult with probability, anomaly_score, and top_3_shap_reasons.

    Raises:
        ValueError: If order_id not found or models not trained.
    """
    _load_models()

    # Get features for the order
    features = _get_order_features(order_id)

    # Preprocess
    preprocessor = _model_cache["_preprocessor"]
    calibrated_model = _model_cache["_calibrated_model"]
    xgboost_model = _model_cache["_xgboost_model"]
    iso_forest = _model_cache["_iso_forest"]
    feature_names = _model_cache["_feature_names"]
    shap_explainer = _model_cache.get("_shap_explainer")

    X = preprocessor.transform(features.to_frame().T)

    # Predict probability using calibrated model if available, else raw XGBoost
    if calibrated_model is not None:
        probability = float(calibrated_model.predict_proba(X)[:, 1][0])
    else:
        dmatrix = xgb.DMatrix(X)
        probability = float(xgboost_model.predict(dmatrix)[0])

    # Anomaly score (lower = more anomalous)
    anomaly_score = float(iso_forest.score_samples(X)[0])

    # SHAP values for explanation (with fallback)
    top_reasons: list[str] = []
    shap_drivers: list[ShapDriver] = []
    if shap_explainer is not None:
        try:
            # Use the preprocessed feature matrix X for SHAP
            shap_values = shap_explainer.shap_values(X)
            shap_vals = shap_values[0]  # Single sample
            top_indices = np.argsort(np.abs(shap_vals))[::-1][:3]

            for idx in top_indices:
                feature_name = feature_names[idx]
                shap_val = float(shap_vals[idx])
                direction: Literal["increases", "decreases"] = (
                    "increases" if shap_val > 0 else "decreases"
                )
                top_reasons.append(
                    f"{feature_name} {direction} late delivery risk (SHAP: {shap_val:.3f})"
                )
                shap_drivers.append(
                    ShapDriver(feature_name=feature_name, shap_value=shap_val, direction=direction)
                )
        except Exception as e:
            log.warning("SHAP explanation failed, using fallback: %s", e)

    # Fallback: use feature importance from model if SHAP unavailable
    if not top_reasons:
        importance_dict = {}
        if xgboost_model is not None:
            # Raw Booster
            importance_dict = xgboost_model.get_score(importance_type="gain")
        elif calibrated_model is not None:
            # Try to get booster from calibrated model
            booster = _extract_xgb_booster(calibrated_model)
            if booster is not None:
                importance_dict = booster.get_score(importance_type="gain")

        # Map to feature names (importance_dict uses feature indices like "f0", "f1", etc.)
        for feat_idx, importance in sorted(
            importance_dict.items(), key=lambda x: x[1], reverse=True
        )[:3]:
            # Convert feature index to feature name
            try:
                idx = int(feat_idx.lstrip("f"))
                feat_name = feature_names[idx] if idx < len(feature_names) else feat_idx
            except (ValueError, IndexError):
                feat_name = feat_idx
            top_reasons.append(
                f"{feat_name} contributes to late delivery risk (gain: {importance:.3f})"
            )
            # For fallback, we don't have SHAP values, so use importance as proxy
            shap_drivers.append(
                ShapDriver(
                    feature_name=feat_name, shap_value=float(importance), direction="increases"
                )
            )

    # Ensure we have at least one reason
    if not top_reasons:
        top_reasons = ["Model prediction based on all features"]
        shap_drivers = [
            ShapDriver(feature_name="all_features", shap_value=0.0, direction="increases")
        ]

    return RiskResult(
        order_id=order_id,
        probability=probability,
        anomaly_score=anomaly_score,
        top_3_shap_reasons=top_reasons,
        shap_drivers=shap_drivers,
    )


def get_threshold() -> float:
    """Get the current decision threshold.

    Returns:
        The calibrated threshold loaded via core.config.get_risk_threshold().
    """
    _load_models()
    return float(_model_cache.get("_threshold", get_risk_threshold()))


def is_high_risk(order_id: int | str) -> tuple[bool, float]:
    """Check if an order is high risk based on the optimal threshold.

    Args:
        order_id: Order identifier.

    Returns:
        Tuple of (is_high_risk, probability).
    """
    result = predict_risk(order_id)
    threshold = get_threshold()
    return result.probability >= threshold, result.probability


def predict_batch(order_ids: list[int | str]) -> list[RiskResult]:
    """Predict late delivery risk for multiple orders.

    Args:
        order_ids: List of order identifiers.

    Returns:
        List of RiskResult objects.
    """
    # Capture sklearn unknown-category warnings during batch prediction
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        results = [predict_risk(order_id) for order_id in order_ids]

        # Count unknown-category warnings
        unknown_cat_warnings = [
            warning for warning in w if "unknown categories" in str(warning.message).lower()
        ]

        if unknown_cat_warnings:
            # Extract unique column indices mentioned in warnings
            cols_mentioned: set[str] = set()
            for warning in unknown_cat_warnings:
                msg = str(warning.message)
                # Parse column index from "Found unknown categories in columns [4] during transform"
                match = re.search(r"columns \[([\d,\s]+)\]", msg)
                if match:
                    cols_mentioned.update(match.group(1).split(","))

            log.warning(
                "Batch prediction encountered %d unknown-category warning(s) across %d order(s); "
                "affected column(s): %s. Unknown categories are encoded as all zeros.",
                len(unknown_cat_warnings),
                len(order_ids),
                ", ".join(sorted(cols_mentioned)) if cols_mentioned else "unknown",
            )

    return results


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if len(sys.argv) < MIN_CLI_ARGS:
        print("Usage: python -m ml.predict <order_id> [order_id...]")
        sys.exit(1)

    order_ids = sys.argv[1:]
    # Try to convert to int if possible
    parsed_ids: list[int | str] = []
    for oid in order_ids:
        try:
            parsed_ids.append(int(oid))
        except ValueError:
            parsed_ids.append(oid)

    results = predict_batch(parsed_ids)
    threshold = get_threshold()
    print(f"Decision threshold: {threshold:.3f}")
    for result in results:
        risk_flag = "HIGH RISK" if result.probability >= threshold else "OK"
        print(
            f"Order {result.order_id}: P(late)={result.probability:.4f} [{risk_flag}], "
            f"Anomaly={result.anomaly_score:.4f}"
        )
        for reason in result.top_3_shap_reasons:
            print(f"  - {reason}")

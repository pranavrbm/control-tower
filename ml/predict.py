"""Prediction module for late delivery risk.

Provides inference functionality using trained models.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from ml.data import FEATURE_COLUMNS, TARGET_COLUMN, load_raw_data, drop_leakage_columns, engineer_features
from schemas import RiskResult

log = logging.getLogger(__name__)

# Model artifact paths
MODEL_DIR: Final[Path] = Path("models")
PREPROCESSOR_PATH: Final[Path] = MODEL_DIR / "preprocessor.joblib"
XGBOOST_MODEL_PATH: Final[Path] = MODEL_DIR / "xgboost_model.json"
ISOLATION_FOREST_PATH: Final[Path] = MODEL_DIR / "isolation_forest.joblib"

# Global model cache (loaded on first use)
_preprocessor: ColumnTransformer | None = None
_xgboost_model: xgb.Booster | None = None
_iso_forest: IsolationForest | None = None
_feature_names: list[str] | None = None
_shap_explainer: shap.TreeExplainer | None = None


# Import types for type hints
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest


def _load_models() -> None:
    """Load all model artifacts into global cache."""
    global _preprocessor, _xgboost_model, _iso_forest, _feature_names, _shap_explainer

    if _preprocessor is not None:
        return  # Already loaded

    log.info("Loading model artifacts from %s", MODEL_DIR)

    _preprocessor = joblib.load(PREPROCESSOR_PATH)
    _xgboost_model = xgb.Booster()
    _xgboost_model.load_model(str(XGBOOST_MODEL_PATH))
    _iso_forest = joblib.load(ISOLATION_FOREST_PATH)

    # Get feature names after preprocessing
    _feature_names = _preprocessor.get_feature_names_out().tolist()

    # Create SHAP explainer (may fail on Windows due to App Control)
    try:
        _shap_explainer = shap.TreeExplainer(_xgboost_model)
        log.info("SHAP explainer created successfully")
    except (ImportError, Exception) as e:
        if "_cext" in str(e) or "DLL load failed" in str(e):
            log.warning("SHAP C extension not available (Windows App Control), SHAP explanations will use fallback: %s", e)
        else:
            log.warning("Failed to create SHAP explainer: %s", e)
        _shap_explainer = None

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
    # Load raw data and engineer features
    raw_df = load_raw_data(Path("data/raw/DataCoSupplyChainDataset.csv"))
    df_clean = drop_leakage_columns(raw_df)
    df_features = engineer_features(df_clean)

    # Find the order - try Order Id column if it exists, otherwise use index
    order_id_str = str(order_id)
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
    X = _preprocessor.transform(features.to_frame().T)
    dmatrix = xgb.DMatrix(X)

    # Predict probability
    probability = float(_xgboost_model.predict(dmatrix)[0])

    # Anomaly score (lower = more anomalous)
    anomaly_score = float(_iso_forest.score_samples(X)[0])

    # SHAP values for explanation (with fallback)
    top_reasons: list[str] = []
    if _shap_explainer is not None:
        try:
            shap_values = _shap_explainer.shap_values(X)
            shap_vals = shap_values[0]  # Single sample
            top_indices = np.argsort(np.abs(shap_vals))[::-1][:3]

            for idx in top_indices:
                feature_name = _feature_names[idx]
                shap_val = shap_vals[idx]
                direction = "increases" if shap_val > 0 else "decreases"
                top_reasons.append(f"{feature_name} {direction} late delivery risk (SHAP: {shap_val:.3f})")
        except Exception as e:
            log.warning("SHAP explanation failed, using fallback: %s", e)

    # Fallback: use feature importance from model if SHAP unavailable
    if not top_reasons:
        # Get feature importance from XGBoost model
        importance_dict = _xgboost_model.get_score(importance_type="gain")
        # Map to feature names
        for feat_name, importance in sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:3]:
            top_reasons.append(f"{feat_name} contributes to late delivery risk (gain: {importance:.3f})")

    # Ensure we have at least one reason
    if not top_reasons:
        top_reasons = ["Model prediction based on all features"]

    return RiskResult(
        order_id=order_id,
        probability=probability,
        anomaly_score=anomaly_score,
        top_3_shap_reasons=top_reasons,
    )


def predict_batch(order_ids: list[int | str]) -> list[RiskResult]:
    """Predict late delivery risk for multiple orders.

    Args:
        order_ids: List of order identifiers.

    Returns:
        List of RiskResult objects.
    """
    return [predict_risk(order_id) for order_id in order_ids]


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if len(sys.argv) < 2:
        print("Usage: python -m ml.predict <order_id> [order_id...]")
        sys.exit(1)

    order_ids = sys.argv[1:]
    # Try to convert to int if possible
    parsed_ids = []
    for oid in order_ids:
        try:
            parsed_ids.append(int(oid))
        except ValueError:
            parsed_ids.append(oid)

    results = predict_batch(parsed_ids)
    for result in results:
        print(f"Order {result.order_id}: P(late)={result.probability:.4f}, "
              f"Anomaly={result.anomaly_score:.4f}")
        for reason in result.top_3_shap_reasons:
            print(f"  - {reason}")
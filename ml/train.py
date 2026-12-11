"""Training pipeline for late delivery risk prediction.

This module trains an XGBoost classifier with early stopping, logs to MLflow,
trains an IsolationForest for anomaly detection, and generates SHAP explanations.
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Final

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.data import FEATURE_COLUMNS, TARGET_COLUMN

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
ISOLATION_FOREST_PATH: Final[Path] = MODEL_DIR / "isolation_forest.joblib"
SHAP_SUMMARY_PATH: Final[Path] = Path("reports") / "shap_summary.png"

# Default classification threshold
DEFAULT_THRESHOLD: Final[float] = 0.5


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer]:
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


def evaluate_model(  # noqa: N803 - ML convention uses X
    model: xgb.Booster,
    X: np.ndarray,  # noqa: N803
    y: np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    """Evaluate model on given data.

    Args:
        model: Trained XGBoost model.
        X: Features.
        y: True labels.
        prefix: Prefix for metric names.

    Returns:
        Dictionary of metrics.
    """
    dmatrix = xgb.DMatrix(X)
    y_pred_proba = model.predict(dmatrix)
    y_pred = (y_pred_proba >= DEFAULT_THRESHOLD).astype(int)

    metrics = {
        f"{prefix}auc": roc_auc_score(y, y_pred_proba),
        f"{prefix}precision": precision_score(y, y_pred, zero_division=0),
        f"{prefix}recall": recall_score(y, y_pred, zero_division=0),
        f"{prefix}f1": f1_score(y, y_pred, zero_division=0),
        f"{prefix}avg_precision": average_precision_score(y, y_pred_proba),
    }

    # PR-AUC
    precision, recall, _ = precision_recall_curve(y, y_pred_proba)
    metrics[f"{prefix}pr_auc"] = auc(recall, precision)

    log.info("%s Metrics: %s", prefix.upper(), {k: f"{v:.4f}" for k, v in metrics.items()})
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
            log.warning("SHAP C extension not available (Windows App Control), skipping SHAP summary plot: %s", e)
            # Create a placeholder file so MLflow logging doesn't fail
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("SHAP summary plot skipped - C extension not available on Windows")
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


def save_artifacts(
    preprocessor: ColumnTransformer,
    xgboost_model: xgb.Booster,
    iso_forest: IsolationForest,
) -> None:
    """Save model artifacts to disk.

    Args:
        preprocessor: Fitted preprocessor.
        xgboost_model: Trained XGBoost model.
        iso_forest: Trained IsolationForest model.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    xgboost_model.save_model(str(XGBOOST_MODEL_PATH))
    joblib.dump(iso_forest, ISOLATION_FOREST_PATH)

    log.info("Saved preprocessor to %s", PREPROCESSOR_PATH)
    log.info("Saved XGBoost model to %s", XGBOOST_MODEL_PATH)
    log.info("Saved IsolationForest to %s", ISOLATION_FOREST_PATH)


def log_to_mlflow(  # noqa: PLR0913, PLR0917
    params: dict[str, Any],
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
    preprocessor: ColumnTransformer,
    xgboost_model: xgb.Booster,
    iso_forest: IsolationForest,
    feature_names: list[str],
) -> None:
    """Log parameters, metrics, and models to MLflow.

    Args:
        params: Training parameters.
        val_metrics: Validation metrics.
        test_metrics: Test metrics.
        preprocessor: Fitted preprocessor.
        xgboost_model: Trained XGBoost model.
        iso_forest: Trained IsolationForest model.
        feature_names: Feature names after preprocessing.
    """
    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

        with mlflow.start_run() as run:
            # Log parameters
            mlflow.log_params(params)

            # Log metrics
            mlflow.log_metrics(val_metrics)
            mlflow.log_metrics(test_metrics)

            # Log preprocessor
            mlflow.sklearn.log_model(preprocessor, "preprocessor")

            # Log XGBoost model
            mlflow.xgboost.log_model(xgboost_model, "xgboost_model")

            # Log IsolationForest
            mlflow.sklearn.log_model(iso_forest, "isolation_forest")

            # Log feature names as artifact
            feature_names_path = Path("feature_names.json")
            feature_names_path.write_text(json.dumps(feature_names))
            mlflow.log_artifact(str(feature_names_path))

            # Log SHAP summary plot
            if SHAP_SUMMARY_PATH.exists():
                mlflow.log_artifact(str(SHAP_SUMMARY_PATH))

            log.info("Logged to MLflow run: %s", run.info.run_id)
    except (ImportError, Exception) as e:
        if "_row_cy" in str(e) or "_cext" in str(e) or "DLL load failed" in str(e):
            log.warning("MLflow/SQLAlchemy C extension not available (Windows App Control), skipping MLflow logging: %s", e)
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

    # Evaluate on validation and test
    val_metrics = evaluate_model(xgboost_model, X_val, y_val, "val_")
    test_metrics = evaluate_model(xgboost_model, X_test, y_test, "test_")

    # Train IsolationForest
    iso_forest = train_isolation_forest(X_train)

    # Get feature names for SHAP
    feature_names = get_feature_names_after_preprocessing(preprocessor)

    # Generate SHAP summary plot
    generate_shap_summary(xgboost_model, X_train, feature_names, SHAP_SUMMARY_PATH)

    # Save artifacts
    save_artifacts(preprocessor, xgboost_model, iso_forest)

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
    log_to_mlflow(params, val_metrics, test_metrics, preprocessor, xgboost_model, iso_forest, feature_names)

    log.info("Training pipeline completed successfully")
    return {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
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

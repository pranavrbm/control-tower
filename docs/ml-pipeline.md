# ML Pipeline Documentation

> Detailed documentation for the ML training and inference pipeline.

---

## Overview

The ML pipeline consists of:
1. **Data Preprocessing** (`ml/data.py`) - Feature engineering, chronological splits
2. **Model Training** (`ml/train.py`) - XGBoost with calibration, SHAP explanations
3. **Inference** (`ml/predict.py`) - Risk prediction with SHAP explanations

---

## Data Pipeline (`ml/data.py`)

### Raw Data
- **Source**: `DataCoSupplyChainDataset.csv` (Kaggle)
- **Target**: `Late_delivery_risk` (binary)
- **Key Features**: Shipping mode, category, region, quantity, sales, dates

### Pipeline Steps

```python
# 1. Load raw data
df = load_raw_data(Path("data/raw/DataCoSupplyChainDataset.csv"))

# 2. Compute delay_days (before dropping leakage)
df = compute_delay_days(df)

# 3. Drop leakage columns
df = drop_leakage_columns(df)

# 4. Engineer features
df = engineer_features(df)

# 5. Chronological split
train_df, val_df, test_df = split_chronologically(df)

# 6. Save splits
save_splits(train_df, val_df, test_df, output_dir)
```

### Feature Engineering
- **Categorical**: One-hot encoding for shipping_mode, category, region, market, etc.
- **Date features**: order_month, order_day_of_week, order_hour
- **Numerical**: quantity, sales, discount, scheduled_shipping_days
- **Delay features**: delay_days (target), scheduled_shipping_days

### Output Files
```
data/processed/
├── train.parquet
├── val.parquet
├── test.parquet
└── delay_stats.json     # Expected delay by shipping mode (from TRAIN)
```

---

## Model Training (`ml/train.py`)

### Training Pipeline

```bash
# Run full pipeline
make train
# Or directly:
uv run python -m ml.train
```

### Steps

1. **Load Data**: Load train/val/test parquet files
2. **Prepare Features**: ColumnTransformer (one-hot + standard scaling)
3. **Train XGBoost**: GPU-accelerated, early stopping on val AUC
4. **Calibrate**: Isotonic regression (fallback: Platt scaling)
5. **Threshold Selection**: Cost-based break-even + review capacity quantile
6. **Isolation Forest**: Anomaly detection on validation set
6. **SHAP**: TreeExplainer on calibrated model's underlying Booster
7. **Save Artifacts**: Models, preprocessor, metrics, delay_stats.json

### Key Classes

```python
# Calibrated models (picklable)
class IsotonicCalibratedModel:
    def predict_proba(self, X): ...


class PlattCalibratedModel:
    def predict_proba(self, X): ...


class XGBoostWrapper:
    def predict_proba(self, X): ...
```

### Configuration

```python
# XGBoost params
params = {
    "tree_method": "hist",  # or "gpu_hist" if GPU
    "device": "cuda" if GPU else "cpu",
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "early_stopping_rounds": 50,
}
```

### Calibration
- **Primary**: IsotonicRegression (out_of_bounds="clip")
- **Fallback**: LogisticRegression (Platt scaling)
- **Metrics**: Brier score, LogLoss on val/test

### Threshold Selection
```python
# Cost-based threshold
c_miss = compute_c_miss_from_train()
c_false = C_FALSE_DEFAULT  # 10.0
break_even = c_false / (c_miss + c_false)

# Capacity-aware: advance past tied probabilities
threshold = max(break_even, capacity_quantile_threshold)
```

### Output Artifacts (`models/`)
```
models/
├── preprocessor.joblib
├── xgboost_model.json
├── xgboost_calibrated.joblib
├── isolation_forest.joblib
├── metrics.json
└── delay_stats.json
```

---

## Inference (`ml/predict.py`)

### Usage
```python
from control_tower.ml.predict import predict_risk

result = predict_risk(order_id=0)
# Returns RiskResult:
# - order_id
# - probability: float [0,1]
# - anomaly_score: float
# - top_3_shap_reasons: List[str]
# - shap_drivers: List[ShapDriver]
```

### SHAP Explanations
- Uses `shap.TreeExplainer` on underlying XGBoost Booster
- Extracts from calibrated model's XGBoostWrapper.booster
- Top 3 features by absolute SHAP value
- Direction: "increases" / "decreases" late delivery risk

### Fallback
If SHAP unavailable (Windows App Control):
- Falls back to XGBoost feature importance (gain)
- Returns feature importance as proxy SHAP values

### Batch Prediction
```python
from control_tower.ml.predict import predict_batch

results = predict_batch(order_ids=[0, 1, 2, ...])
# Returns List[RiskResult]
```

---

## Artifacts & Caching

### Model Artifacts (`models/`)
| File | Description |
|------|-------------|
| `preprocessor.joblib` | ColumnTransformer (one-hot + scaling) |
| `xgboost_model.json` | Raw XGBoost Booster |
| `xgboost_calibrated.joblib` | CalibratedClassifierCV |
| `isolation_forest.joblib` | IsolationForest anomaly detector |
| `metrics.json` | AUC, Brier, LogLoss, threshold, cost curve |
| `delay_stats.json` | Expected delay by shipping mode |

### MLflow Tracking
```bash
make mlflow-ui  # http://localhost:5000
```
- Experiment: "control-tower-training"
- Logs: params, metrics, models, artifacts
- Artifacts: preprocessor, models, calibration plot, cost curve

---

## Configuration

### Environment Variables
```bash
# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=control-tower-training
```

### Threshold
Loaded from `models/metrics.json` → `optimal_threshold` (default: 0.844)

```python
from control_tower.core.config import get_risk_threshold

threshold = get_risk_threshold()  # Loads from models/metrics.json
```

---

## Extending the Pipeline

### Adding Features
1. Add feature engineering in `ml/data.py::engineer_features()`
2. Update `FEATURE_COLUMNS` in `ml/data.py`
3. Re-run `make prepare` and `make train`

### Changing Model
1. Modify `train_xgboost()` in `ml/train.py`
2. Update calibration in `calibrate_probabilities()`
3. Update SHAP extraction in `ml/predict.py`

### Custom Calibration
```python
from control_tower.ml.calibration import IsotonicCalibratedModel, PlattCalibratedModel
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: ml` | Install package: `uv sync` or `pip install -e .` |
| `FileNotFoundError: models/` | Run `make prepare && make train` |
| `CUDA out of memory` | Use `tree_method="hist"` (CPU) or reduce batch size |
| `SHAP C extension not available` | Falls back to feature importance automatically |
| `CUDA out of memory` | Set `tree_method="hist"` in XGBoost params |

---

## Related Documentation

- [Architecture](architecture.md) - System architecture
- [RAG System](rag.md) - Hybrid retrieval
- [Optimizer](optimizer.md) - OR-Tools CP-SAT
- [Agents](agents.md) - LangGraph workflow
- [Configuration](config.md) - Environment variables
# Data Sources Documentation

> Complete reference for all data sources used in the Control Tower.

---

## Primary Data Sources

### 1. DataCo Supply Chain Dataset (Kaggle)

**File**: `DataCoSupplyChainDataset.csv`
**Source**: [Kaggle - DataCo Supply Chain Dataset](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)

#### Description
Real retail supply chain orders used as a proxy for electronic component shipments. Contains 180K+ orders with shipping, customer, product, and delivery information.

#### Key Columns

| Column | Type | Description |
|--------|------|-------------|
| `Order Id` | int | Unique order identifier |
| `Order Date` | datetime | Order placement date |
| `Shipping Mode` | string | Standard, Express, Overnight, etc. |
| `Category Name` | string | Product category |
| `Order Country` | string | Destination country |
| `Order Region` | string | Geographic region |
| `Shipping Days (scheduled)` | int | Planned shipping days |
| `Days for shipping (real)` | int | Actual shipping days |
| `Late_delivery_risk` | int (0/1) | Target: 1 if late delivery |
| `Order Item Quantity` | int | Quantity ordered |
| `Sales` | float | Order value in USD |
| `Customer Segment` | string | Customer segment |
| `Market` | string | Market region |
| `Order Item Discount` | float | Discount amount |
| `Discount Rate` | float | Discount rate |

#### Data Quality Notes
- **Leakage Columns Dropped**: `Days for shipping (real)`, `Delivery Status`, `Late_delivery_risk`, `Delivery Status`
- **Target**: `Late_delivery_risk` (1 = late, 0 = on-time)
- **Delay Calculation**: `delay_days = actual_shipping_days - scheduled_shipping_days` (only for late orders)

---

### 2. USAID SCMS Delivery History

**File**: `SCMS_Delivery_History_Dataset.csv`
**Source**: [USAID Supply Chain Management System](https://www.usaid.gov/)

#### Description
Pharmaceutical vendor delivery history used as **vendor-reliability proxy** for electronic component suppliers. Contains vendor-level on-time rates, lead times, and cost multipliers.

#### Key Columns

| Column | Type | Description |
|--------|------|-------------|
| `vendor` | string | Vendor name |
| `country` | string | Vendor country |
| `product group` | string | Product category |
| `sub classification` | string | Sub-category |
| `scheduled delivery date` | datetime | Planned delivery |
| `delivered to client date` | datetime | Actual delivery |
| `po sent to vendor date` | datetime | PO sent date |
| `unit price` | float | Unit price |
| `line item quantity` | int | Quantity |

#### Derived Metrics (Computed in `optimizer/assumptions.py`)

| Metric | Calculation |
|--------|-------------|
| `on_time_rate` | `delivered <= scheduled` rate per vendor |
| `late_rate` | `1 - on_time_rate` |
| `avg_lead_time_days` | Mean `(delivered - po_sent).days` |
| `unit_cost_multiplier` | `unit_price / median(unit_price)` per product group |

#### Vendor Filtering
- **Minimum shipments**: 5+ shipments per vendor
- **Null vendor filtering**: Rows with empty vendor excluded
- **Country/Region mapping**: Country → Region mapping table

---

## Processed Data

### Split Files (`data/processed/`)
| File | Description |
|------|-------------|
| `train.parquet` | 70% chronological split |
| `val.parquet` | 15% chronological split |
| `test.parquet` | 15% chronological split |
| `delay_stats.json` | Expected delay by shipping mode (from TRAIN) |
| `news.csv` | Synthetic disruption news (53 events) |
| `suppliers.parquet` | USAID SCMS vendor reliability table |
| `bm25_index.pkl` | BM25 lexical search index |
| `chroma_db/` | ChromaDB persistent vector store |

### `delay_stats.json` Format
```json
{
  "Standard": 5.0,
  "Express": 3.0,
  "Overnight": 1.0,
  "Standard Class": 5.0,
  "Express Class": 3.0,
  "First Class": 2.0,
  "Second Class": 4.0
}
```

### `news.csv` Format
```csv
event_id,title,summary,event_type,severity,affected_countries,affected_regions,affected_ports,published_at,source_url,source_name,relevance_score,extracted_at
uuid,"Port Congestion","Shanghai port suspended...","PORT_CONGESTION","CRITICAL","China","East Asia","Shanghai","2024-01-15","simulated://scenario/1","Simulated scenario library",1.0,"2024-01-15T00:00:00"
```

---

## Synthetic Data

### Disruption News (53 events)
**Source**: `rag/ingest.py::generate_synthetic_news()`

| Event Type | Count | Example |
|------------|-------|---------|
| PORT_CONGESTION | 8 | Shanghai port closure |
| WEATHER | 12 | Typhoon, hurricane, flooding |
| GEOPOLITICAL | 10 | Export restrictions, sanctions |
| SUPPLIER_ISSUE | 8 | Factory fire, bankruptcy |
| TRANSPORTATION | 8 | Carrier delays, strikes |
| WEATHER | 12 | Typhoon, hurricane, flooding |
| REGULATORY | 5 | Export controls, tariffs |
| DEMAND_SPIKE | 5 | AI chip demand surge |
| PORT_CONGESTION | 8 | Port congestion |
| SUPPLIER_ISSUE | 8 | Factory outage |

### Event Schema
```python
class NewsEvent(BaseModel):
    event_id: UUID
    title: str
    summary: str
    event_type: NewsEventType  # PORT_CONGESTION, WEATHER, GEOPOLITICAL, etc.
    severity: NewsEventSeverity  # LOW, MEDIUM, HIGH, CRITICAL
    affected_countries: list[str]
    affected_regions: list[str]
    affected_ports: list[str]
    published_at: datetime
    source_url: str  # simulated://scenario/N
    source_name: str  # "Simulated scenario library"
    relevance_score: float = 0.0
    extracted_at: datetime
```

---

## Model Artifacts

### Trained Models (`models/`)
| File | Description | Format |
|------|-------------|--------|
| `preprocessor.joblib` | ColumnTransformer (one-hot + scaling) | joblib |
| `xgboost_model.json` | Raw XGBoost Booster | JSON |
| `xgboost_calibrated.joblib` | CalibratedClassifierCV | joblib |
| `isolation_forest.joblib` | IsolationForest | joblib |
| `metrics.json` | AUC, Brier, threshold, cost curve | JSON |
| `delay_stats.json` | Expected delay by shipping mode | JSON |

### `metrics.json` Structure
```json
{
  "model_version": "0.1.0",
  "optimal_threshold": 0.8444,
  "cost_based_threshold": 0.082,
  "capacity_threshold": 0.844,
  "val_calibration": {
    "val_brier_uncalibrated": 0.123,
    "val_brier_calibrated": 0.112,
    "val_brier_improvement": 0.011
  },
  "test_calibration": { ... },
  "val_metrics_at_threshold": {
    "val_flag_rate": 0.28,
    "val_precision": 0.72,
    "val_recall": 0.65
  },
  "cost_curve": { ... }
}
```

---

## External Dependencies

### Required for Full Pipeline

| Data | Source | Required For |
|------|--------|--------------|
| DataCo CSV | Kaggle (manual download) | ML training, benchmark |
| USAID SCMS CSV | USAID portal | Vendor reliability, optimizer |
| LLM API keys | Google/Groq | LLM features |
| PostgreSQL | Local/Docker | Workflow persistence |
| RabbitMQ | Local/Docker | Event bus (prod) |

### Optional Enhancements

| Data Source | Purpose | Status |
|-------------|---------|--------|
| Live news API | Real-time disruption news | Not implemented |
| Live vessel tracking | Port congestion | Not implemented |
| Custom vendor data | Replace SCMS proxy | Not integrated |
| Real SLA contracts | Penalty calibration | Not integrated |

---

## Data Pipeline

```bash
# 1. Download raw data
# Place DataCoSupplyChainDataset.csv in data/raw/
# Place SCMS_Delivery_History_Dataset.csv in data/raw/

# 2. Run preprocessing
make prepare
# Runs: python -m control_tower.ml.data

# 3. Train models
make train

# 3. Build RAG index
make index

# Full pipeline
make demo  # data-check → prepare → train → index → up
```

### Output Locations
| Artifact | Location |
|----------|----------|
| Raw data | `data/raw/` (gitignored) |
| Processed | `data/processed/` (gitignored) |
| Models | `models/` (gitignored) |
| Reports | `reports/` (gitignored) |
| MLflow | `mlruns/` (gitignored) |

---

## Data Validation

### Schema Validation
```python
# In ml/data.py
assert "Late_delivery_risk" in df.columns
assert df["Late_delivery_risk"].isin([0, 1]).all()
assert df["Sales"].ge(0).all()
```

### Data Quality Checks
```python
# In ml/train.py
assert train_df["Late_delivery_risk"].mean() == test_df["Late_delivery_risk"].mean()  # No drift
assert train_df["Sales"].between(0, 1e6).all()  # Sanity check
```

---

## Data Versioning

| Artifact | Versioning |
|----------|------------|
| Raw data | Manual (manual download) |
| Processed | `git` tracked (parquet) |
| Models | MLflow tracking |
| Metrics | `models/metrics.json` |

---

## Privacy & Compliance

- **No PII**: All data is anonymized/aggregated
- **No customer data**: Uses proxy datasets
- **Synthetic news**: No real news articles
- **Vendor data**: Aggregated statistics only

---

## Related Documentation

- [Architecture](architecture.md) - System overview
- [ML Pipeline](ml-pipeline.md) - Training pipeline
- [Optimizer](optimizer.md) - Cost assumptions
- [RAG System](rag.md) - Hybrid retrieval
- [Configuration](config.md) - Environment setup
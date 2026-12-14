# Architecture Guide

> Detailed architecture documentation for the Agentic Supply Chain Control Tower.

---

## System Overview

The Control Tower is a multi-agent system built on **LangGraph** that orchestrates a supply chain disruption response pipeline:

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Monitor       │───►│  Investigator   │───►│    Planner      │───►│   HITL Gate     │───►│    Executor     │
│   Agent         │    │   Agent         │    │    Agent        │    │   (HITL Gate)   │    │    Agent        │
└─────────────────┘    └─────────────────┘    └─────────────────┘    └─────────────────┘    └─────────────────┘
       │                     │                     │                    │                    │
       ▼                     ▼                     ▼                    ▼                    ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ predict_risk +  │    │ Hybrid RAG:     │    │ OR-Tools        │    │ HITL Gate       │    │ Simulated       │
│ SHAP Drivers    │    │ ChromaDB +      │    │ CP-SAT          │    │ (Approve/       │    │ Execution +     │
│                 │    │ BM25 +          │    │ CP-SAT          │    │ Reject/         │    │ Summary         │
│                 │    │ Cross-Encoder   │    │ Optimizer       │    │ Request Changes │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘    └─────────────────┘    └─────────────────┘
```

---

## Data Ingestion & Training

### Data Sources
- **DataCo Supply Chain Dataset** (Kaggle): 27K+ orders with features for ML training
- **USAID SCMS Delivery History**: Pharmaceutical vendor on-time rates, lead times, cost multipliers
- **Synthetic Disruption News**: 53 hand-crafted scenarios covering port congestion, weather, geopolitical, supplier issues

### Training Pipeline (`ml/train.py`)
1. **Data Loading**: Load DataCo CSV → compute `delay_days` → drop leakage columns
2. **Feature Engineering**: One-hot encoding, date features, shipping mode/category/region encoding
2. **Train/Val/Test Split**: Chronological (train=70%, val=15%, test=15%)
3. **XGBoost Training**: GPU-accelerated, early stopping, AUC optimization
3. **Calibration**: Isotonic regression (fallback: Platt scaling)
4. **Threshold Selection**: Cost-based break-even + review capacity quantile
4. **Isolation Forest**: Anomaly detection on validation set
5. **SHAP**: TreeExplainer on calibrated model's underlying XGBoost
5. **Artifacts**: Preprocessor, calibrated model, XGBoost, Isolation Forest, metrics, delay stats

### Data Artifacts (`models/`)
- `preprocessor.joblib` — ColumnTransformer (one-hot + standard scaling)
- `xgboost_model.json` — Raw XGBoost Booster
- `xgboost_calibrated.joblib` — CalibratedClassifierCV (IsotonicCalibratedModel/PlattCalibratedModel)
- `isolation_forest.joblib` — IsolationForest
- `metrics.json` — AUC, Brier, LogLoss, optimal threshold, cost curve
- `delay_stats.json` — Expected delay days by shipping mode (from TRAIN split)

---

## Runtime Pipeline

### Agent Graph (LangGraph)

```
Incoming Order ──► Monitor Agent ──► [Risk < Threshold] ──► Auto Close
                    │
                    ▼ [Risk >= Threshold]
              Investigator Agent (Hybrid RAG)
                    │
                    ▼
              Planner Agent (MCP Tools + OR-Tools CP-SAT)
                    │
                    ▼
              HITL Approval Gate (interrupt → POST /approve)
                    │
                    ├─► Approve ──► Executor Agent (Simulated Execution)
                    ├──► Reject ──► Close - No Mitigation
                    └──► Request Changes ──► Back to Planner
```

### Agent Details

| Agent | Input | Output | Key Logic |
|-------|-------|--------|-----------|
| **Monitor** | Order ID, features | `RiskResult` (prob, anomaly, SHAP) | XGBoost + SHAP TreeExplainer |
| **Investigator** | RiskResult, order context | Root cause + news events | Hybrid RAG: ChromaDB + BM25 + Cross-Encoder |
| **Planner** | Investigator output, order context | `Plan` with `MitigationOption[]` | MCP tools + OR-Tools CP-SAT optimizer |
| **Approval Gate** | Plan, user decision | Updated Plan | LangGraph `interrupt` + FastAPI `/approve` |
| **Executor** | Approved Plan | ExecutionSummary | Simulated: marks plan EXECUTED, writes summary |

---

## Data Ingestion & Training

### Data Sources
| Source | File | Purpose |
|--------|------|---------|
| **Order Data** | `DataCoSupplyChainDataset.csv` (Kaggle) | Real retail orders as proxy for electronic components |
| **Vendor Stats** | `SCMS_Delivery_History_Dataset.csv` (USAID SCMS) | Vendor reliability proxy (on-time rates, lead times, cost multipliers) |
| **Disruption News** | `rag/ingest.py::generate_synthetic_news()` | 53 hand-crafted scenarios (no live feed) |

### Training Pipeline (`ml/data.py` → `ml/train.py`)
```bash
# Run full pipeline
make prepare    # Data preprocessing (data/processed/*.parquet)
make train      # XGBoost training + calibration + SHAP
```

---

## Runtime Pipeline

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health, active workflows, Langfuse status |
| `POST` | `/workflows/run` | Start new workflow for an order |
| `GET` | `/workflows` | List workflows (filter by `?status=`) |
| `GET` | `/workflows/{thread_id}` | Get full workflow detail + traces |
| `POST` | `/workflows/{thread_id}/approve` | Approve / Reject / Request Changes |
| `POST` | `/sim/trigger` | Run disruption simulator |
| `GET` | `/events` | Recent event bus history |
| `GET` | `/scenarios` | List available disruption scenarios |
| `POST` | `/scenarios/run` | Run what-if scenario |

### Agent Details

#### Monitor Agent (`agents/nodes.py::monitor_node`)
- **Input**: Order ID, risk threshold, budget
- **Processing**: Load features → preprocess → XGBoost → SHAP TreeExplainer
- **Output**: `RiskResult` (probability, anomaly_score, SHAP drivers)

#### Investigator Agent (`agents/nodes.py::investigator_node`)
- **Input**: RiskResult, order context
- **Processing**: 
  1. Build news query from top SHAP drivers
  2. Hybrid RAG: ChromaDB vector + BM25 → RRF → Cross-Encoder rerank
  3. LLM synthesis → root cause summary + news events
- **Output**: Root cause summary + `NewsEvent[]`

#### Planner Agent (`agents/nodes.py::planner_node`)
- **Input**: Investigator output, order context
- **Processing**:
  1. Load order context
  2. Get mitigation options via MCP (`estimate_mitigation_cost`)
  2. Build CP-SAT problem via `optimizer/options.py`
  3. Solve with OR-Tools CP-SAT under budget constraint
- **Output**: `Plan` with `MitigationOption[]`

#### HITL Approval Gate (`agents/nodes.py::approval_gate_node`)
- **Mechanism**: LangGraph `interrupt()` pauses graph execution
- **API**: `POST /workflows/{thread_id}/approve`
- **Decisions**: `approve` / `reject` / `request_changes`
- **Resume**: `Command(resume=decision)` continues graph

#### Executor Agent (`agents/nodes.py::executor_node`)
- **Input**: Approved Plan
- **Processing**: Simulated execution (no real dispatch)
- **Output**: `ExecutionSummary` with cost, delay reduction, status

---

## Observability & Tracing

### Langfuse v4
- **Spans**: Each agent execution = 1 span
- **Metadata**: Agent name, latency, token counts, LLM calls, status
- **Traces**: Full workflow trace with nested spans

### MLflow
- **Experiments**: Training runs with parameters, metrics, artifacts
- **Artifacts**: Models, preprocessors, metrics, plots

### Structured Logging
- **Format**: JSON with `correlation_id`, `timestamp`, `level`, `message`
- **No `print()`** in library code

---

## Infrastructure

### Technology Stack

| Layer | Technology |
|-------|------------|
| API | FastAPI 0.111+, uvicorn |
| Dashboard | Streamlit 1.35+ |
| Database | PostgreSQL 15+ / SQLAlchemy 2.0 / Alembic |
| Message Bus | RabbitMQ 3.12+ / InMemoryEventBus (dev) |
| Orchestration | LangGraph 1.3+ |
| LLM | Google Gemini / Groq (configurable) |
| Vector DB | ChromaDB 1.5+ (persistent) |
| Optimizer | OR-Tools CP-SAT 9.10+ |
| RAG | ChromaDB + BM25 (rank_bm25) + Cross-Encoder (ms-marco) |
| ML | XGBoost 3.2+, scikit-learn 1.5+, SHAP 0.44+ |

### Deployment

```bash
# Local development
docker compose up --build

# Services
# API:        http://localhost:8000
# Dashboard:  http://localhost:8501
# Health:     http://localhost:8000/health
```

---

## Data Flow Summary

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Raw Data   │────►│  Processed  │────►│   Trained   │     ┌─────────────┐
│  (DataCo,   │     │  (Parquet)  │     │   Models    │     │   Runtime   │
│  USAID SCMS)│     │  (train/    │     │  (XGBoost,  │     │   Pipeline  │
│             │     │   val/test) │     │   calibrated,│     │             │
└─────────────┘     └─────────────┘     │  ISO Forest) │     └─────────────┘
       │                                    │              │
       ▼                                    ▼              ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  RAG Index  │     │  MCP Server │     │  Runtime    │
│  (ChromaDB  │     │  (supplier  │     │  (LangGraph │
│  + BM25)    │     │  search,    │     │   agents)   │
└─────────────┘     │  cost est.) │     └─────────────┘
                    └─────────────┘
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **LangGraph** | Native interrupt/HITL support, state persistence, streaming |
| **OR-Tools CP-SAT** | Exact integer optimization, scales to 1000s of orders |
| **ChromaDB + BM25 + Reranker** | Hybrid retrieval beats pure vector/lexical |
| **XGBoost + Isotonic** | Best calibrated probabilities for risk scoring |
| **LangGraph `interrupt`** | Native HITL without custom state machines |
| **FastMCP** | Standardized tool interface, no custom RPC |
| **InMemoryEventBus (dev)** | No RabbitMQ needed for local dev |
| **uv** | Fast, reproducible dependency management |

---

## Extending the System

### Adding a New Mitigation Action
1. Add constants to `optimizer/assumptions.py`
2. Add option builder in `optimizer/options.py::build_mitigation_options()`
3. Add MCP tool in `mcp_servers/supply_chain_server.py`
4. Add Pydantic model in `schemas/__init__.py` if needed
4. Run tests: `make test`

### Adding a New Agent
1. Create node in `agents/nodes.py`
2. Add to graph in `agents/graph.py`
3. Update state in `agents/state.py` if needed
3. Add tests in `tests/test_agents.py`

### Adding a New Data Source
1. Add ingestion script in `data/` or `rag/ingest.py`
2. Update `ml/data.py` for feature engineering
3. Re-run `make prepare` and `make train`

---

## Related Documentation

| Topic | Document |
|-------|----------|
| **API Reference** | [API Docs](api.md) |
| **ML Pipeline** | [ML Pipeline](ml-pipeline.md) |
| **RAG System** | [RAG System](rag.md) |
| **Optimizer** | [Optimizer](optimizer.md) |
| **Agents & LangGraph** | [Agents](agents.md) |
| **Benchmark Results** | [Benchmark Report](results/backtest_table.md) |
| **Configuration** | [Config Guide](config.md) |
| **Data Sources** | [Data Sources](data-sources.md) |
| **Development Guide** | [Development](development.md) |
| **Assumptions** | [Assumptions](assumptions.md) |
# Agentic Supply Chain Control Tower

> **A production-ready, multi-agent control tower for proactive electronic component supply chain disruption detection, root-cause synthesis, mathematically optimal mitigation planning, and human-in-the-loop approval.**

---

## 🎯 Problem Statement

Electronic component distributors face constant supply chain volatility: port congestion, supplier outages, carrier delays, and customs holds. Traditional reactive monitoring fails to:

1. **Predict** late deliveries before they happen
2. **Explain** *why* a shipment is at risk (beyond raw feature importance)
3. **Link** internal risk signals to *external* disruptions (news, weather, geopolitical events)
4. **Optimize** mitigation plans across budget, supplier capacity, and SLA penalties
5. **Govern** critical decisions with human approval gates and full audit trails

**This Control Tower solves all five** with a unified pipeline: ML risk scoring → Hybrid RAG root-cause synthesis → OR-Tools CP-SAT optimizer → LangGraph multi-agent workflow → FastAPI + Streamlit operator UI.

---

## 🏗️ Architecture

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION & TRAINING                            │
├─────────────────────────────────────────────────────────────────────────────┤
│  DataCo Shipment Data ──► Feature Engineering ──► XGBoost + Iso Cal + MLflow│
│                                    │                                        │
│                                    ├─► ChromaDB + BM25 + Cross-Encoder      │
│                                    │                                        │
│                                    └─► Supplier Parquet Index + MCP Server  │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           RUNTIME PIPELINE                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│  Incoming Order ──► Monitor Agent (predict_risk + SHAP)                     │
│        │                                                                     │
│        ├─ Risk >= Threshold ──► Investigator: Hybrid RAG                    │
│        │                     (ChromaDB + BM25 + Cross-Encoder)              │
│        │                                        │                           │
│        │                     Planner: MCP Tools + OR-Tools CP-SAT          │
│        │                                        │                           │
│        │                     HITL Approval Gate (interrupt → POST /approve) │
│        │                     ├─ Approve  ──► Executor: Simulated Execution │
│        │                     ├─ Reject   ──► Close - No Mitigation         │
│        │                     └─ Request Changes ──► Planner                │
│        │                                                                     │
│        └─ Risk < Threshold ──► Complete - Auto Close                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
        ┌─────────────────────────────────────────────────────────────────┐
        │                     OBSERVABILITY & TRACING                      │
        ├─────────────────────────────────────────────────────────────────┤
        │  Langfuse v4 Tracing ──► All agents                             │
        │  MLflow Experiment Tracking                                      │
        │  Structured JSON Logs + Correlation IDs                          │
        │  Streamlit Dashboard                                             │
        └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
        ┌─────────────────────────────────────────────────────────────────┐
        │                         INFRASTRUCTURE                           │
        ├─────────────────────────────────────────────────────────────────┤
        │  FastAPI ──► PostgreSQL + SQLAlchemy + Alembic                  │
        │        ──► RabbitMQ Event Bus / InMemoryEventBus (dev)          │
        │        ──► Streamlit Dashboard (Port 8501)                      │
        │        ──► Docker Compose                                        │
        │        ──► MCP Server: Supplier Search + Cost Estimation        │
        └─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

---

## ✨ Key Features

| Component | Technology | Status |
|-----------|------------|--------|
| **Risk Scoring** | XGBoost + Isotonic Calibration + SHAP | ✅ Built |
| **Root-Cause Synthesis** | ChromaDB + BM25 + Cross-Encoder Reranker | ✅ Built |
| **Mitigation Planning** | OR-Tools CP-SAT Optimizer | ✅ Built |
| **Agent Orchestration** | LangGraph (Monitor → Investigator → Planner → HITL → Executor) | ✅ Built |
| **Human-in-the-Loop** | LangGraph `interrupt` + FastAPI `/approve` | ✅ Built |
| **Observability** | Langfuse v4 + MLflow | ✅ Built |
| **API & UI** | FastAPI + Streamlit | ✅ Built |
| **MCP Tools** | FastMCP (Supplier Search, Cost Estimation, News Search) | ✅ Built |

> **Detailed architecture docs:** [Architecture Guide](docs/architecture.md)

---

## 📊 Offline Benchmark Results

**Dataset:** 27,079 orders (chronological test split), grouped into 28 weekly batches.

| Policy | Net Cost (USD) | Orders Mitigated | Net Benefit vs No Action |
|--------|----------------|------------------|--------------------------|
| **No Action** (baseline) | $570,024 | 0 | — |
| **Always Expedite** | $5,400,246 | 27,079 | -$142,088 |
| **Lookup Flagging** | $2,156,409 | 9,511 | -$46,732 |
| **Model Flag + Fixed Expedite** | $1,445,937 | 5,025 | -$25,816 |
| **Full System (optimizer)** | **$564,164** | **134** | **+$166.23** |
| **Optimizer All Orders** | $538,264 | 1,505 | +$906.66 |
| **Oracle** (upper bound) | $515,814 | 1,056 | +$1,556 |

> **Headline:** Full System achieves **+$166.23** net benefit vs. no action (95% CI: $9.95 to $457.96), mitigating only **134 of 5,025 flagged orders**.

> **Detailed benchmark results:** [Benchmark Report](docs/results/backtest_table.md) | [Full JSON](docs/results/backtest_summary.json)

---

## 🚀 Quickstart

### Prerequisites

- Python 3.11+
- `uv` (recommended) or `pip`
- PostgreSQL 15+ (or use Docker Compose)
- RabbitMQ 3.12+ (or use Docker Compose)
- LLM API keys (Gemini or Groq) — *or use `use_fake_llm=true` for testing*

### Option A: Local Development

```bash
# Clone & enter
git clone <repo-url> && cd control-tower

# Install dependencies
uv sync --dev

# Install pre-commit hooks
uv run pre-commit install

# Configure environment
cp .env.example .env
# Edit .env with your keys: LLM_PROVIDER, GEMINI_API_KEY/GROQ_API_KEY, LANGFUSE_*, DATABASE_URL, RABBITMQ_URL

# Run linting & type checks
uv run ruff check .
uv run mypy .

# Run test suite (fast, data-independent)
uv run pytest tests/test_scaffold.py tests/test_api.py tests/test_sim_events_eval.py -v

# Start API server (port 8000)
uv run uvicorn control_tower.api.main:app --host 0.0.0.0 --port 8000 --reload

# In another terminal: start Streamlit dashboard (port 8501)
uv run streamlit run src/control_tower/dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```

### Option B: Docker Compose (Production-Style)

```bash
# Build and start both services
docker compose up --build

# API:  http://localhost:8000
# Dashboard: http://localhost:8501
# Health check: http://localhost:8000/health

# View logs
docker compose logs -f api
docker compose logs -f dashboard

# Stop
docker compose down
```

---

## 📚 Documentation

| Topic | Link |
|-------|------|
| **Architecture** | [Architecture Guide](docs/architecture.md) |
| **API Reference** | [API Docs](docs/api.md) |
| **ML Pipeline** | [ML Pipeline](docs/ml-pipeline.md) |
| **RAG System** | [RAG System](docs/rag.md) |
| **Optimizer** | [Optimizer](docs/optimizer.md) |
| **Agents & LangGraph** | [Agents](docs/agents.md) |
| **Benchmark Results** | [Benchmark Report](docs/results/backtest_table.md) |
| **Configuration** | [Config Guide](docs/config.md) |
| **Data Sources** | [Data Sources](docs/data-sources.md) |
| **Development Guide** | [Development](docs/development.md) |

---

## 🛠️ Development Commands

```bash
# Linting & formatting
make lint              # ruff check + mypy
make format            # ruff format + ruff check --fix

# Testing
make test              # Full test suite with coverage
uv run pytest tests/test_scaffold.py tests/test_api.py tests/test_sim_events_eval.py -v  # Fast CI subset

# CLI Demos
uv run python -m control_tower.agents.graph        # Full LangGraph workflow demo (mocked LLM)
uv run python -m control_tower.sim.simulator       # Disruption simulator demo
uv run python -m control_tower.eval.benchmark      # Offline evaluation benchmark

# Data & ML Pipeline
make data-check        # Verify raw data file exists
make prepare           # Run data preprocessing (ml.data)
make train             # Run ML training (ml.train)
make index             # Run RAG ingestion + supplier index

# Database (Alembic)
make db-upgrade        # Apply migrations
make db-revision msg="add new table"  # Create new migration

# MLflow UI
make mlflow-ui         # http://localhost:5000

# Docker
make up                # docker compose up --build -d
make down              # docker compose down

# Clean
make clean             # Remove caches, build artifacts
```

---

## 📁 Project Structure

```
control-tower/
├── src/control_tower/       # Main package
│   ├── core/               # Shared utilities: config, logging, LLM client, cache
│   ├── schemas/            # Pydantic models for API, events, database, agents
│   ├── ml/                 # XGBoost training, inference, MLflow integration
│   ├── rag/                # Hybrid RAG: ingest, retrieve (BM25 + Dense + Rerank)
│   ├── mcp_servers/        # FastMCP tools: supplier search, cost estimation
│   ├── optimizer/          # OR-Tools CP-SAT mitigation optimizer
│   ├── agents/             # LangGraph nodes, state, graph, HITL approval gate
│   ├── sim/                # Disruption simulator, scenario generation
│   ├── events/             # RabbitMQ + InMemory event bus, ControlTowerEvent
│   ├── api/                # FastAPI routes, schemas, middleware, error handling
│   ├── dashboard/          # Streamlit operator dashboard
│   ├── eval/               # Offline benchmark: policies, metrics, JSON reports
│   └── prompts/            # Markdown prompt templates (version-controlled)
├── tests/                   # Unit + integration tests (pytest, mocks, FakeLLM)
├── data/                    # Raw/processed data (gitignored)
├── models/                  # Trained models, preprocessors (gitignored)
├── reports/                 # Generated eval reports, SHAP plots (gitignored)
├── docs/                    # Documentation
├── mlruns/                  # MLflow tracking (gitignored)
├── .github/workflows/       # CI/CD pipelines
├── Dockerfile              # Multi-stage uv build
├── docker-compose.yml      # API + Dashboard services
├── pyproject.toml          # Project metadata, deps, tool config
├── uv.lock                 # Locked dependencies
├── Makefile                # Developer shortcuts
├── .env.example            # Environment template
└── README.md               # This file
```

---

## 🧪 Testing Strategy

- **Unit tests** with mocks for all external dependencies (LLM, DB, MQ, RAG)
- **FakeLLM** deterministic stub for LLM-dependent paths (seeded, reproducible)
- **Fixed random seeds** in simulator and benchmark for CI stability
- **No external data/files required** for CI test suite
- **Coverage target**: ≥80% on core modules (`core/`, `schemas/`, `optimizer/`, `agents/`)

```bash
# Run CI subset locally
uv run pytest tests/test_scaffold.py tests/test_llm_and_schemas.py tests/test_optimizer.py tests/test_agents.py tests/test_api.py tests/test_sim_events_eval.py -v
```

---

## 🔒 Security & Compliance

- **No hardcoded secrets** — all via `pydantic-settings` from `.env`
- **Structured JSON logging** with correlation IDs — no `print()` in library code
- **Input validation** on all API endpoints via Pydantic models
- **Untrusted external data** (news, RAG retrieval) never overrides system prompts
- **Dependency locking** via `uv.lock` — reproducible builds
- **Pre-commit hooks** — Ruff, MyPy, formatting enforced before commit

---

## ⚠️ Data Sources & Assumptions (Critical for Interpretation)

| Component | Source | Nature |
|-----------|--------|--------|
| **Order Data (DataCo)** | `DataCoSupplyChainDataset.csv` (Kaggle) | Real retail orders used as proxy for electronic component shipments |
| **Vendor Statistics (USAID SCMS)** | `SCMS_Delivery_History_Dataset.csv` | Real pharmaceutical vendor statistics used as vendor-reliability proxy |
| **Disruption News** | `rag/ingest.py::generate_synthetic_news()` | Hand-written simulated scenarios (53 events); no live news feed |
| **Costs, Penalties, Budgets** | `optimizer/assumptions.py`, `optimizer/options.py` | **Assumptions, not observed facts** — illustrative, not calibrated |
| **Executor Agent** | `agents/nodes.py::executor_node()` | **Simulated** — marks plan `EXECUTED`; no real dispatch |
| **Workflow State** | `agents/state.py`, in-memory `_workflows` dict | **In memory only** — not persisted to PostgreSQL |

> **Before production use:** Calibrate all assumptions in `optimizer/assumptions.py` with real operational data (SLA penalty rates, actual expedite costs, measured delay reductions, supplier capacities, stock availability).

---

## 📄 License

Proprietary — Internal Use Only
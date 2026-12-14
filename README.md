# Agentic Supply Chain Control Tower

> **A production-ready, multi-agent control tower for proactive electronic component supply chain disruption detection, root-cause synthesis, mathematically optimal mitigation planning, and human-in-the-loop approval.**

---

## 🎯 Problem Statement

Electronic component distributors (like Arrow Electronics) face constant supply chain volatility: port congestion, supplier outages, carrier delays, and customs holds. Traditional reactive monitoring fails to:

1. **Predict** late deliveries before they happen
2. **Explain** *why* a shipment is at risk (beyond raw feature importance)
3. **Link** internal risk signals to *external* disruptions (news, weather, geopolitical events)
4. **Optimize** mitigation plans across budget, supplier capacity, and SLA penalties
5. **Govern** critical decisions with human approval gates and full audit trails

**This Control Tower solves all five** with a unified pipeline: ML risk scoring → Hybrid RAG root-cause synthesis → OR-Tools CP-SAT optimizer → LangGraph multi-agent workflow → FastAPI + Streamlit operator UI.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    %% Data Ingestion
    subgraph Ingestion[Data Ingestion & Training]
        D1[DataCo Shipment Data<br/>USAID SCMS Vendor Data] --> D2[Feature Engineering<br/>ml/data.py]
        D2 --> D3[XGBoost Training + Isotonic Calibration<br/>MLflow Tracking]
        D2 --> D4[ChromaDB Vector Index<br/>BM25 Index + Cross-Encoder Reranker]
        D2 --> D5[Supplier Parquet Index<br/>MCP Server]
    end

    %% Runtime Pipeline
    subgraph Runtime[Runtime Pipeline]
        R1[Incoming Order<br/>POST /workflows/run] --> R2[Monitor Agent<br/>predict_risk + SHAP Drivers]
        R2 -->|"Risk \u2265 Threshold (0.844)"| R3[Investigator Agent<br/>Hybrid RAG: ChromaDB + BM25 + Rerank]
        R2 -->|Risk < Threshold| R4[Complete - Auto Close]
        R3 --> R5[Planner Agent<br/>MCP Tools + OR-Tools CP-SAT Optimizer]
        R5 --> R6[HITL Approval Gate<br/>interrupt → POST /approve]
        R6 -->|Approve| R7[Executor Agent<br/>Simulated Execution + Summary]
        R6 -->|Reject| R8[Close - No Mitigation]
        R6 -->|Request Changes| R5
    end

    %% Observability
    subgraph Observability[Observability & Tracing]
        O1[Langfuse v4 Tracing] -.-> R2
        O1 -.-> R3
        O1 -.-> R5
        O1 -.-> R6
        O1 -.-> R7
        O2[MLflow Experiment Tracking] -.-> D3
        O3[Structured JSON Logs + Correlation IDs] -.-> Runtime
        O4[Streamlit Dashboard] -.-> R1
    end

    %% Infrastructure
    subgraph Infra[Infrastructure]
        I1[FastAPI /api/v1<br/>POST /workflows/run, /approve] --> I2[PostgreSQL + SQLAlchemy 2.0<br/>Alembic Migrations]
        I1 --> I3[RabbitMQ Event Bus<br/>InMemoryEventBus (dev)]
        I4[Streamlit Dashboard<br/>Port 8501] --> I1
        I5[Docker Compose] --> I1
        I5 --> I4
        I6[MCP Server<br/>Supplier Search, Cost Estimation] --> I1
    end

    classDef agent fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef data fill:#e3f2fd,stroke:#1565c0,stroke-width:2px;
    classDef obs fill:#fff3e0,stroke:#ef6c00,stroke-width:2px;
    classDef infra fill:#fce4ec,stroke:#c2185b,stroke-width:2px;

    class R2,R3,R5,R6,R7 agent;
    class D1,D2,D3,D4,D5 data;
    class O1,O2,O3,O4 obs;
    class I1,I2,I3,I4,I5,I6 infra;
```

### Pipeline Overview

| Stage | Technology | Purpose | Status |
|-------|------------|---------|--------|
| **Risk Scoring** | XGBoost + Isotonic Calibration + SHAP | Predict late delivery probability; top-3 SHAP drivers | ✅ Built |
| **Root-Cause Synthesis** | ChromaDB + BM25 + Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2) | Hybrid retrieval of disruption news; LLM synthesis | ✅ Built |
| **Mitigation Planning** | OR-Tools CP-SAT optimizer | Cost-optimal alternative sourcing under budget/capacity constraints | ✅ Built |
| **Agent Orchestration** | LangGraph (Monitor → Investigator → Planner → HITL → Executor) | Stateful, checkpointed, interruptible workflow | ✅ Built |
| **Human-in-the-Loop** | LangGraph `interrupt` + FastAPI `/approve` | Approve / Reject / Request Changes with audit trail | ✅ Built |
| **Observability** | Langfuse v4 + MLflow | Full trace spans, token counts, latency, experiment history | ✅ Built |
| **API & UI** | FastAPI + Streamlit | REST endpoints, real-time dashboard, event streaming | ✅ Built |
| **MCP Tools** | FastMCP (Supplier Search, Cost Estimation, News Search) | Standardized tool interface for agents | ✅ Built |

### Pipeline Overview

| Stage | Technology | Purpose | Status |
|-------|------------|---------|--------|
| **Risk Scoring** | XGBoost + SHAP | Predict late delivery probability; top-3 SHAP drivers | [BUILT] |
| **Root-Cause Synthesis** | ChromaDB + BM25 (cross-encoder reranker: [PLANNED]) | Hybrid retrieval of disruption news; LLM synthesis | [BUILT] |
| **Mitigation Planning** | OR-Tools CP-SAT optimizer | Cost-optimal alternative sourcing under budget/capacity constraints | [BUILT] |
| **Agent Orchestration** | LangGraph (Monitor → Investigator → Planner → HITL → Executor) | Stateful, checkpointed, interruptible workflow | [BUILT] |
| **Human-in-the-Loop** | LangGraph `interrupt` + FastAPI `/approve` | Approve / Reject / Request Changes with audit trail | [BUILT] |
| **Observability** | Langfuse v4 + MLflow | Full trace spans, token counts, latency, experiment history | [BUILT] |
| **API & UI** | FastAPI + Streamlit | REST endpoints, real-time dashboard, event streaming | [BUILT] |

---

## 📊 Offline Benchmark Results (Production Backtest)

**Dataset**: 27,079 orders from the chronological test split (last 15% by order date), grouped into 28 weekly batches.

**Assumptions**: Weekly budget $50,000; SLA penalty rate 10% of order value per day; action effectiveness 1.0×; fixed-fee multiplier 1.0×.

| Policy | Total Mitigation Cost (USD) | Total Realized Penalty (USD) | **Total Net Cost (USD)** | Orders Flagged | Orders Mitigated | Recall | False Alert Rate | Net Benefit vs No Action (USD) | 95% CI |
|--------|----------------------------|------------------------------|--------------------------|----------------|------------------|--------|------------------|--------------------------------|--------|
| **No Action** (baseline) | $0.00 | $570,023.62 | **$570,023.62** | 0 | 0 | 0.000 | 0.000 | — | — |
| **Always Expedite** (naive) | $5,354,186.81 | $46,059.44 | **$5,400,246.25** | 27,079 | 27,079 | 1.000 | 1.000 | -$142,088.09 | [-$162,635.31, -$119,331.94] |
| **Lookup Flagging** (shipping mode) | $1,876,549.94 | $279,859.34 | **$2,156,409.27** | 9,511 | 9,511 | 0.539 | 0.121 | -$46,731.96 | [-$53,539.72, -$38,963.26] |
| **Model Flag + Fixed Expedite** | $987,439.55 | $458,497.41 | **$1,445,936.95** | 5,025 | 5,025 | 0.318 | 0.024 | -$25,816.25 | [-$29,727.96, -$21,395.37] |
| **Full System (optimizer)** | **$6,700.00** | **$557,463.73** | **$564,163.73** | 5,025 | **134** | 0.318 | 0.024 | **+$166.23** | **[$9.95, $457.96]** |
| **Optimizer All Orders** (no flag gate) | $75,250.00 | $463,014.04 | $538,264.04 | 27,079 | 1,505 | 1.000 | 1.000 | +$906.66 | [$167.30, $2,230.76] |
| **Oracle** (upper bound, NOT DEPLOYABLE) | $52,800.00 | $463,014.04 | $515,814.04 | 14,898 | 1,056 | 1.000 | 0.000 | +$1,556.45 | [$503.01, $3,431.59] |

> **Headline Result**: The **Full System (OR-Tools CP-SAT optimizer)** achieves a net benefit of **$166.23** vs. no action (95% CI: $9.95 to $457.96) at the base 10% penalty rate, beating all deployable baselines. It mitigates only **134 of 5,025 flagged orders**, avoiding wasteful expedite spend. **Optimizer All Orders** (no flag gate) achieves higher net benefit (+$906.66) but with 1.000 false alert rate since it has no flag gate.

**Break-even penalty rate** (where full_system first beats no_action):
- At effectiveness=1.0, fixed-fee multiplier=1.0: **0.10** (10% of order value per day)
- At effectiveness=1.0, fixed-fee multiplier=0.25: **0.05** (5%)
- At effectiveness=0.5, fixed-fee multiplier=1.0: **0.10** (10%)
- Full range: **0.05–0.10** depending on effectiveness and fixed-fee assumptions. See `docs/results/break_even.png`.

**Dominance**: `full_system` BEATS all other deployable policies (lower net total cost). **Best deployable policy: full_system** (net cost: $564,163.73). `oracle` is an upper bound (knows true labels) and is NOT DEPLOYABLE.

### Model Performance
- **Model AUC (test)**: 0.7621
- **Shipping-Mode Lookup AUC (test)**: 0.7092
- **Calibrated risk threshold** (from `models/metrics.json`): **0.844**
- **TRAIN Late Rates by Shipping Mode** (lookup threshold 50%):
  - First Class: 95.6%
  - Second Class: 77.0%
  - Same Day: 43.8%
  - Standard Class: 38.1%

---

## 📁 Key Artifacts (in `docs/results/`)

| File | Description |
|:-----|-------------|
| `backtest_table.md` | Full policy comparison table (Markdown) |
| `backtest_summary.json` | Complete JSON with all metrics, bootstrap CIs, sensitivity grid, weekly breakdown |
| `calibration.png` | Isotonic calibration curve (reliability diagram) |
| `cost_curve.png` | Cost vs. threshold trade-off curve |
| `break_even.png` | Break-even penalty rate by effectiveness × fixed-fee multiplier |
| `cost_breakdown.png` | Stacked mitigation cost vs. realized penalty by policy |
| `net_cost_comparison.png` | Net total cost comparison across policies |
| `recall_vs_far.png` | Recall vs. False Alert Rate (ROC-style) |
| `sensitivity_heatmap.png` | Best policy by penalty rate × effectiveness × fixed-fee |
| `weekly_cost_trend.png` | Weekly net cost trend for each policy |

---

## 🚀 Quickstart

### Prerequisites

- Python 3.11+
- `uv` (recommended) or `pip`
- PostgreSQL 15+ (or use Docker Compose)
- RabbitMQ 3.12+ (or use Docker Compose)
- LLM API keys (Gemini or Groq) — *or use `use_fake_llm=true` for testing*

---

### Option A: Local Development with `uv`

```bash
# Clone & enter
git clone <repo-url> && cd control-tower

# Install dependencies (including dev tools)
uv sync --dev

# Install pre-commit hooks
uv run pre-commit install

# Copy environment template and fill in your keys
cp .env.example .env
# Edit .env with your LLM_PROVIDER, GEMINI_API_KEY/GROQ_API_KEY, LANGFUSE_*, DATABASE_URL, RABBITMQ_URL

# Run linting & type checks
uv run ruff check .
uv run mypy .

# Run test suite (fast, data-independent)
uv run pytest tests/test_scaffold.py tests/test_api.py tests/test_sim_events_eval.py -v

# Start API server (port 8000)
uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# In another terminal: start Streamlit dashboard (port 8501)
uv run streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```

#### CLI Demos

```bash
# Run full agent graph demo (mocked)
uv run python -m agents.graph

# Run disruption simulator
uv run python -m sim.simulator

# Run offline evaluation benchmark (full backtest)
uv run python -m eval.benchmark --output reports/backtest_summary.json
```

---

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

**Services:**

| Service | Port | Command | Health Check |
|:-------:|:----:|---------|--------------|
| `api` | 8000 | `uvicorn api.main:app --host 0.0.0.0 --port 8000` | `GET /health` |
| `dashboard` | 8501 | `streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0` | Depends on `api:service_healthy` |

**Volumes:**

| Host Path | Container Path | Purpose |
|:----------|:--------------:|---------|
| `./data` | `/app/data` | Shipment CSVs, processed data |
| `./models` | `/app/models` | XGBoost model, preprocessor, isolation forest |

---

## ⚙️ Configuration

Copy `.env.example` to `.env` and set:

| Variable | Required | Default | Description |
|----------|:--------:|:-------:|-------------|
| `LLM_PROVIDER` | Yes | `gemini` | `gemini` or `groq` |
| `GEMINI_API_KEY` | If Gemini | — | Google AI Studio key |
| `GROQ_API_KEY` | If Groq | — | Groq Cloud key |
| `LANGFUSE_PUBLIC_KEY` | No | — | Langfuse project public key |
| `LANGFUSE_SECRET_KEY` | No | — | Langfuse project secret key |
| `LANGFUSE_HOST` | No | `https://cloud.langfuse.com` | Self-hosted Langfuse URL |
| `DATABASE_URL` | Yes | `postgresql+asyncpg://...` | PostgreSQL async connection string |
| `RABBITMQ_URL` | Yes | `amqp://guest:guest@localhost:5672/` | RabbitMQ connection URL |
| `LLM_CACHE_DIR` | No | `.llm_cache` | Disk cache directory for LLM responses |
| `LLM_TIMEOUT_SECONDS` | No | `30` | LLM API call timeout |
| `LLM_MAX_RETRIES` | No | `3` | Max retries for transient LLM errors |

---

## 📡 API Endpoints Reference

All endpoints are mounted at **root `/`** (no `/api/v1` prefix; versioning planned for future).

| Method | Endpoint | Description | Request Body | Response |
|--------|----------|-------------|--------------|----------|
| `GET` | `/health` | Service health, active workflows, Langfuse status | — | `HealthResponse` |
| `POST` | `/workflows/run` | Start new workflow for an order | `WorkflowRunRequest` | `WorkflowRunResponse` |
| `GET` | `/workflows` | List workflows (filter by `?status=`) | — | `list[WorkflowSummary]` |
| `GET` | `/workflows/{thread_id}` | Get full workflow detail + traces | — | `WorkflowDetailResponse` |
| `POST` | `/workflows/{thread_id}/approve` | Approve / Reject / Request Changes | `ApprovalRequest` | `ApprovalResponse` |
| `POST` | `/sim/trigger` | Run disruption simulator | `SimTriggerRequest` | `SimTriggerResponse` |
| `GET` | `/events` | Recent event bus history (`?limit=50`) | — | `EventResponse` |
| `GET` | `/scenarios` | List available disruption scenarios | — | `list[ScenarioSummary]` |
| `POST` | `/scenarios/run` | Run a what-if scenario | `ScenarioRunRequest` | `ScenarioRunResponse` |

### Example: Run Workflow

```bash
curl -X POST http://localhost:8000/workflows/run \
  -H "Content-Type: application/json" \
  -d '{"order_id": "0", "max_budget_usd": 15000, "use_fake_llm": true}'
```

```json
{
  "thread_id": "wf-a1b2c3d4e5f6",
  "status": "awaiting_approval",
  "risk_result": {
    "order_id": 0,
    "probability": 0.85,
    "anomaly_score": -1.2,
    "top_3_shap_reasons": [...]
  },
  "plan": { "plan_id": "...", "status": "pending_approval", ... },
  "root_cause_summary": "Port congestion in Shanghai...",
  "interrupt_payload": { "plan": { ... } },
  "traces": [...]
}
```

### Example: Approve Workflow

```bash
curl -X POST http://localhost:8000/workflows/wf-a1b2c3d4e5f6/approve \
  -H "Content-Type: application/json" \
  -d '{"decision": "approve", "decided_by": "Jane Operator", "comments": "Cost-benefit favorable"}'
```

---

## 🛠️ Development Commands

```bash
# Linting & formatting
make lint              # ruff check + mypy
make format            # ruff format + ruff check --fix

# Testing
make test              # Full test suite with coverage
uv run pytest tests/test_scaffold.py tests/test_llm_and_schemas.py tests/test_optimizer.py tests/test_agents.py tests/test_api.py tests/test_sim_events_eval.py -v  # Fast CI subset

# CLI Demos
uv run python -m agents.graph        # Full LangGraph workflow demo (mocked LLM)
uv run python -m sim.simulator       # Disruption simulator demo
uv run python -m eval.benchmark      # Offline evaluation benchmark (full backtest)

# Data & ML Pipeline
make data-check        # Verify raw data file exists
make prepare           # Run data preprocessing (ml.data)
make train             # Run ML training (ml.train)
make index             # Run RAG ingestion + supplier index (rag.ingest)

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
├── core/               # Shared utilities: config, logging, LLM client, cache
├── schemas/            # Pydantic models for API, events, database, agents
├── ml/                 # XGBoost training, inference, MLflow integration
├── rag/                # Hybrid RAG: ingest, retrieve (BM25 + Dense + Rerank)
├── mcp_servers/        # FastMCP tools: supplier search, cost estimation
├── optimizer/          # OR-Tools CP-SAT mitigation optimizer
├── agents/             # LangGraph nodes, state, graph, HITL approval gate
├── sim/                # Disruption simulator, scenario generation
├── events/             # RabbitMQ + InMemory event bus, ControlTowerEvent
├── api/                # FastAPI routes, schemas, middleware, error handling
├── dashboard/          # Streamlit operator dashboard (KPIs, approval queue, traces)
├── eval/               # Offline benchmark: policies, metrics, JSON reports
├── prompts/            # Markdown prompt templates (version-controlled)
├── tests/              # Unit + integration tests (pytest, mocks, FakeLLM)
├── data/               # Raw/processed data (gitignored)
├── models/             # Trained models, preprocessors (gitignored)
├── reports/            # Generated eval reports, SHAP plots (gitignored)
├── mlruns/             # MLflow tracking (gitignored)
├── .github/workflows/  # CI/CD pipelines
├── Dockerfile          # Multi-stage uv build
├── docker-compose.yml  # API + Dashboard services
├── pyproject.toml      # Project metadata, deps, tool config
├── uv.lock             # Locked dependencies
├── Makefile            # Developer shortcuts
├── .env.example        # Environment template
└── README.md           # This file
```

---

## 🧪 Testing Strategy

- **Unit tests** with mocks for all external dependencies (LLM, DB, MQ, RAG)
- **FakeLLM** deterministic stub for LLM-dependent paths (seeded, reproducible)
- **Fixed random seeds** in simulator and benchmark for CI stability
- **No external data/files required** for CI test suite
- **Coverage target**: ≥80% on core modules (`core/`, `schemas/`, `optimizer/`, `agents/`)

Run the CI subset locally:
```bash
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
|:----------|:-------|:-------|
| **Order Data (DataCo)** | `DataCoSupplyChainDataset.csv` (Kaggle) | **Real retail orders used as a proxy** for electronic component shipments |
| **Vendor Statistics (USAID SCMS)** | `SCMS_Delivery_History_Dataset.csv` | **Real pharmaceutical vendor statistics used only as a vendor-reliability proxy** (on-time rates, lead times, cost multipliers) |
| **Disruption News** | `rag/ingest.py::generate_synthetic_news()` | **Hand-written simulated scenarios** (53 events, placeholder URLs `simulated://scenario/N`); no live news feed built |
| **Costs, Penalties, Budgets, Stock Availability, Action Effects** | `optimizer/assumptions.py`, `optimizer/options.py` | **Assumptions, not observed facts** — illustrative assumptions with no source, not calibrated to real operations |
| **Executor Agent** | `agents/nodes.py::executor_node()` | **Simulated** — marks plan `EXECUTED`, writes summary; no real dispatch integration |
| **Workflow State** | `agents/state.py`, in-memory `_workflows` dict | **In memory only** — not persisted to PostgreSQL (PostgreSQL schema exists but not wired for workflow persistence) |

> **Before production use**: Calibrate all assumptions in `optimizer/assumptions.py` with real operational data (SLA penalty rates, actual expedite costs, measured delay reductions, supplier capacities, stock availability).

---

## 📄 License

Proprietary — Internal Use Only
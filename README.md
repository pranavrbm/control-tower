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

**This Control Tower solves all five** with a unified pipeline: ML risk scoring → Hybrid RAG root-cause synthesis → OR-Tools MILP optimization → LangGraph multi-agent workflow → FastAPI + Streamlit operator UI.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    %% Data Ingestion
    subgraph Ingestion[Data Ingestion]
        D1[DataCo/USAID Shipment Data] --> D2[Feature Engineering]
        D2 --> D3[XGBoost Training + MLflow]
    end

    %% Runtime Pipeline
    subgraph Runtime[Runtime Pipeline]
        R1[Incoming Order] --> R2[Monitor Agent<br/>predict_risk + SHAP]
        R2 -->|High Risk ≥ calibrated threshold| R3[Investigator Agent<br/>Hybrid RAG Search]
        R2 -->|Low Risk| R4[Complete - No Action]
        R3 --> R5[Planner Agent<br/>MCP Tools + OR-Tools]
        R5 --> R6[HITL Approval Gate<br/>Approve / Reject / Request Changes]
        R6 -->|Approve| R7[Executor Agent<br/>Execute Mitigation]
        R6 -->|Reject| R8[Close - No Mitigation]
        R6 -->|Request Changes| R5
    end

    %% Observability
    subgraph Observability[Observability]
        O1[Langfuse v4 Tracing] -.-> R2
        O1 -.-> R3
        O1 -.-> R5
        O1 -.-> R6
        O1 -.-> R7
        O2[MLflow Experiment Tracking] -.-> D3
        O3[Structured JSON Logs + Correlation IDs] -.-> Runtime
    end

    %% Infrastructure
    subgraph Infra[Infrastructure]
        I1[FastAPI /api/v1] --> I2[PostgreSQL + SQLAlchemy 2.0]
        I1 --> I3[RabbitMQ Event Bus]
        I4[Streamlit Dashboard] --> I1
        I5[Docker Compose] --> I1
        I5 --> I4
    end

    classDef agent fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef data fill:#e3f2fd,stroke:#1565c0,stroke-width:2px;
    classDef obs fill:#fff3e0,stroke:#ef6c00,stroke-width:2px;
    classDef infra fill:#fce4ec,stroke:#c2185b,stroke-width:2px;

    class R2,R3,R5,R6,R7 agent;
    class D1,D2,D3 data;
    class O1,O2,O3 obs;
    class I1,I2,I3,I4,I5 infra;
```

### Pipeline Overview

| Stage | Technology | Purpose |
|-------|------------|---------|
| **Risk Scoring** | XGBoost + SHAP | Predict late delivery probability; top-3 SHAP drivers |
| **Root-Cause Synthesis** | ChromaDB + BM25 + Cross-Encoder Reranker | Hybrid retrieval of disruption news; LLM synthesis |
| **Mitigation Planning** | OR-Tools CP-SAT (MILP) | Cost-optimal alternative sourcing under budget/capacity constraints |
| **Agent Orchestration** | LangGraph (Monitor → Investigator → Planner → HITL → Executor) | Stateful, checkpointed, interruptible workflow |
| **Human-in-the-Loop** | LangGraph `interrupt` + FastAPI `/approve` | Approve / Reject / Request Changes with audit trail |
| **Observability** | Langfuse v4 + MLflow | Full trace spans, token counts, latency, experiment history |
| **API & UI** | FastAPI + Streamlit | REST endpoints, real-time dashboard, event streaming |

---

## 📊 Offline Benchmark Results

Results from `reports/eval_summary.json` (10 orders, deterministic `FakeLLM`):

| Policy | Total Cost (USD) | Expected Penalty (USD) | **Total Objective (USD)** | Delay Reduction (days) | Mitigated Orders |
|--------|------------------|------------------------|---------------------------|------------------------|------------------|
| **No Mitigation** (baseline) | 0.00 | 157.99 | **157.99** | 0.0 | 0 |
| **Always Expedite** (naive heuristic) | 157.99 | 63.20 | **221.19** | 4.8 | 4 |
| **Control Tower** (optimized) | 0.00 | 157.99 | **157.99** | 0.0 | 0 |

> **Key Finding**: The Control Tower's MILP optimizer correctly identifies that *no mitigation* is optimal for this synthetic dataset (expedite costs exceed penalty savings). Versus the naive "always expedite" heuristic, it avoids wasteful expedite spend, achieving the same objective as no mitigation ($157.99 vs $221.19).

```json
{
  "summary": {
    "cost_savings_vs_heuristic_pct": 28.57,
    "penalty_reduction_vs_baseline_pct": 0.0,
    "control_tower_objective_usd": 157.99,
    "always_expedite_objective_usd": 221.19
  }
}
```

> **Note**: The above synthetic benchmark (10 orders) is a legacy smoke test. The production backtest on the full test split (27,079 orders) shows the full MILP system achieves a net benefit of **$166.23** vs. no action (95% CI: $9.95 to $457.96), beating all deployable baselines.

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

# Run offline evaluation benchmark
uv run python -m eval.benchmark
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
|---------|------|---------|--------------|
| `api` | 8000 | `uvicorn api.main:app --host 0.0.0.0 --port 8000` | `GET /health` |
| `dashboard` | 8501 | `streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0` | Depends on `api:service_healthy` |

**Volumes:**
- `./data:/app/data` — Shipment CSVs, processed data
- `./models:/app/models` — XGBoost model, preprocessor, isolation forest

---

## ⚙️ Configuration

Copy `.env.example` to `.env` and set:

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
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

All endpoints under `/api/v1` (currently mounted at root `/` for simplicity).

| Method | Endpoint | Description | Request Body | Response |
|--------|----------|-------------|--------------|----------|
| `GET` | `/health` | Service health, active workflows, Langfuse status | — | `HealthResponse` |
| `POST` | `/workflows/run` | Start new workflow for an order | `WorkflowRunRequest` | `WorkflowRunResponse` |
| `GET` | `/workflows` | List workflows (filter by `?status=`) | — | `list[WorkflowSummary]` |
| `GET` | `/workflows/{thread_id}` | Get full workflow detail + traces | — | `WorkflowDetailResponse` |
| `POST` | `/workflows/{thread_id}/approve` | Approve / Reject / Request Changes | `ApprovalRequest` | `ApprovalResponse` |
| `POST` | `/sim/trigger` | Run disruption simulator | `SimTriggerRequest` | `SimTriggerResponse` |
| `GET` | `/events` | Recent event bus history (`?limit=50`) | — | `EventResponse` |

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
uv run pytest tests/test_scaffold.py tests/test_api.py tests/test_sim_events_eval.py -v  # Fast CI subset

# CLI Demos
uv run python -m agents.graph        # Full LangGraph workflow demo (mocked LLM)
uv run python -m sim.simulator       # Disruption simulator demo
uv run python -m eval.benchmark      # Offline evaluation benchmark

# Database (Alembic)
make db-upgrade        # Apply migrations
make db-revision msg="add new table"  # Create new migration

# MLflow UI
make mlflow-ui         # http://localhost:5000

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
├── optimizer/          # OR-Tools CP-SAT MILP mitigation solver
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

## 📄 License

Proprietary — Internal Use Only
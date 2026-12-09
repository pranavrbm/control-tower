# Agentic Supply Chain Control Tower

A multi-agent, human-in-the-loop control tower for electronic component distribution. Modeled on Arrow Electronics: predictive lead time, BOM risk exposure, scenario planning, and qualified alternatives.

## Features

- **Predictive Lead Time**: XGBoost models predict late deliveries
- **Explainability**: SHAP values explain prediction drivers
- **Disruption Intelligence**: Hybrid RAG (ChromaDB + BM25 + Cross-Encoder) links delays to external disruptions
- **Mitigation Planning**: OR-Tools recommends cost-optimized alternative sourcing plans
- **Human-in-the-Loop**: LangGraph agents with approval gates for critical decisions
- **Observability**: Langfuse tracing, MLflow experiment tracking

## Stack

- **ML**: XGBoost, SHAP, MLflow, scikit-learn
- **Agents**: LangGraph, MCP Python SDK
- **RAG**: ChromaDB, rank_bm25, sentence-transformers, cross-encoder reranker
- **Optimization**: OR-Tools (CP-SAT)
- **API**: FastAPI, PostgreSQL (SQLAlchemy 2.0 + Alembic), RabbitMQ
- **Dashboard**: Streamlit
- **Observability**: Langfuse
- **Infra**: Docker Compose

## Quick Start

```bash
# Install dependencies
make install

# Install pre-commit hooks
make pre-commit

# Run linting and type checks
make lint

# Run tests
make test

# Start API server
make run-api

# Start Dashboard
make run-ui
```

## Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Required environment variables:
- `LLM_PROVIDER` - LLM provider (google, groq, openai)
- `GEMINI_API_KEY` / `GROQ_API_KEY` - LLM API keys
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` - Observability
- `DATABASE_URL` - PostgreSQL connection string
- `RABBITMQ_URL` - RabbitMQ connection string

## Project Structure

```
control-tower/
├── core/           # Shared utilities, config, logging, LLM client
├── schemas/        # Pydantic models for API, events, database
├── ml/             # ML models, training, inference, MLflow integration
├── rag/            # Hybrid RAG pipeline (vector + keyword + rerank)
├── mcp_servers/    # MCP server implementations
├── optimizer/      # OR-Tools optimization models
├── agents/         # LangGraph agent definitions
├── sim/            # Supply chain simulation and scenario planning
├── events/         # Event-driven architecture (RabbitMQ consumers/producers)
├── api/            # FastAPI routes and middleware
├── dashboard/      # Streamlit dashboard
├── eval/           # Evaluation harnesses for models and agents
├── prompts/        # Prompt templates (Markdown)
├── tests/          # Unit and integration tests
├── docs/           # Documentation
├── data/           # Data files (gitignored)
├── reports/        # Generated reports (gitignored)
└── mlruns/         # MLflow runs (gitignored)
```

## Development

```bash
# Format code
make format

# Run all checks
make check

# Database migrations
make db-upgrade
make db-revision msg="add new table"

# MLflow UI
make mlflow-ui
```

## License

Proprietary - Internal Use Only
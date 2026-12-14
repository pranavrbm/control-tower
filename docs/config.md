# Configuration Guide

> Complete configuration reference for the Control Tower.

---

## Environment Variables

### Required

| Variable | Description | Example |
|----------|-------------|---------|
| `LLM_PROVIDER` | LLM provider: `gemini` or `groq` | `gemini` |
| `GEMINI_API_KEY` | Google Gemini API key | `sk-...` |
| `GROQ_API_KEY` | Groq Cloud API key | `gsk_...` |
| `DATABASE_URL` | PostgreSQL async connection string | `postgresql+asyncpg://user:pass@localhost:5432/control_tower` |
| `RABBITMQ_URL` | RabbitMQ connection URL | `amqp://guest:guest@localhost:5672/` |

### Optional

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `gemini` | `gemini` or `groq` |
| `GEMINI_API_KEY` | — | Required if `LLM_PROVIDER=gemini` |
| `GROQ_API_KEY` | — | Required if `LLM_PROVIDER=groq` |
| `LANGFUSE_PUBLIC_KEY` | — | Langfuse project public key |
| `LANGFUSE_SECRET_KEY` | — | Langfuse project secret key |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Self-hosted Langfuse URL |
| `DATABASE_URL` | `postgresql+asyncpg://...` | PostgreSQL async connection string |
| `RABBITMQ_URL` | `amqp://guest:guest@localhost:5672/` | RabbitMQ connection URL |
| `LLM_CACHE_DIR` | `.llm_cache` | Disk cache directory for LLM responses |
| `LLM_TIMEOUT_SECONDS` | `30` | LLM API call timeout |
| `LLM_MAX_RETRIES` | `3` | Max retries for transient LLM errors |

---

## Configuration File (`.env`)

```bash
# LLM Provider Configuration
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here

# Langfuse Observability (optional)
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com

# Database
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/control_tower

# Messaging
RABBITMQ_URL=amqp://guest:guest@localhost:5672/

# LLM Cache and Retry Configuration
LLM_CACHE_DIR=.llm_cache
LLM_TIMEOUT_SECONDS=30
LLM_MAX_RETRIES=3
```

---

## Core Configuration (`core/config.py`)

### Settings Class
```python
class Settings(BaseSettings):
    llm_provider: str = "gemini"
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    database_url: str = "postgresql+asyncpg://..."
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    llm_cache_dir: Path = Path(".llm_cache")
    llm_timeout_seconds: int = 30
    llm_max_retries: int = 3
```

### Risk Threshold
```python
DEFAULT_RISK_THRESHOLD = 0.8444  # From models/metrics.json
```

Loaded from `models/metrics.json` → `optimal_threshold`

---

## ML Configuration

### Training (`ml/train.py`)
```python
XGBOOST_PARAMS = {
    "tree_method": "hist",  # "gpu_hist" for GPU
    "device": "cuda" if GPU else "cpu",
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "early_stopping_rounds": 50,
}
```

### Calibration
- **Primary**: IsotonicRegression (`out_of_bounds="clip"`)
- **Fallback**: LogisticRegression (Platt scaling)

### Threshold Selection
```python
# Cost-based break-even
c_miss = compute_c_miss_from_train()
c_false = 10.0
break_even = c_false / (c_miss + c_false)

# Capacity-aware threshold
threshold = max(break_even, capacity_quantile)
```

### SHAP
- `shap.TreeExplainer` on underlying XGBoost Booster
- Top 3 features by |SHAP value|
- Fallback: XGBoost feature importance (gain)

---

## RAG Configuration

### Models
| Component | Model | Purpose |
|-----------|-------|---------|
| Embedding | `all-MiniLM-L6-v2` | Dense embeddings (384 dim) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranking |
| BM25 | `rank_bm25.BM25Okapi` | Lexical search |

### Paths
```python
CHROMA_DB_PATH = Path("data/processed/chroma_db")
BM25_INDEX_PATH = Path("data/processed/bm25_index.pkl")
NEWS_CSV_PATH = Path("data/processed/news.csv")
CHROMA_COLLECTION_NAME = "supply_chain_news"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

### Device
```python
def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
```

---

## Optimizer Configuration

### Assumptions (`optimizer/assumptions.py`)
```python
SLA_PENALTY_RATE_PER_DAY = 0.10  # 10% of order value/day
C_FALSE_DEFAULT = 10.0  # False alarm cost ($)
REVIEW_CAPACITY_SHARE = 0.20  # 20% review capacity

EXPEDITE_FIXED_FEE_USD = 150.0
EXPEDITE_VARIABLE_RATE = 0.20
EXPEDITE_DELAY_REDUCTION_DAYS = 3.0
EXPEDITE_CONFIDENCE = 0.85

ALTERNATE_SUPPLIER_FIXED_FEE_USD = 1000.0
ALTERNATE_ROUTE_FIXED_FEE_USD = 200.0
ALTERNATE_ROUTE_VARIABLE_RATE = 0.12
ALTERNATE_ROUTE_DELAY_REDUCTION_DAYS = 5.0

INVENTORY_REALLOCATION_FIXED_FEE_USD = 50.0
INVENTORY_REALLOCATION_DELAY_REDUCTION_DAYS = 2.0

C_FALSE_DEFAULT = 10.0
REVIEW_CAPACITY_SHARE = 0.20
```

### CP-SAT Scaling
```python
COST_SCALE = 100  # USD → cents
DELAY_SCALE = 100  # Days → hundredths
```

### Solver Parameters
```python
solver.parameters.max_time_in_seconds = 30.0
solver.parameters.num_search_workers = 8
solver.parameters.log_search_progress = False
```

---

## RAG Configuration

### Embedding
```python
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
```

### Reranker
```python
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
DEFAULT_K = 5
```

### ChromaDB
```python
CHROMA_DB_PATH = Path("data/processed/chroma_db")
CHROMA_COLLECTION_NAME = "supply_chain_news"
```

### BM25
```python
BM25_INDEX_PATH = Path("data/processed/bm25_index.pkl")
NEWS_CSV_PATH = Path("data/processed/news.csv")
BM25_INDEX_PATH = Path("data/processed/bm25_index.pkl")
```

### RRF Parameters
```python
RRF_K = 60
DEFAULT_K = 5
```

---

## LLM Configuration

### Providers
```python
LLM_PROVIDER = "gemini"  # or "groq"
GEMINI_API_KEY = "..."
GROQ_API_KEY = "..."
```

### LLM Settings
```python
LLM_TIMEOUT_SECONDS = 30
LLM_MAX_RETRIES = 3
LLM_CACHE_DIR = ".llm_cache"
```

### Fake LLM (Testing)
```bash
# Use deterministic fake LLM for testing
use_fake_llm=true
```

---

## Database Configuration

### PostgreSQL
```python
DATABASE_URL = "postgresql+asyncpg://user:pass@localhost:5432/control_tower"
```

### Alembic Migrations
```bash
make db-upgrade          # Apply migrations
make db-revision msg="add new table"  # Create migration
```

### Alembic Config (`alembic.ini`)
```ini
[alembic]
script_location = alembic
prepend_sys_path = .
version_path_separator = os

[post_write_hooks]
hooks = ruff_format
ruff_format.type = console_scripts
ruff_format.entrypoint = ruff
ruff_format.options = format --check
```

---

## RabbitMQ Configuration

```python
RABBITMQ_URL = "amqp://guest:guest@localhost:5672/"
```

### Event Types
```python
class ControlTowerEvent(BaseModel):
    event_id: str
    event_type: Literal[
        "workflow.started",
        "workflow.completed",
        "workflow.paused",
        "workflow.error",
        "order.disrupted",
        "risk.assessed",
        "plan.created",
        "plan.approved",
        "plan.rejected",
        "plan.executed",
    ]
    order_id: str
    payload: dict
    timestamp: datetime
```

---

## LLM Configuration

### Providers
```python
LLM_PROVIDER = "gemini"  # or "groq"
GEMINI_API_KEY = "..."
GROQ_API_KEY = "..."
```

### Models
| Provider | Model |
|----------|-------|
| Gemini | `gemini-1.5-pro` |
| Groq | `llama-3.1-70b-versatile` |

### Settings
```python
LLM_TIMEOUT_SECONDS = 30
LLM_MAX_RETRIES = 3
LLM_CACHE_DIR = ".llm_cache"
```

### Fake LLM (Testing)
```python
from control_tower.core.llm import FakeLLM

fake_llm = FakeLLM()
# Deterministic responses for testing
```

---

## LLM Cache

```python
LLM_CACHE_DIR = ".llm_cache"
```

### Cache Behavior
- **Key**: `hash(system_prompt + user_prompt + schema)`
- **TTL**: No expiration (manual cleanup)
- **Invalidation**: Delete `.llm_cache/` directory

---

## Docker Configuration

### Environment Variables
```yaml
environment:
  - CONTROL_TOWER_API_URL=http://localhost:8000
```

### Docker Compose
```yaml
services:
  api:
    environment:
      - CONTROL_TOWER_API_URL=http://localhost:8000
    volumes:
      - ./data:/app/data:ro
      - ./models:/app/models:ro
```

---

## Logging Configuration

```python
import structlog

structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(),
    ],
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)
```

### Log Format
```json
{
  "timestamp": "2024-01-15T10:30:00.123Z",
  "level": "info",
  "logger": "control_tower.agents.nodes",
  "message": "Monitor agent completed",
  "correlation_id": "wf-a1b2c3d4",
  "order_id": "0",
  "duration_ms": 125
}
```

---

## Feature Flags

```python
# Feature flags (environment variables)
USE_FAKE_LLM = false  # Use FakeLLM for testing
ENABLE_LANGFUSE = true  # Enable Langfuse tracing
ENABLE_MLFLOW = false  # Enable MLflow tracking
ENABLE_RABBITMQ = true  # Use RabbitMQ (vs InMemoryEventBus)
```

---

## Related Documentation

- [Architecture](architecture.md) - System overview
- [ML Pipeline](ml-pipeline.md) - Training pipeline
- [RAG System](rag.md) - Hybrid retrieval
- [Optimizer](optimizer.md) - CP-SAT optimizer
- [Agents](agents.md) - Agent workflow
- [API Reference](api.md) - API endpoints
- [Development](development.md) - Development guide
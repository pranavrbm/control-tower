# RAG System Documentation

> Hybrid Retrieval-Augmented Generation system for supply chain disruption news retrieval.

---

## Overview

The RAG system combines **lexical search (BM25)** with **dense vector search (ChromaDB)** using **Reciprocal Rank Fusion (RRF)** and **cross-encoder reranking** for high-precision disruption news retrieval.

---

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Query     │────►│  BM25 Search  │     ┌───────────┐  │
│             │     │  (Lexical)    │     │  ChromaDB  │  │
│             │     └──────┬────────┘     │  (Dense)   │  │
└─────────────┘            │              └─────┬──────┘  │
                           │                    │         │
                    ┌──────▼────────────────────▼─────────┐
                    │      Reciprocal Rank Fusion (RRF)   │
                    │         k=60, top 20 candidates     │
                    └──────────────────┬──────────────────┘
                                       │
                    ┌──────────────────▼──────────────────┐
                    │     Cross-Encoder Reranker           │
                    │  ms-marco-MiniLM-L-6-v2              │
                    │  Top 5 → relevance_score             │
                    └──────────────────────────────────────┘
```

---

## Components

### 1. BM25 Lexical Search (`rag/retrieve.py::bm25_search`)
- **Index**: `rank_bm25.BM25Okapi` on tokenized title + summary
- **Storage**: `data/processed/bm25_index.pkl`
- **Filtering**: Region/country filtering via metadata

### 2. Dense Vector Search (`rag/retrieve.py::vector_search`)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector DB**: ChromaDB (cosine similarity)
- **Collection**: `supply_chain_news`
- **Persistence**: `data/processed/chroma_db/`

### 3. Reciprocal Rank Fusion (RRF)
```python
def reciprocal_rank_fusion(vector_results, bm25_results, k=60):
    # RRF score = sum(1 / (k + rank_i))
    # Combines rankings from both systems
```

### 4. Cross-Encoder Reranking (`rag/retrieve.py::rerank_results`)
- **Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Input**: (query, document_text) pairs
- **Output**: Normalized relevance score [0, 1]
- **Top K**: 5 results returned

---

## Ingestion Pipeline (`rag/ingest.py`)

### Pipeline Steps

```bash
# Run ingestion
make index
# Or directly:
uv run python -m rag.ingest
```

### Steps
1. **Load/Generate News**: CSV or synthetic generation (53 events)
2. **Embedding**: `all-MiniLM-L6-v2` on `title + summary`
3. **ChromaDB**: Store embeddings + metadata
4. **BM25 Index**: Build on tokenized `title + summary`
5. **Save**: ChromaDB persistence + BM25 pickle

### Synthetic News (53 events)
- **Types**: Port congestion, weather, geopolitical, supplier issues, demand spikes
- **Regions**: East Asia, Southeast Asia, North America, Europe, Middle East, etc.
- **Severity**: Low, Medium, High, Critical
- **Metadata**: title, summary, event_type, severity, regions, countries, ports, source

### Ingestion Code
```python
from control_tower.rag.ingest import ingest_news

# Force rebuild
ingested, embedded = ingest_news(force_rebuild=True)

# Check status
ingested, embedded = ingest_news(force_rebuild=False)
# Returns (count, count) if already exists
```

### News CSV Format
```csv
event_id,title,summary,event_type,severity,affected_countries,affected_regions,affected_ports,published_at,source_url,source_name,relevance_score,extracted_at
uuid,"Port Congestion","Shanghai port suspended...","PORT_CONGESTION","CRITICAL","China","East Asia","Shanghai","2024-01-15","simulated://scenario/1","Simulated scenario library",1.0,"2024-01-15T00:00:00"
```

---

## Retrieval API

### Search Function
```python
from control_tower.rag.retrieve import search_news

results = search_news(query="port congestion Shanghai", region="East Asia", k=5)
# Returns List[NewsEvent] with relevance_score
```

### NewsEvent Schema
```python
class NewsEvent(BaseModel):
    event_id: UUID
    title: str
    summary: str
    event_type: NewsEventType
    severity: NewsEventSeverity
    affected_countries: List[str]
    affected_regions: List[str]
    affected_ports: List[str]
    published_at: datetime
    source_url: Optional[str]
    source_name: str
    relevance_score: float  # Cross-encoder score [0,1]
    extracted_at: datetime
```

### Search Parameters
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `query` | str | required | Search query text |
| `region` | str | None | Filter by region/country |
| `k` | int | 5 | Number of results |
| `bm25_path` | Path | default | BM25 index path |
| `news_csv_path` | Path | default | News CSV path |

---

## Retrieval Pipeline

```
Query
  │
  ├─► Vector Search (ChromaDB)
  │    └─ top_k=10, cosine similarity
  │
  ├─► BM25 Search
  │    └─ top_k=10, lexical
  │
  ├─► RRF Fusion (k=60)
  │    └─ Combined ranking
  │
  ├─► Cross-Encoder Rerank
  │    └─ ms-marco-MiniLM-L-6-v2
  │
  └──► Top 5 NewsEvent + relevance_score
```

---

## Configuration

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
```

### Device
- Auto-detects CUDA if available
- Falls back to CPU
- Set via `CUDA_VISIBLE_DEVICES` or `device` parameter

---

## Ingestion Commands

```bash
# Build RAG index (ChromaDB + BM25)
make index

# Force rebuild
uv run python -m control_tower.rag.ingest --force-rebuild

# Or directly:
uv run python -m control_tower.rag.ingest
```

### Force Rebuild
```bash
uv run python -m control_tower.rag.ingest --force-rebuild
```

---

## Testing

```bash
# Run RAG tests
uv run pytest tests/test_rag.py -v

# Specific tests
uv run pytest tests/test_rag.py::TestHybridSearch -v
uv run pytest tests/test_rag.py::TestIngestionPipeline -v
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ChromaDB not found` | Run `make index` or `python -m control_tower.rag.ingest` |
| `BM25 index not found` | Run `make index` |
| `CUDA OOM` | Set `CUDA_VISIBLE_DEVICES=""` or use CPU |
| `ImportError: chromadb` | `uv sync` or `pip install chromadb` |
| `ImportError: rank_bm25` | `uv sync` or `pip install rank_bm25` |

---

## Extending the RAG System

### Adding New News Sources
1. Extend `generate_synthetic_news()` in `rag/ingest.py`
2. Add new event types in `schemas/__init__.py` (`NewsEventType`)
3. Re-run ingestion: `make index`

### Custom Embedding Model
```python
# In rag/retrieve.py
EMBEDDING_MODEL_NAME = "your-model-name"
```

### Custom Reranker
```python
# In rag/retrieve.py
RERANKER_MODEL_NAME = "your-reranker-model"
```

---

## Related Documentation

- [Architecture](architecture.md) - System overview
- [ML Pipeline](ml-pipeline.md) - Training pipeline
- [Optimizer](optimizer.md) - Cost optimization
- [Agents](agents.md) - Agent workflow
- [Configuration](config.md) - Environment variables
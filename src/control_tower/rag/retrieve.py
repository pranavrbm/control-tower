"""Hybrid retrieval for supply chain news events.

This module implements hybrid retrieval combining ChromaDB vector search
and BM25 lexical search using Reciprocal Rank Fusion (RRF), followed by
cross-encoder reranking for improved relevance.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Final, cast

import chromadb
import numpy as np
import torch
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from control_tower.core.config import DATA_PROCESSED_DIR
from control_tower.schemas import NewsEvent

log = logging.getLogger(__name__)

# Configuration constants
CHROMA_DB_PATH: Final[Path] = DATA_PROCESSED_DIR / "chroma_db"
BM25_INDEX_PATH: Final[Path] = DATA_PROCESSED_DIR / "bm25_index.pkl"
NEWS_CSV_PATH: Final[Path] = DATA_PROCESSED_DIR / "news.csv"
EMBEDDING_MODEL_NAME: Final[str] = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME: Final[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_COLLECTION_NAME: Final[str] = "supply_chain_news"
DEFAULT_K: Final[int] = 5
RRF_K: Final[int] = 60  # RRF parameter


def get_device() -> str:
    """Auto-detect GPU availability."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_embedding_model(device: str | None = None) -> SentenceTransformer:
    """Load sentence transformer embedding model.

    Args:
        device: Device to use ('cuda' or 'cpu'). Auto-detected if None.

    Returns:
        Loaded SentenceTransformer model.
    """
    if device is None:
        device = get_device()

    log.info("Loading embedding model %s on %s", EMBEDDING_MODEL_NAME, device)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
    return model


def get_reranker_model(device: str | None = None) -> CrossEncoder:
    """Load cross-encoder reranker model.

    Args:
        device: Device to use ('cuda' or 'cpu'). Auto-detected if None.

    Returns:
        Loaded CrossEncoder model.
    """
    if device is None:
        device = get_device()

    log.info("Loading reranker model %s on %s", RERANKER_MODEL_NAME, device)
    model = cast(CrossEncoder, CrossEncoder(RERANKER_MODEL_NAME, device=device, max_length=512))
    return model


def get_chroma_client() -> ClientAPI:
    """Get persistent ChromaDB client.

    Returns:
        ChromaDB ClientAPI instance.
    """
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client


def get_collection(client: ClientAPI) -> chromadb.Collection:
    """Get the news collection.

    Args:
        client: ChromaDB client.

    Returns:
        ChromaDB Collection instance.
    """
    return client.get_collection(name=CHROMA_COLLECTION_NAME)


def load_bm25_index(filepath: Path = BM25_INDEX_PATH) -> BM25Okapi | None:
    """Load BM25 index from disk.

    Args:
        filepath: Path to load index from.

    Returns:
        BM25Okapi index or None if not found.
    """
    if not filepath.exists():
        log.warning("BM25 index not found at %s", filepath)
        return None

    with filepath.open("rb") as f:
        bm25 = pickle.load(f)
    log.debug("Loaded BM25 index from %s", filepath)
    return bm25


def load_news_events(filepath: Path = NEWS_CSV_PATH) -> list[NewsEvent]:
    """Load news events from CSV for metadata lookup.

    Args:
        filepath: Path to news CSV file.

    Returns:
        List of NewsEvent objects.
    """
    from control_tower.rag.ingest import load_news_from_csv  # noqa: PLC0415 - avoids circular import

    return load_news_from_csv(filepath)


def vector_search(
    query: str,
    collection: chromadb.Collection,
    embedding_model: SentenceTransformer,
    k: int = DEFAULT_K,
    region: str | None = None,
) -> list[tuple[str, float, dict[str, Any]]]:
    """Perform vector similarity search in ChromaDB.

    Args:
        query: Search query text.
        collection: ChromaDB collection.
        embedding_model: SentenceTransformer for query embedding.
        k: Number of results to return.
        region: Optional region filter.

    Returns:
        List of (doc_id, score, metadata) tuples sorted by score descending.
    """
    device = get_device()
    query_embedding = embedding_model.encode([query], device=device)[0]

    # Build where clause for region filtering
    where_clause: dict[str, Any] | None = None
    if region:
        where_clause = cast(
            dict[str, Any],
            {
                "$or": [
                    {"affected_regions": {"$contains": region}},
                    {"affected_countries": {"$contains": region}},
                ]
            },
        )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=k,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    # ChromaDB returns cosine distance (lower = more similar)
    # Convert to similarity score (higher = more similar)
    docs = results.get("ids", [[]])[0]
    distances = (results.get("distances") or [[]])[0]
    metadatas = cast(list[dict[str, Any]], (results.get("metadatas") or [[]])[0])

    scored_results = []
    for doc_id, distance, metadata in zip(docs, distances, metadatas, strict=False):
        # Convert cosine distance to similarity (1 - distance for normalized vectors)
        similarity = 1.0 - distance
        scored_results.append((doc_id, similarity, metadata))

    log.debug("Vector search returned %d results for query: %s", len(scored_results), query)
    return scored_results


def bm25_search(
    query: str,
    bm25: BM25Okapi,
    events: list[NewsEvent],
    k: int = DEFAULT_K,
    region: str | None = None,
) -> list[tuple[str, float, NewsEvent]]:
    """Perform BM25 lexical search.

    Args:
        query: Search query text.
        bm25: BM25Okapi index.
        events: List of NewsEvent objects (corpus order must match BM25 index).
        k: Number of results to return.
        region: Optional region filter.

    Returns:
        List of (event_id, score, NewsEvent) tuples sorted by score descending.
    """
    # Tokenize query
    query_tokens = query.lower().split()
    scores = bm25.get_scores(query_tokens)

    # Get top-k indices
    top_indices = np.argsort(scores)[::-1][: k * 2]  # Get more for region filtering

    results = []
    for idx in top_indices:
        event = events[idx]
        score = float(scores[idx])

        # Apply region filter if specified
        if region:
            region_lower = region.lower()
            affected_regions_lower = [r.lower() for r in event.affected_regions]
            affected_countries_lower = [c.lower() for c in event.affected_countries]
            if (
                region_lower not in affected_regions_lower
                and region_lower not in affected_countries_lower
            ):
                continue

        results.append((str(event.event_id), score, event))

        if len(results) >= k:
            break

    log.debug("BM25 search returned %d results for query: %s", len(results), query)
    return results


def reciprocal_rank_fusion(
    vector_results: list[tuple[str, float, dict[str, Any]]],
    bm25_results: list[tuple[str, float, NewsEvent]],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Combine vector and BM25 rankings using Reciprocal Rank Fusion (RRF).

    RRF score = sum(1 / (k + rank_i)) for each ranking system.

    Args:
        vector_results: List of (doc_id, score, metadata) from vector search.
        bm25_results: List of (event_id, score, NewsEvent) from BM25 search.
        k: RRF parameter (typically 60).

    Returns:
        List of (doc_id, rrf_score) tuples sorted by RRF score descending.
    """
    # Create rank dictionaries
    vector_ranks = {doc_id: rank + 1 for rank, (doc_id, _, _) in enumerate(vector_results)}
    bm25_ranks = {doc_id: rank + 1 for rank, (doc_id, _, _) in enumerate(bm25_results)}

    # All unique document IDs
    all_ids = set(vector_ranks.keys()) | set(bm25_ranks.keys())

    # Compute RRF scores
    rrf_scores = []
    for doc_id in all_ids:
        vector_rank = vector_ranks.get(doc_id, len(vector_results) + 1)
        bm25_rank = bm25_ranks.get(doc_id, len(bm25_results) + 1)

        rrf_score = 1.0 / (k + vector_rank) + 1.0 / (k + bm25_rank)
        rrf_scores.append((doc_id, rrf_score))

    # Sort by RRF score descending
    rrf_scores.sort(key=lambda x: x[1], reverse=True)

    log.debug(
        "RRF fusion combined %d vector + %d BM25 = %d unique results",
        len(vector_results),
        len(bm25_results),
        len(rrf_scores),
    )
    return rrf_scores


def rerank_results(
    query: str,
    candidate_ids: list[str],
    events: list[NewsEvent],
    reranker: CrossEncoder,
    top_k: int = DEFAULT_K,
) -> list[NewsEvent]:
    """Rerank candidates using cross-encoder.

    Args:
        query: Original search query.
        candidate_ids: List of event IDs to rerank.
        events: List of all NewsEvent objects for lookup.
        reranker: CrossEncoder model.
        top_k: Number of top results to return.

    Returns:
        List of top-k NewsEvent objects with relevance_score populated.
    """
    if not candidate_ids:
        return []

    # Build event lookup
    event_lookup = {str(e.event_id): e for e in events}

    # Prepare pairs for cross-encoder: (query, document_text)
    pairs: list[tuple[str, str]] = []
    valid_ids = []
    for event_id in candidate_ids:
        event = event_lookup.get(event_id)
        if event:
            doc_text = f"{event.title}. {event.summary}"
            pairs.append((query, doc_text))
            valid_ids.append(event_id)

    if not pairs:
        return []

    # Get cross-encoder scores
    scores = reranker.predict(pairs, show_progress_bar=False)
    # Apply sigmoid to normalize scores to [0, 1]
    scores = 1.0 / (1.0 + np.exp(-np.array(scores)))

    # Combine with events and sort by score
    scored_events = []
    for event_id, score in zip(valid_ids, scores, strict=False):
        event = event_lookup[event_id]
        # Create new event with relevance_score populated
        event_with_score = NewsEvent(
            event_id=event.event_id,
            title=event.title,
            summary=event.summary,
            event_type=event.event_type,
            severity=event.severity,
            affected_countries=event.affected_countries,
            affected_regions=event.affected_regions,
            affected_ports=event.affected_ports,
            published_at=event.published_at,
            source_url=event.source_url,
            source_name=event.source_name,
            relevance_score=float(score),  # Normalized cross-encoder score
            extracted_at=event.extracted_at,
        )
        scored_events.append(event_with_score)

    # Sort by relevance score descending
    scored_events.sort(key=lambda e: e.relevance_score, reverse=True)

    return scored_events[:top_k]


def search_news(  # noqa: PLR0913, PLR0917
    query: str,
    region: str | None = None,
    k: int = DEFAULT_K,
    bm25_path: Path = BM25_INDEX_PATH,
    news_csv_path: Path = NEWS_CSV_PATH,
) -> list[NewsEvent]:
    """Hybrid search for supply chain news events.

    Combines ChromaDB vector search and BM25 lexical search using RRF,
    then reranks top candidates with cross-encoder.

    Args:
        query: Search query text.
        region: Optional region filter (matches affected_regions or affected_countries).
        k: Number of results to return.
        bm25_path: Path to BM25 index file.
        news_csv_path: Path to news CSV file for metadata.

    Returns:
        List of NewsEvent objects with relevance_score populated, sorted by relevance.
    """
    log.info("Hybrid search: query='%s', region=%s, k=%d", query, region, k)

    # Load resources
    device = get_device()
    embedding_model = get_embedding_model(device)
    reranker = get_reranker_model(device)

    client = get_chroma_client()
    collection = get_collection(client)

    bm25 = load_bm25_index(bm25_path)
    events = load_news_events(news_csv_path)

    if not events:
        log.warning("No news events loaded")
        return []

    if bm25 is None:
        log.warning("BM25 index not found, falling back to vector-only search")
        # Vector-only search
        vector_results = vector_search(query, collection, embedding_model, k=k, region=region)
        # Convert to NewsEvent objects
        event_lookup = {str(e.event_id): e for e in events}
        results = []
        for doc_id, score, _metadata in vector_results:
            event = event_lookup.get(doc_id)
            if event:
                event_with_score = NewsEvent(
                    event_id=event.event_id,
                    title=event.title,
                    summary=event.summary,
                    event_type=event.event_type,
                    severity=event.severity,
                    affected_countries=event.affected_countries,
                    affected_regions=event.affected_regions,
                    affected_ports=event.affected_ports,
                    published_at=event.published_at,
                    source_url=event.source_url,
                    source_name=event.source_name,
                    relevance_score=score,
                    extracted_at=event.extracted_at,
                )
                results.append(event_with_score)
        return results[:k]

    # Hybrid search: vector + BM25
    vector_results = vector_search(query, collection, embedding_model, k=k * 2, region=region)
    bm25_results = bm25_search(query, bm25, events, k=k * 2, region=region)

    # RRF fusion
    rrf_results = reciprocal_rank_fusion(vector_results, bm25_results)

    # Take top candidates for reranking (e.g., top 20)
    rerank_candidates = [doc_id for doc_id, _ in rrf_results[: min(20, len(rrf_results))]]

    # Cross-encoder reranking
    reranked = rerank_results(query, rerank_candidates, events, reranker, top_k=k)

    log.info("Hybrid search returned %d results", len(reranked))
    return reranked


def main() -> int:
    """CLI entrypoint for testing search."""
    import argparse  # noqa: PLC0415 - CLI entrypoint

    parser = argparse.ArgumentParser(description="Search supply chain news")
    parser.add_argument("query", type=str, help="Search query")
    parser.add_argument("--region", type=str, help="Region filter")
    parser.add_argument("-k", "--top-k", type=int, default=DEFAULT_K, help="Number of results")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    results = search_news(args.query, region=args.region, k=args.top_k)

    print(f"\nFound {len(results)} results for query: '{args.query}'")
    if args.region:
        print(f"Region filter: {args.region}")
    print("-" * 80)

    for i, event in enumerate(results, 1):
        print(f"\n{i}. [{event.relevance_score:.4f}] {event.title}")
        print(f"   Type: {event.event_type.value} | Severity: {event.severity.value}")
        print(f"   Regions: {', '.join(event.affected_regions) or 'N/A'}")
        print(f"   Countries: {', '.join(event.affected_countries) or 'N/A'}")
        print(f"   Ports: {', '.join(event.affected_ports) or 'N/A'}")
        print(f"   Summary: {event.summary[:200]}...")

    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())

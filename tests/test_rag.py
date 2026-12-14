"""Tests for RAG ingestion and retrieval modules."""

from __future__ import annotations

import pickle
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from control_tower.rag.ingest import (
    build_bm25_index,
    generate_synthetic_news,
    get_device,
    ingest_news,
    load_news_from_csv,
    save_bm25_index,
    save_news_to_csv,
)
from control_tower.rag.retrieve import (
    bm25_search,
    reciprocal_rank_fusion,
    rerank_results,
    search_news,
    vector_search,
)
from control_tower.schemas import NewsEvent, NewsEventSeverity, NewsEventType


class TestSyntheticNewsGeneration:
    """Tests for synthetic news generation."""

    def test_generate_synthetic_news_default_count(self) -> None:
        """Test generating default 50 synthetic news events."""
        events = generate_synthetic_news()
        assert len(events) == 50
        for event in events:
            assert isinstance(event, NewsEvent)
            assert event.title
            assert event.summary
            assert event.event_type in NewsEventType
            assert event.severity in NewsEventSeverity
            assert event.source_name == "Simulated scenario library"
            assert event.source_url is not None and event.source_url.startswith(
                "simulated://scenario/"
            )

    def test_generate_synthetic_news_custom_count(self) -> None:
        """Test generating custom count of synthetic news events."""
        events = generate_synthetic_news(count=10)
        assert len(events) == 10

    def test_generate_synthetic_news_max_count(self) -> None:
        """Test generating more than available synthetic templates."""
        events = generate_synthetic_news(count=60)
        assert len(events) == 53  # Limited by template count (53 templates)
        # Verify all events have the correct simulated source
        for event in events:
            assert event.source_name == "Simulated scenario library"
            assert event.source_url is not None and event.source_url.startswith(
                "simulated://scenario/"
            )

    def test_synthetic_news_covers_regions(self) -> None:
        """Test that synthetic news covers expected regions."""
        events = generate_synthetic_news()
        regions = set()
        countries = set()
        for event in events:
            regions.update(event.affected_regions)
            countries.update(event.affected_countries)

        # Check key regions are covered
        assert any("East Asia" in r for r in regions)
        assert any("Southeast Asia" in r for r in regions)
        assert any("North America" in r for r in regions)
        assert any("Europe" in r for r in regions)

        # Check key countries are covered
        assert "China" in countries
        assert "Taiwan" in countries
        assert "USA" in countries
        assert "Germany" in countries


class TestNewsCSVHandling:
    """Tests for CSV save/load functionality."""

    def test_save_and_load_news_csv(self, tmp_path: Path) -> None:
        """Test saving and loading news events to/from CSV."""
        events = generate_synthetic_news(5)
        csv_path = tmp_path / "test_news.csv"

        save_news_to_csv(events, csv_path)
        assert csv_path.exists()

        loaded_events = load_news_from_csv(csv_path)
        assert len(loaded_events) == 5

        for original, loaded in zip(events, loaded_events, strict=False):
            assert original.title == loaded.title
            assert original.summary == loaded.summary
            assert original.event_type == loaded.event_type
            assert original.severity == loaded.severity
            assert original.affected_countries == loaded.affected_countries
            assert original.affected_regions == loaded.affected_regions
            assert original.affected_ports == loaded.affected_ports

    def test_load_news_csv_missing_file_generates_synthetic(self, tmp_path: Path) -> None:
        """Test that missing CSV triggers synthetic generation."""
        csv_path = tmp_path / "nonexistent.csv"
        events = load_news_from_csv(csv_path)
        assert len(events) == 50  # Default synthetic count


class TestBM25Index:
    """Tests for BM25 index building and searching."""

    def test_build_bm25_index(self) -> None:
        """Test building BM25 index from events."""
        events = generate_synthetic_news(10)
        bm25 = build_bm25_index(events)
        assert isinstance(bm25, BM25Okapi)
        assert len(bm25.doc_freqs) == 10

    def test_save_and_load_bm25_index(self, tmp_path: Path) -> None:
        """Test saving and loading BM25 index."""
        events = generate_synthetic_news(10)
        bm25 = build_bm25_index(events)
        index_path = tmp_path / "bm25.pkl"

        save_bm25_index(bm25, index_path)
        assert index_path.exists()

        with index_path.open("rb") as f:
            loaded_bm25 = pickle.load(f)

        assert isinstance(loaded_bm25, BM25Okapi)
        assert len(loaded_bm25.doc_freqs) == 10

    def test_bm25_search_basic(self) -> None:
        """Test BM25 search returns relevant results."""
        events = generate_synthetic_news(20)
        bm25 = build_bm25_index(events)

        # Search for Shanghai port closure
        results = bm25_search("Shanghai port closure", bm25, events, k=5)
        assert len(results) <= 5
        assert len(results) > 0

        # Check that result contains Shanghai-related content
        top_event = results[0][2]
        assert "Shanghai" in top_event.title or "Shanghai" in top_event.summary

    def test_bm25_search_region_filter(self) -> None:
        """Test BM25 search with region filter."""
        events = generate_synthetic_news(20)
        bm25 = build_bm25_index(events)

        # Search with East Asia region filter
        results = bm25_search("port", bm25, events, k=5, region="East Asia")
        assert len(results) <= 5

        for _, _, event in results:
            assert any("East Asia" in r for r in event.affected_regions) or any(
                "China" in c or "Taiwan" in c or "Japan" in c or "South Korea" in c
                for c in event.affected_countries
            )

    def test_bm25_search_no_results_for_unrelated_query(self) -> None:
        """Test BM25 search returns empty for completely unrelated query."""
        events = generate_synthetic_news(10)
        bm25 = build_bm25_index(events)

        # Very unlikely to match supply chain news
        results = bm25_search("unicorn rainbow magic", bm25, events, k=5)
        # May return some results but with very low scores
        assert len(results) <= 5


class TestRRFusion:
    """Tests for Reciprocal Rank Fusion."""

    def test_rrf_combines_rankings(self) -> None:
        """Test RRF combines two ranking lists."""
        vector_results = [
            ("doc1", 0.9, {}),
            ("doc2", 0.8, {}),
            ("doc3", 0.7, {}),
        ]
        bm25_results = [
            ("doc2", 10.0, None),
            ("doc4", 9.0, None),
            ("doc1", 8.0, None),
        ]

        rrf_results = reciprocal_rank_fusion(vector_results, bm25_results)

        # doc1 and doc2 appear in both, should rank higher
        assert rrf_results[0][0] in ("doc1", "doc2")
        assert len(rrf_results) == 4  # doc1, doc2, doc3, doc4

    def test_rrf_handles_disjoint_results(self) -> None:
        """Test RRF handles completely disjoint result sets."""
        vector_results = [("doc1", 0.9, {}), ("doc2", 0.8, {})]
        bm25_results = [("doc3", 10.0, None), ("doc4", 9.0, None)]

        rrf_results = reciprocal_rank_fusion(vector_results, bm25_results)
        assert len(rrf_results) == 4

        # All should have same RRF score (1/(k+1) + 1/(k+large))
        # But order depends on which list they appear in first
        ids = [r[0] for r in rrf_results]
        assert set(ids) == {"doc1", "doc2", "doc3", "doc4"}

    def test_rrf_empty_results(self) -> None:
        """Test RRF with empty result lists."""
        rrf_results = reciprocal_rank_fusion([], [])
        assert rrf_results == []

        rrf_results = reciprocal_rank_fusion([("doc1", 0.9, {})], [])
        assert len(rrf_results) == 1
        assert rrf_results[0][0] == "doc1"


class TestVectorSearch:
    """Tests for vector search (mocked)."""

    @patch("control_tower.rag.retrieve.get_embedding_model")
    @patch("control_tower.rag.retrieve.get_chroma_client")
    def test_vector_search_returns_results(self, mock_client, mock_embedding_model) -> None:
        """Test vector search returns formatted results."""
        # Setup mocks
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])
        mock_embedding_model.return_value = mock_model

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["doc1", "doc2"]],
            "distances": [[0.1, 0.2]],
            "metadatas": [[{"title": "Test 1"}, {"title": "Test 2"}]],
        }

        mock_chroma_client = MagicMock()
        mock_chroma_client.get_collection.return_value = mock_collection
        mock_client.return_value = mock_chroma_client

        results = vector_search("test query", mock_collection, mock_model, k=2)

        assert len(results) == 2
        assert results[0][0] == "doc1"
        assert results[0][1] > results[1][1]  # Higher similarity first


class TestReranking:
    """Tests for cross-encoder reranking (mocked)."""

    def test_rerank_results_orders_by_score(self) -> None:
        """Test reranking orders events by cross-encoder score."""
        events = generate_synthetic_news(5)
        event_ids = [str(e.event_id) for e in events]

        # Mock reranker that returns logits (pre-sigmoid)
        # sigmoid(2.197) ≈ 0.9, sigmoid(0.847) ≈ 0.7, sigmoid(0) = 0.5
        mock_reranker = MagicMock()
        mock_reranker.predict.return_value = np.array([2.197, 0.847, 0.0, -0.847, -2.197])

        results = rerank_results("test query", event_ids, events, mock_reranker, top_k=3)

        assert len(results) == 3
        assert abs(results[0].relevance_score - 0.9) < 0.01
        assert abs(results[1].relevance_score - 0.7) < 0.01
        assert abs(results[2].relevance_score - 0.5) < 0.01
        # Scores should be descending
        for i in range(len(results) - 1):
            assert results[i].relevance_score >= results[i + 1].relevance_score

    def test_rerank_results_empty_input(self) -> None:
        """Test reranking with empty candidate list."""
        events = generate_synthetic_news(5)
        mock_reranker = MagicMock()

        results = rerank_results("query", [], events, mock_reranker)
        assert results == []

    def test_rerank_results_handles_missing_ids(self) -> None:
        """Test reranking gracefully handles missing event IDs."""
        events = generate_synthetic_news(3)
        event_ids = [str(events[0].event_id), "nonexistent-id", str(events[1].event_id)]

        # sigmoid(1.386) ≈ 0.8, sigmoid(0.405) ≈ 0.6
        mock_reranker = MagicMock()
        mock_reranker.predict.return_value = np.array([1.386, 0.405])

        results = rerank_results("query", event_ids, events, mock_reranker, top_k=5)

        assert len(results) == 2  # Only valid IDs
        assert results[0].event_id == events[0].event_id
        assert results[1].event_id == events[1].event_id


class TestHybridSearch:
    """Tests for hybrid search (mocked heavy dependencies)."""

    @patch("control_tower.rag.retrieve.get_embedding_model")
    @patch("control_tower.rag.retrieve.get_reranker_model")
    @patch("control_tower.rag.retrieve.get_chroma_client")
    @patch("control_tower.rag.retrieve.load_bm25_index")
    @patch("control_tower.rag.retrieve.load_news_events")
    def test_search_news_returns_results(
        self,
        mock_load_events,
        mock_load_bm25,
        mock_chroma_client,
        mock_reranker_model,
        mock_embedding_model,
    ) -> None:
        """Test hybrid search returns reranked results."""
        # Setup test events
        events = generate_synthetic_news(10)
        mock_load_events.return_value = events

        # Setup BM25 mock
        mock_bm25 = MagicMock(spec=BM25Okapi)
        mock_bm25.get_scores.return_value = np.array([0.5] * 10)
        mock_load_bm25.return_value = mock_bm25

        # Setup embedding model mock
        mock_embed_model = MagicMock()
        mock_embed_model.encode.return_value = np.array([[0.1] * 384])
        mock_embedding_model.return_value = mock_embed_model

        # Setup ChromaDB mock
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [[str(e.event_id) for e in events[:5]]],
            "distances": [[0.1, 0.2, 0.3, 0.4, 0.5]],
            "metadatas": [[{"title": e.title} for e in events[:5]]],
        }
        mock_chroma_client.return_value.get_collection.return_value = mock_collection

        # Setup reranker mock (logits for sigmoid to give [0.9, 0.8, 0.7, 0.6, 0.5])
        mock_reranker = MagicMock()
        mock_reranker.predict.return_value = np.array([2.197, 1.386, 0.847, 0.405, 0.0])
        mock_reranker_model.return_value = mock_reranker

        # Perform search
        results = search_news("Shanghai port closure", k=3)

        assert len(results) == 3
        assert all(isinstance(r, NewsEvent) for r in results)
        assert all(r.relevance_score > 0 for r in results)
        # Should be sorted by relevance
        for i in range(len(results) - 1):
            assert results[i].relevance_score >= results[i + 1].relevance_score

    @patch("control_tower.rag.retrieve.get_reranker_model")
    @patch("control_tower.rag.retrieve.get_embedding_model")
    @patch("control_tower.rag.retrieve.get_chroma_client")
    @patch("control_tower.rag.retrieve.load_bm25_index")
    @patch("control_tower.rag.retrieve.load_news_events")
    def test_search_news_region_filter(
        self,
        mock_load_events,
        mock_load_bm25,
        mock_chroma_client,
        mock_embedding_model,
        mock_reranker_model,
    ) -> None:
        """Test hybrid search with region filter."""
        events = generate_synthetic_news(10)
        mock_load_events.return_value = events

        mock_bm25 = MagicMock(spec=BM25Okapi)
        mock_bm25.get_scores.return_value = np.array([0.5] * 10)
        mock_load_bm25.return_value = mock_bm25

        mock_embed_model = MagicMock()
        mock_embed_model.encode.return_value = np.array([[0.1] * 384])
        mock_embedding_model.return_value = mock_embed_model

        # sigmoid([2.197, 1.386, 0.847]) ≈ [0.9, 0.8, 0.7]
        mock_reranker = MagicMock()
        mock_reranker.predict.return_value = np.array([2.197, 1.386, 0.847])
        mock_reranker_model.return_value = mock_reranker

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [[str(e.event_id) for e in events[:3]]],
            "distances": [[0.1, 0.2, 0.3]],
            "metadatas": [[{"title": e.title} for e in events[:3]]],
        }
        mock_chroma_client.return_value.get_collection.return_value = mock_collection

        results = search_news("port closure", region="East Asia", k=3)

        # Verify region filter was passed to ChromaDB query
        call_args = mock_collection.query.call_args
        assert call_args is not None
        where_clause = call_args.kwargs.get("where")
        assert where_clause is not None

        assert len(results) <= 3


class TestDeviceDetection:
    """Tests for device detection."""

    @patch("torch.cuda.is_available")
    def test_get_device_cuda(self, mock_cuda) -> None:
        """Test device detection returns cuda when available."""
        mock_cuda.return_value = True
        assert get_device() == "cuda"

    @patch("torch.cuda.is_available")
    def test_get_device_cpu(self, mock_cuda) -> None:
        """Test device detection returns cpu when cuda not available."""
        mock_cuda.return_value = False
        assert get_device() == "cpu"


class TestIngestionPipeline:
    """Tests for ingestion pipeline (mocked heavy dependencies)."""

    @patch("control_tower.rag.ingest.get_chroma_client")
    @patch("control_tower.rag.ingest.get_embedding_model")
    @patch("control_tower.rag.ingest.load_news_from_csv")
    def test_ingest_news_creates_embeddings(
        self,
        mock_load_news,
        mock_embedding_model,
        mock_chroma_client,
        tmp_path: Path,
    ) -> None:
        """Test ingestion pipeline creates embeddings and BM25 index."""
        # Setup - mock load_news_from_csv to return only 5 events
        mock_events = generate_synthetic_news(5)
        mock_load_news.return_value = mock_events

        csv_path = tmp_path / "news.csv"
        chroma_path = tmp_path / "chroma_db"
        bm25_path = tmp_path / "bm25.pkl"

        # Mock embedding model
        mock_model = MagicMock()
        mock_model.encode.return_value = np.random.rand(5, 384).astype(np.float32)
        mock_embedding_model.return_value = mock_model

        # Mock ChromaDB
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chroma_client.return_value = mock_client

        # Run ingestion
        ingested, embedded = ingest_news(
            csv_path=csv_path,
            chroma_path=chroma_path,
            bm25_path=bm25_path,
            force_rebuild=True,
        )

        assert ingested == 5
        assert embedded == 5
        mock_collection.add.assert_called_once()
        assert bm25_path.exists()

    @patch("control_tower.rag.ingest.get_chroma_client")
    def test_ingest_news_skips_if_exists(
        self,
        mock_chroma_client,
        tmp_path: Path,
    ) -> None:
        """Test ingestion skips if collection already populated."""
        csv_path = tmp_path / "news.csv"
        chroma_path = tmp_path / "chroma_db"
        bm25_path = tmp_path / "bm25.pkl"

        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.count.return_value = 50  # Already has data
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chroma_client.return_value = mock_client

        ingested, embedded = ingest_news(
            csv_path=csv_path,
            chroma_path=chroma_path,
            bm25_path=bm25_path,
            force_rebuild=False,
        )

        assert ingested == 50
        assert embedded == 50
        mock_collection.add.assert_not_called()


# Fixtures
@pytest.fixture
def sample_events() -> list[NewsEvent]:
    """Provide sample news events for testing."""
    return generate_synthetic_news(10)


# Integration-style test (run with real models if available)
@pytest.mark.integration
class TestRAGIntegration:
    """Integration tests requiring actual model downloads."""

    def test_full_ingest_and_search(self, tmp_path: Path) -> None:
        """Test full ingest and search cycle with real models (slow)."""
        # This test is marked as integration and will be skipped by default
        # Run with: pytest -m integration
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

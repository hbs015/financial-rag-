"""
Tests for retrieval modules (vector search, BM25, hybrid, reranker).
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from backend.retrieval.vector_search import SearchResult


# ── Fixtures ──────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def reset_settings():
    """Reset settings cache for each test."""
    from backend.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def sample_search_results():
    """Create sample SearchResult objects for testing."""
    return [
        SearchResult(
            chunk_id="doc1_p1_c0",
            text="Apple reported revenue of $89.5 billion in Q3 2024.",
            metadata={"source_file": "apple_report.pdf", "page": 1, "document_id": "doc1"},
            score=0.92,
        ),
        SearchResult(
            chunk_id="doc1_p2_c0",
            text="iPhone revenue was $42.6 billion, a 3% increase year-over-year.",
            metadata={"source_file": "apple_report.pdf", "page": 2, "document_id": "doc1"},
            score=0.85,
        ),
        SearchResult(
            chunk_id="doc2_p1_c0",
            text="Microsoft Azure revenue grew 29% to $26.7 billion.",
            metadata={"source_file": "msft_report.pdf", "page": 1, "document_id": "doc2"},
            score=0.78,
        ),
        SearchResult(
            chunk_id="doc1_p3_c0",
            text="Services revenue reached a record $20.9 billion.",
            metadata={"source_file": "apple_report.pdf", "page": 3, "document_id": "doc1"},
            score=0.71,
        ),
        SearchResult(
            chunk_id="doc2_p2_c0",
            text="Office 365 subscribers reached 67 million commercial users.",
            metadata={"source_file": "msft_report.pdf", "page": 2, "document_id": "doc2"},
            score=0.65,
        ),
    ]


# ── SearchResult Tests ────────────────────────────────────────


class TestSearchResult:
    """Tests for SearchResult data class."""

    def test_search_result_creation(self):
        """Test creating a SearchResult."""
        result = SearchResult(
            chunk_id="test_c0",
            text="Test text",
            metadata={"source_file": "test.pdf", "page": 1},
            score=0.95,
        )
        assert result.chunk_id == "test_c0"
        assert result.text == "Test text"
        assert result.score == 0.95

    def test_search_result_repr(self):
        """Test SearchResult string representation."""
        result = SearchResult(
            chunk_id="test_c0",
            text="Sample",
            metadata={"source_file": "report.pdf"},
            score=0.87,
        )
        repr_str = repr(result)
        assert "test_c0" in repr_str
        assert "0.87" in repr_str
        assert "report.pdf" in repr_str

    def test_search_result_to_dict(self):
        """Test SearchResult serialization."""
        result = SearchResult(
            chunk_id="id1",
            text="text",
            metadata={"key": "value"},
            score=0.5,
        )
        d = result.to_dict()
        assert d["chunk_id"] == "id1"
        assert d["text"] == "text"
        assert d["score"] == 0.5
        assert d["metadata"]["key"] == "value"


# ── BM25 Searcher Tests ──────────────────────────────────────


class TestBM25Searcher:
    """Tests for BM25Searcher class."""

    def test_tokenize(self):
        """Test BM25 tokenization."""
        from backend.retrieval.bm25_search import BM25Searcher

        # Create with mock ChromaDB
        mock_chroma = MagicMock()
        mock_chroma.get_all_documents.return_value = {
            "ids": [], "documents": [], "metadatas": []
        }
        mock_chroma.count.return_value = 0

        searcher = BM25Searcher(mock_chroma)

        tokens = searcher._tokenize("What is Apple's total revenue?")
        assert "apple" in tokens
        assert "total" in tokens
        assert "revenue" in tokens
        # Stopwords should be removed
        assert "is" not in tokens
        assert "what" not in tokens

    def test_bm25_search_empty_corpus(self):
        """Test BM25 search with empty corpus."""
        from backend.retrieval.bm25_search import BM25Searcher

        mock_chroma = MagicMock()
        mock_chroma.get_all_documents.return_value = {
            "ids": [], "documents": [], "metadatas": []
        }
        mock_chroma.count.return_value = 0

        searcher = BM25Searcher(mock_chroma)
        results = searcher.search("test query")
        assert results == []

    def test_bm25_search_returns_results(self):
        """Test BM25 search returns scored results."""
        from backend.retrieval.bm25_search import BM25Searcher

        mock_chroma = MagicMock()
        mock_chroma.get_all_documents.return_value = {
            "ids": ["c1", "c2", "c3"],
            "documents": [
                "Apple reported quarterly revenue of $89 billion",
                "Microsoft Azure cloud services grew significantly",
                "Apple iPhone sales exceeded expectations in Q3",
            ],
            "metadatas": [
                {"source_file": "apple.pdf", "page": 1},
                {"source_file": "msft.pdf", "page": 1},
                {"source_file": "apple.pdf", "page": 2},
            ],
        }
        mock_chroma.count.return_value = 3

        searcher = BM25Searcher(mock_chroma)
        results = searcher.search("Apple revenue", top_k=2)

        assert len(results) <= 2
        assert all(isinstance(r, SearchResult) for r in results)

        # Apple-related docs should score higher
        if len(results) >= 1:
            assert results[0].score > 0

    def test_bm25_score_normalization(self):
        """Test that BM25 scores are normalized to [0, 1]."""
        from backend.retrieval.bm25_search import BM25Searcher

        mock_chroma = MagicMock()
        mock_chroma.get_all_documents.return_value = {
            "ids": ["c1", "c2"],
            "documents": [
                "Financial analysis report quarterly revenue",
                "Revenue growth financial performance metrics",
            ],
            "metadatas": [
                {"source_file": "a.pdf", "page": 1},
                {"source_file": "b.pdf", "page": 1},
            ],
        }
        mock_chroma.count.return_value = 2

        searcher = BM25Searcher(mock_chroma)
        results = searcher.search("financial revenue")

        for result in results:
            assert 0.0 <= result.score <= 1.0


# ── Hybrid Search Tests ───────────────────────────────────────


class TestHybridSearchNormalization:
    """Tests for hybrid search score normalization."""

    def test_normalize_scores_empty(self):
        """Test normalization with empty scores."""
        from backend.retrieval.hybrid_search import HybridSearcher

        normalized = HybridSearcher._normalize_scores({})
        assert normalized == {}

    def test_normalize_scores_single_value(self):
        """Test normalization with a single score."""
        from backend.retrieval.hybrid_search import HybridSearcher

        normalized = HybridSearcher._normalize_scores({"a": 0.5})
        assert normalized["a"] == 1.0

    def test_normalize_scores_range(self):
        """Test normalization maps to [0, 1] range."""
        from backend.retrieval.hybrid_search import HybridSearcher

        scores = {"a": 0.1, "b": 0.5, "c": 0.9}
        normalized = HybridSearcher._normalize_scores(scores)

        assert normalized["a"] == 0.0  # Min → 0
        assert normalized["c"] == 1.0  # Max → 1
        assert 0.0 < normalized["b"] < 1.0  # Middle value

    def test_normalize_scores_equal_values(self):
        """Test normalization when all scores are equal."""
        from backend.retrieval.hybrid_search import HybridSearcher

        scores = {"a": 0.5, "b": 0.5, "c": 0.5}
        normalized = HybridSearcher._normalize_scores(scores)

        for v in normalized.values():
            assert v == 1.0


# ── Prompt Builder Tests ──────────────────────────────────────


class TestPromptBuilder:
    """Tests for PromptBuilder."""

    def test_build_prompt_with_chunks(self, sample_search_results):
        """Test prompt building with context chunks."""
        from backend.llm.prompt import PromptBuilder

        builder = PromptBuilder()
        system_prompt, user_prompt = builder.build_prompt(
            question="What was Apple's revenue?",
            context_chunks=sample_search_results,
        )

        assert "financial analysis" in system_prompt.lower()
        assert "Context:" in user_prompt
        assert "What was Apple's revenue?" in user_prompt

    def test_build_prompt_empty_chunks(self):
        """Test prompt building with no chunks."""
        from backend.llm.prompt import PromptBuilder

        builder = PromptBuilder()
        _, user_prompt = builder.build_prompt(
            question="Test?",
            context_chunks=[],
        )

        assert "No relevant documents found" in user_prompt

    def test_extract_sources(self, sample_search_results):
        """Test source extraction from chunks."""
        from backend.llm.prompt import PromptBuilder

        builder = PromptBuilder()
        sources = builder.extract_sources_from_chunks(sample_search_results)

        assert len(sources) > 0
        filenames = {s["filename"] for s in sources}
        assert "apple_report.pdf" in filenames

    def test_extract_sources_unique(self, sample_search_results):
        """Test that sources are deduplicated by (filename, page)."""
        from backend.llm.prompt import PromptBuilder

        builder = PromptBuilder()
        sources = builder.extract_sources_from_chunks(sample_search_results)

        # Check uniqueness
        keys = [(s["filename"], s["page_number"]) for s in sources]
        assert len(keys) == len(set(keys))

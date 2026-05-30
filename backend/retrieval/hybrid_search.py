"""
Financial RAG Platform — Hybrid Search

Combines dense vector search and BM25 sparse search using weighted
score fusion for improved retrieval quality.
"""

from __future__ import annotations

from typing import Optional

from backend.config import get_settings
from backend.ingestion.embeddings import EmbeddingService
from backend.retrieval.bm25_search import BM25Searcher
from backend.retrieval.vector_search import SearchResult, VectorSearcher
from backend.vectordb.chroma_client import ChromaDBClient
from backend.logging_config import get_logger

logger = get_logger(__name__)


class HybridSearcher:
    """
    Hybrid search combining dense vector and BM25 sparse retrieval.

    Uses weighted score fusion to combine results from both methods:
        final_score = vector_weight * vector_score + bm25_weight * bm25_score

    Default weights: 0.7 (vector) + 0.3 (BM25)
    """

    def __init__(
        self,
        chroma_client: ChromaDBClient,
        embedding_service: EmbeddingService,
        vector_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
    ) -> None:
        self.settings = get_settings()
        self.vector_weight = vector_weight or self.settings.vector_search_weight
        self.bm25_weight = bm25_weight or self.settings.bm25_search_weight

        # Initialize sub-searchers
        self.vector_searcher = VectorSearcher(chroma_client, embedding_service)
        self.bm25_searcher = BM25Searcher(chroma_client)

        logger.info(
            f"HybridSearcher initialized: "
            f"vector_weight={self.vector_weight}, bm25_weight={self.bm25_weight}"
        )

    def search(
        self,
        query: str,
        top_k: int = 50,
    ) -> list[SearchResult]:
        """
        Perform hybrid search combining vector and BM25 results.

        Args:
            query: The search query string.
            top_k: Number of top results to return.

        Returns:
            List of SearchResult objects with fused scores,
            sorted by final score descending.
        """
        logger.info(
            f"Hybrid search: query='{query[:80]}...', top_k={top_k}",
            extra={"query_preview": query[:50]},
        )

        # Get results from both methods
        vector_results = self.vector_searcher.search(query, top_k=top_k)
        bm25_results = self.bm25_searcher.search(query, top_k=top_k)

        # Fuse results
        fused = self._weighted_fusion(vector_results, bm25_results, top_k)

        logger.info(
            f"Hybrid search: {len(vector_results)} vector + "
            f"{len(bm25_results)} BM25 → {len(fused)} fused results",
            extra={
                "num_vector": len(vector_results),
                "num_bm25": len(bm25_results),
                "num_fused": len(fused),
                "top_score": fused[0].score if fused else 0,
            },
        )

        return fused

    def _weighted_fusion(
        self,
        vector_results: list[SearchResult],
        bm25_results: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        """
        Fuse results from vector and BM25 search using weighted scoring.

        Normalizes scores from each method to [0, 1] before combining.

        Args:
            vector_results: Results from dense vector search.
            bm25_results: Results from BM25 search.
            top_k: Maximum number of results to return.

        Returns:
            Fused and sorted results.
        """
        # Normalize vector scores
        vector_scores = self._normalize_scores(
            {r.chunk_id: r.score for r in vector_results}
        )

        # Normalize BM25 scores
        bm25_scores = self._normalize_scores(
            {r.chunk_id: r.score for r in bm25_results}
        )

        # Build lookup of all results by chunk_id
        result_lookup: dict[str, SearchResult] = {}
        for r in vector_results:
            result_lookup[r.chunk_id] = r
        for r in bm25_results:
            if r.chunk_id not in result_lookup:
                result_lookup[r.chunk_id] = r

        # Compute fused scores
        all_chunk_ids = set(vector_scores.keys()) | set(bm25_scores.keys())
        fused_results: list[SearchResult] = []

        for chunk_id in all_chunk_ids:
            v_score = vector_scores.get(chunk_id, 0.0)
            b_score = bm25_scores.get(chunk_id, 0.0)

            fused_score = (
                self.vector_weight * v_score + self.bm25_weight * b_score
            )

            original = result_lookup[chunk_id]
            fused_results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    text=original.text,
                    metadata=original.metadata,
                    score=fused_score,
                )
            )

        # Sort by fused score descending
        fused_results.sort(key=lambda r: r.score, reverse=True)

        return fused_results[:top_k]

    @staticmethod
    def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
        """
        Min-max normalize scores to [0, 1] range.

        Args:
            scores: Dictionary of chunk_id → raw score.

        Returns:
            Dictionary of chunk_id → normalized score.
        """
        if not scores:
            return {}

        values = list(scores.values())
        min_score = min(values)
        max_score = max(values)
        score_range = max_score - min_score

        if score_range == 0:
            # All scores are the same
            return {k: 1.0 for k in scores}

        return {
            k: (v - min_score) / score_range
            for k, v in scores.items()
        }

    def rebuild_bm25_index(self) -> None:
        """Force rebuild the BM25 index (e.g., after document changes)."""
        self.bm25_searcher.rebuild_index()

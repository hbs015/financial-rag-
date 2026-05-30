"""
Financial RAG Platform — Cross-Encoder Reranker

Re-ranks retrieved documents using a cross-encoder model for
improved relevance scoring.
"""

from __future__ import annotations

from typing import Optional

from sentence_transformers import CrossEncoder

from backend.config import get_settings
from backend.retrieval.vector_search import SearchResult
from backend.logging_config import get_logger

logger = get_logger(__name__)


class CrossEncoderReranker:
    """
    Re-ranks search results using a cross-encoder model.

    Cross-encoders jointly encode the query and document together,
    producing more accurate relevance scores than bi-encoder
    similarity. This is computationally more expensive but
    significantly improves ranking quality.

    Default model: cross-encoder/ms-marco-MiniLM-L-6-v2
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.settings = get_settings()
        self.model_name = model_name or self.settings.reranker_model

        logger.info(f"Loading cross-encoder reranker: {self.model_name}")
        self.model = CrossEncoder(self.model_name)
        logger.info(f"Cross-encoder reranker loaded: {self.model_name}")

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 25,
    ) -> list[SearchResult]:
        """
        Re-rank search results using the cross-encoder.

        Args:
            query: The original search query.
            results: List of SearchResult objects from initial retrieval.
            top_k: Number of top results to return after reranking.

        Returns:
            Re-ranked list of SearchResult objects with updated scores.
        """
        if not results:
            return []

        logger.info(
            f"Reranking {len(results)} results → top {top_k}",
            extra={"num_input": len(results), "top_k": top_k},
        )

        # Create query-document pairs for the cross-encoder
        pairs = [[query, result.text] for result in results]

        # Score all pairs in batch
        scores = self.model.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False,
        )

        # Normalize scores to [0, 1] using sigmoid-like transformation
        import numpy as np

        scores = np.array(scores, dtype=np.float64)
        # Apply sigmoid to map raw logits to [0, 1]
        normalized_scores = 1.0 / (1.0 + np.exp(-scores))

        # Update results with reranker scores
        reranked: list[SearchResult] = []
        for result, new_score in zip(results, normalized_scores):
            reranked.append(
                SearchResult(
                    chunk_id=result.chunk_id,
                    text=result.text,
                    metadata=result.metadata,
                    score=float(new_score),
                )
            )

        # Sort by reranker score descending
        reranked.sort(key=lambda r: r.score, reverse=True)

        # Take top_k
        reranked = reranked[:top_k]

        logger.info(
            f"Reranking complete: {len(reranked)} results",
            extra={
                "num_output": len(reranked),
                "top_score": reranked[0].score if reranked else 0,
                "bottom_score": reranked[-1].score if reranked else 0,
            },
        )

        return reranked

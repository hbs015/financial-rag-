"""
Financial RAG Platform — Dense Vector Search

Performs similarity search against ChromaDB using embedding vectors.
"""

from __future__ import annotations

from typing import Any, Optional

from backend.ingestion.embeddings import EmbeddingService
from backend.vectordb.chroma_client import ChromaDBClient
from backend.logging_config import get_logger

logger = get_logger(__name__)


class SearchResult:
    """A single search result with text, metadata, and score."""

    def __init__(
        self,
        chunk_id: str,
        text: str,
        metadata: dict[str, Any],
        score: float,
    ) -> None:
        self.chunk_id = chunk_id
        self.text = text
        self.metadata = metadata
        self.score = score

    def __repr__(self) -> str:
        return (
            f"SearchResult(id={self.chunk_id}, "
            f"score={self.score:.4f}, "
            f"source={self.metadata.get('source_file', '?')})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata,
            "score": self.score,
        }


class VectorSearcher:
    """
    Dense vector similarity search using ChromaDB embeddings.

    Embeds the query using the same model used for document embeddings,
    then performs cosine similarity search in ChromaDB.
    """

    def __init__(
        self,
        chroma_client: ChromaDBClient,
        embedding_service: EmbeddingService,
    ) -> None:
        self.chroma_client = chroma_client
        self.embedding_service = embedding_service
        logger.info("VectorSearcher initialized")

    def search(
        self,
        query: str,
        top_k: int = 50,
        where: Optional[dict] = None,
    ) -> list[SearchResult]:
        """
        Perform dense vector similarity search.

        Args:
            query: The search query string.
            top_k: Number of top results to return.
            where: Optional metadata filter for ChromaDB.

        Returns:
            List of SearchResult objects sorted by relevance.
        """
        logger.debug(f"Vector search: query='{query[:100]}...', top_k={top_k}")

        # Generate query embedding
        query_embedding = self.embedding_service.embed_query(query)

        # Search ChromaDB
        results = self.chroma_client.search(
            query_embedding=query_embedding,
            n_results=top_k,
            where=where,
        )

        # Convert to SearchResult objects
        search_results: list[SearchResult] = []

        for i in range(len(results["ids"])):
            # ChromaDB returns distances (lower = more similar for cosine)
            # Convert to similarity score (higher = better)
            distance = results["distances"][i]
            similarity = 1.0 - distance  # Cosine distance → similarity

            search_results.append(
                SearchResult(
                    chunk_id=results["ids"][i],
                    text=results["documents"][i],
                    metadata=results["metadatas"][i],
                    score=max(0.0, min(1.0, similarity)),
                )
            )

        # Sort by score (descending)
        search_results.sort(key=lambda r: r.score, reverse=True)

        logger.info(
            f"Vector search returned {len(search_results)} results",
            extra={
                "query_preview": query[:50],
                "num_results": len(search_results),
                "top_score": search_results[0].score if search_results else 0,
            },
        )

        return search_results

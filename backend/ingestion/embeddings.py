"""
Financial RAG Platform — Embedding Service

Generates embeddings using SentenceTransformers with batching and caching.
Default model: BAAI/bge-small-en-v1.5
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import get_settings
from backend.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """
    Generates text embeddings using SentenceTransformers.

    Features:
        - Configurable model (default: BAAI/bge-small-en-v1.5)
        - Batch embedding generation for efficiency
        - LRU caching to avoid redundant computations
        - Consistent embedding dimensions
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.settings = get_settings()
        self.model_name = model_name or self.settings.embedding_model

        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        # Simple in-memory cache
        self._cache: dict[str, list[float]] = {}
        self._cache_max_size = 10000

        logger.info(
            f"Embedding model loaded: {self.model_name} "
            f"(dim={self.embedding_dim})"
        )

    def _cache_key(self, text: str) -> str:
        """Generate a cache key for a text string."""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def embed_query(self, query: str) -> list[float]:
        """
        Generate embedding for a single query string.

        For BGE models, prepends the recommended query prefix.

        Args:
            query: The query text to embed.

        Returns:
            Embedding vector as a list of floats.
        """
        # BGE models recommend a query prefix for retrieval
        if "bge" in self.model_name.lower():
            query = f"Represent this sentence for searching relevant passages: {query}"

        cache_key = self._cache_key(query)
        if cache_key in self._cache:
            return self._cache[cache_key]

        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        result = embedding.tolist()
        self._add_to_cache(cache_key, result)

        return result

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> list[list[float]]:
        """
        Generate embeddings for a batch of document texts.

        Args:
            texts: List of text strings to embed.
            batch_size: Number of texts to process in each batch.
            show_progress: Whether to show a progress bar.

        Returns:
            List of embedding vectors.
        """
        if not texts:
            return []

        logger.info(
            f"Generating embeddings for {len(texts)} texts "
            f"(batch_size={batch_size})"
        )

        # Check cache for each text
        results: list[Optional[list[float]]] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for i, text in enumerate(texts):
            cache_key = self._cache_key(text)
            if cache_key in self._cache:
                results[i] = self._cache[cache_key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        cache_hits = len(texts) - len(uncached_texts)
        if cache_hits > 0:
            logger.debug(f"Embedding cache: {cache_hits}/{len(texts)} hits")

        # Generate embeddings for uncached texts in batches
        if uncached_texts:
            all_embeddings = self.model.encode(
                uncached_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=show_progress,
            )

            for idx, embedding in zip(uncached_indices, all_embeddings):
                emb_list = embedding.tolist()
                results[idx] = emb_list
                self._add_to_cache(self._cache_key(texts[idx]), emb_list)

        logger.info(f"Generated {len(texts)} embeddings (dim={self.embedding_dim})")

        return results  # type: ignore[return-value]

    def _add_to_cache(self, key: str, value: list[float]) -> None:
        """Add an embedding to the cache, evicting old entries if needed."""
        if len(self._cache) >= self._cache_max_size:
            # Remove oldest 10% of cache entries
            keys_to_remove = list(self._cache.keys())[: self._cache_max_size // 10]
            for k in keys_to_remove:
                del self._cache[k]

        self._cache[key] = value

    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._cache.clear()
        logger.info("Embedding cache cleared")

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self.embedding_dim

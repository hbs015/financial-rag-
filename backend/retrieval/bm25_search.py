"""
Financial RAG Platform — BM25 Sparse Search

Implements BM25 (Best Matching 25) keyword-based search over the
document corpus as a complement to dense vector search.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from backend.retrieval.vector_search import SearchResult
from backend.vectordb.chroma_client import ChromaDBClient
from backend.logging_config import get_logger

logger = get_logger(__name__)


class BM25Searcher:
    """
    BM25 sparse keyword search over the document corpus.

    Builds a BM25 index from all documents in ChromaDB and performs
    keyword-based retrieval. The index is rebuilt when documents change.
    """

    def __init__(self, chroma_client: ChromaDBClient) -> None:
        self.chroma_client = chroma_client
        self._bm25: Optional[BM25Okapi] = None
        self._corpus_ids: list[str] = []
        self._corpus_texts: list[str] = []
        self._corpus_metadatas: list[dict[str, Any]] = []
        self._tokenized_corpus: list[list[str]] = []
        self._corpus_size: int = 0

        # Build initial index
        self._rebuild_index()
        logger.info("BM25Searcher initialized")

    def _tokenize(self, text: str) -> list[str]:
        """
        Tokenize text for BM25 indexing.

        Simple whitespace + punctuation tokenization with lowercasing
        and stopword-like filtering.
        """
        # Lowercase and split on non-alphanumeric characters
        tokens = re.findall(r"\b\w+\b", text.lower())

        # Remove very short tokens and common stopwords
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "shall", "can",
            "to", "of", "in", "for", "on", "with", "at", "by", "from",
            "as", "into", "about", "between", "through", "during",
            "and", "but", "or", "nor", "not", "so", "yet",
            "it", "its", "this", "that", "these", "those",
        }

        return [t for t in tokens if len(t) > 1 and t not in stopwords]

    def _rebuild_index(self) -> None:
        """Rebuild the BM25 index from current ChromaDB contents."""
        all_data = self.chroma_client.get_all_documents()

        self._corpus_ids = all_data.get("ids", [])
        self._corpus_texts = all_data.get("documents", [])
        self._corpus_metadatas = all_data.get("metadatas", [])

        if not self._corpus_texts:
            self._bm25 = None
            self._corpus_size = 0
            logger.debug("BM25 index: empty corpus")
            return

        # Tokenize all documents
        self._tokenized_corpus = [self._tokenize(text) for text in self._corpus_texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        self._corpus_size = len(self._corpus_texts)

        logger.info(
            f"BM25 index rebuilt: {self._corpus_size} documents",
            extra={"corpus_size": self._corpus_size},
        )

    def rebuild_index(self) -> None:
        """Public method to force a BM25 index rebuild."""
        self._rebuild_index()

    def search(self, query: str, top_k: int = 50) -> list[SearchResult]:
        """
        Perform BM25 keyword search.

        Args:
            query: The search query string.
            top_k: Number of top results to return.

        Returns:
            List of SearchResult objects sorted by BM25 score.
        """
        # Check if index needs rebuild (corpus size changed)
        current_count = self.chroma_client.count()
        if current_count != self._corpus_size:
            logger.debug(
                f"Corpus size changed ({self._corpus_size} → {current_count}), "
                "rebuilding BM25 index"
            )
            self._rebuild_index()

        if self._bm25 is None or not self._corpus_texts:
            logger.debug("BM25 search: empty corpus")
            return []

        # Tokenize query
        query_tokens = self._tokenize(query)
        if not query_tokens:
            logger.debug("BM25 search: no valid tokens in query")
            return []

        # Get BM25 scores
        scores = self._bm25.get_scores(query_tokens)

        # Create scored results
        scored_results: list[tuple[int, float]] = []
        for idx, score in enumerate(scores):
            if score > 0:
                scored_results.append((idx, float(score)))

        # Sort by score descending and take top_k
        scored_results.sort(key=lambda x: x[1], reverse=True)
        scored_results = scored_results[:top_k]

        # Normalize scores to [0, 1] range
        if scored_results:
            max_score = scored_results[0][1]
            if max_score > 0:
                scored_results = [(idx, score / max_score) for idx, score in scored_results]

        # Convert to SearchResult objects
        search_results: list[SearchResult] = []
        for idx, norm_score in scored_results:
            search_results.append(
                SearchResult(
                    chunk_id=self._corpus_ids[idx],
                    text=self._corpus_texts[idx],
                    metadata=self._corpus_metadatas[idx],
                    score=norm_score,
                )
            )

        logger.info(
            f"BM25 search returned {len(search_results)} results",
            extra={
                "query_preview": query[:50],
                "num_results": len(search_results),
                "top_score": search_results[0].score if search_results else 0,
            },
        )

        return search_results

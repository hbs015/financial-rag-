"""
Financial RAG Platform — Knowledge Base RAG Service

Main orchestrator for the persistent knowledge base RAG pipeline:
    Question → Hybrid Search → Reranking → LLM Generation → Answer
"""

from __future__ import annotations

import time
from typing import Any, Optional

from backend.config import get_settings
from backend.ingestion.embeddings import EmbeddingService
from backend.llm.generator import LLMGenerator
from backend.models.schemas import (
    QueryResponse,
    RetrievedChunk,
    SourceInfo,
)
from backend.retrieval.hybrid_search import HybridSearcher
from backend.retrieval.reranker import CrossEncoderReranker
from backend.vectordb.chroma_client import ChromaDBClient
from backend.logging_config import get_logger

logger = get_logger(__name__)


class KnowledgeBaseRAG:
    """
    Orchestrates the full RAG pipeline for the persistent knowledge base.

    Pipeline:
        1. Receive question
        2. Hybrid search (vector + BM25) → top 50 candidates
        3. Cross-encoder reranking → top 25 relevant chunks
        4. Build prompt with context
        5. LLM generation
        6. Extract source citations with page numbers
        7. Calculate confidence score
        8. Return structured response
    """

    def __init__(
        self,
        chroma_client: ChromaDBClient,
        embedding_service: EmbeddingService,
        reranker: CrossEncoderReranker,
        llm_generator: LLMGenerator,
    ) -> None:
        self.settings = get_settings()
        self.chroma_client = chroma_client
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.llm_generator = llm_generator

        # Initialize hybrid searcher
        self.hybrid_searcher = HybridSearcher(
            chroma_client=chroma_client,
            embedding_service=embedding_service,
        )

        logger.info("KnowledgeBaseRAG service initialized")

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
    ) -> QueryResponse:
        """
        Process a question through the full RAG pipeline.

        Args:
            question: The user's question.
            top_k: Number of final chunks to use for context.

        Returns:
            QueryResponse with answer, sources, confidence, and chunks.
        """
        start_time = time.time()
        top_k_retrieval = self.settings.top_k_retrieval
        top_k_rerank = top_k or self.settings.top_k_rerank

        logger.info(
            f"KnowledgeBase RAG query: '{question[:80]}...'",
            extra={"question_preview": question[:80]},
        )

        # Step 1: Check if knowledge base has documents
        if self.chroma_client.count() == 0:
            logger.warning("Knowledge base is empty — no documents indexed")
            elapsed = time.time() - start_time
            return QueryResponse(
                answer="The knowledge base is empty. Please upload PDF documents first.",
                sources=[],
                confidence=0.0,
                retrieved_chunks=[],
                query=question,
                processing_time_seconds=round(elapsed, 3),
            )

        # Step 2: Hybrid search (vector + BM25)
        logger.info("Step 1/4: Hybrid search...")
        search_results = self.hybrid_searcher.search(
            query=question,
            top_k=top_k_retrieval,
        )

        if not search_results:
            elapsed = time.time() - start_time
            return QueryResponse(
                answer="No relevant documents found for your question.",
                sources=[],
                confidence=0.0,
                retrieved_chunks=[],
                query=question,
                processing_time_seconds=round(elapsed, 3),
            )

        # Step 3: Cross-encoder reranking
        logger.info(f"Step 2/4: Reranking {len(search_results)} → top {top_k_rerank}...")
        reranked_results = self.reranker.rerank(
            query=question,
            results=search_results,
            top_k=top_k_rerank,
        )

        # Step 4: LLM generation
        logger.info(f"Step 3/4: Generating answer with {len(reranked_results)} chunks...")
        llm_output = self.llm_generator.generate(
            question=question,
            context_chunks=reranked_results,
        )

        # Step 5: Build response
        logger.info("Step 4/4: Building response...")
        elapsed = time.time() - start_time

        sources = [
            SourceInfo(
                filename=s["filename"],
                page_number=s["page_number"],
                chunk_id=s["chunk_id"],
                relevance_score=s["relevance_score"],
            )
            for s in llm_output["sources"]
        ]

        retrieved_chunks = [
            RetrievedChunk(
                chunk_id=r.chunk_id,
                text=r.text[:500],  # Truncate for response
                source_file=r.metadata.get("source_file", "unknown"),
                page=int(r.metadata.get("page", 0)),
                score=round(r.score, 4),
            )
            for r in reranked_results[:10]  # Return top 10 chunks
        ]

        response = QueryResponse(
            answer=llm_output["answer"],
            sources=sources,
            confidence=llm_output["confidence"],
            retrieved_chunks=retrieved_chunks,
            query=question,
            processing_time_seconds=round(elapsed, 3),
        )

        logger.info(
            f"RAG pipeline complete: {elapsed:.2f}s, "
            f"confidence={response.confidence:.2f}, "
            f"sources={len(response.sources)}",
            extra={
                "processing_time": elapsed,
                "confidence": response.confidence,
                "num_sources": len(response.sources),
            },
        )

        return response

    def rebuild_search_index(self) -> None:
        """Rebuild the BM25 search index after document changes."""
        self.hybrid_searcher.rebuild_bm25_index()
        logger.info("BM25 search index rebuilt")

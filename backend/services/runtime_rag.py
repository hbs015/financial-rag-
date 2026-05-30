"""
Financial RAG Platform — Runtime RAG Service

Handles real-time PDF question answering: upload a PDF and get
answers immediately without persisting to the knowledge base.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from backend.config import get_settings
from backend.ingestion.chunker import DocumentChunker
from backend.ingestion.embeddings import EmbeddingService
from backend.ingestion.parser import DocumentParser
from backend.llm.generator import LLMGenerator
from backend.models.schemas import (
    QueryResponse,
    RetrievedChunk,
    SourceInfo,
)
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.vector_search import SearchResult
from backend.logging_config import get_logger

logger = get_logger(__name__)


class RuntimeRAG:
    """
    Real-time RAG for immediate PDF question answering.

    Pipeline:
        1. Receive PDF + question
        2. Parse PDF → chunks
        3. Embed chunks (in-memory)
        4. Direct embedding similarity search (no persistent DB)
        5. Cross-encoder reranking
        6. LLM generation
        7. Return answer (no data persisted)

    This is useful for one-off queries where users don't want to
    add documents to the permanent knowledge base.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        reranker: CrossEncoderReranker,
        llm_generator: LLMGenerator,
    ) -> None:
        self.settings = get_settings()
        self.parser = DocumentParser()
        self.chunker = DocumentChunker()
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.llm_generator = llm_generator

        logger.info("RuntimeRAG service initialized")

    async def query_pdf(
        self,
        file_path: str | Path,
        filename: str,
        question: str,
        file_bytes: Optional[bytes] = None,
        top_k: int = 25,
    ) -> QueryResponse:
        """
        Parse a PDF and answer a question about it in real-time.

        Args:
            file_path: Path to the temporary PDF file.
            filename: Original filename.
            question: The question to answer.
            file_bytes: Raw bytes (for parser ID generation).
            top_k: Number of top chunks to use.

        Returns:
            QueryResponse with answer and sources.
        """
        start_time = time.time()

        logger.info(
            f"Runtime RAG: file={filename}, question='{question[:80]}...'",
            extra={"upload_filename": filename, "question_preview": question[:80]},
        )

        try:
            # Step 1: Parse PDF
            logger.info("Step 1/5: Parsing PDF...")
            documents = await self.parser.parse(
                file_path=file_path,
                original_filename=filename,
                file_bytes=file_bytes,
            )

            if not documents:
                elapsed = time.time() - start_time
                return QueryResponse(
                    answer="Failed to extract text from the uploaded PDF.",
                    sources=[],
                    confidence=0.0,
                    retrieved_chunks=[],
                    query=question,
                    processing_time_seconds=round(elapsed, 3),
                )

            # Step 2: Chunk
            logger.info(f"Step 2/5: Chunking {len(documents)} pages...")
            chunks = self.chunker.chunk_documents(documents)

            if not chunks:
                elapsed = time.time() - start_time
                return QueryResponse(
                    answer="No text content could be extracted from the PDF.",
                    sources=[],
                    confidence=0.0,
                    retrieved_chunks=[],
                    query=question,
                    processing_time_seconds=round(elapsed, 3),
                )

            # Step 3: Embed chunks
            logger.info(f"Step 3/5: Embedding {len(chunks)} chunks...")
            chunk_texts = [c.text for c in chunks]
            chunk_embeddings = self.embedding_service.embed_documents(chunk_texts)

            # Step 4: In-memory similarity search
            logger.info("Step 4/5: In-memory similarity search...")
            query_embedding = self.embedding_service.embed_query(question)

            # Compute cosine similarity manually
            import numpy as np

            query_vec = np.array(query_embedding)
            chunk_vecs = np.array(chunk_embeddings)

            # Cosine similarity (vectors are already normalized)
            similarities = np.dot(chunk_vecs, query_vec)

            # Create SearchResult objects
            search_results: list[SearchResult] = []
            for i, (chunk, sim) in enumerate(zip(chunks, similarities)):
                search_results.append(
                    SearchResult(
                        chunk_id=chunk.metadata.get("chunk_id", f"runtime_c{i}"),
                        text=chunk.text,
                        metadata=chunk.metadata,
                        score=float(max(0.0, min(1.0, sim))),
                    )
                )

            # Sort by score
            search_results.sort(key=lambda r: r.score, reverse=True)
            search_results = search_results[: self.settings.top_k_retrieval]

            # Step 5: Rerank
            logger.info(f"Step 5/5: Reranking → top {top_k}...")
            reranked = self.reranker.rerank(
                query=question,
                results=search_results,
                top_k=top_k,
            )

            # Generate answer
            llm_output = self.llm_generator.generate(
                question=question,
                context_chunks=reranked,
            )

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
                    text=r.text[:500],
                    source_file=r.metadata.get("source_file", "unknown"),
                    page=int(r.metadata.get("page", 0)),
                    score=round(r.score, 4),
                )
                for r in reranked[:10]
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
                f"Runtime RAG complete: {elapsed:.2f}s, "
                f"confidence={response.confidence:.2f}",
            )

            return response

        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"Runtime RAG failed: {e}", exc_info=True)
            return QueryResponse(
                answer=f"An error occurred while processing your request: {str(e)}",
                sources=[],
                confidence=0.0,
                retrieved_chunks=[],
                query=question,
                processing_time_seconds=round(elapsed, 3),
            )

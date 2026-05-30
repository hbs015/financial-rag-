"""
Financial RAG Platform — FastAPI Application Entry Point

Initializes and configures the FastAPI application with:
- CORS middleware
- Lifespan handler for service initialization
- API router registration
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_settings
from backend.logging_config import setup_logging, get_logger

# Initialize logging first
setup_logging()
logger = get_logger(__name__)

# ── Global Application State ─────────────────────────────────

app_state: dict[str, Any] = {}


# ── Lifespan Handler ─────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    Initializes all services on startup and cleans up on shutdown.
    Components are initialized lazily to allow the server to start
    even if some components are temporarily unavailable.
    """
    logger.info("=" * 60)
    logger.info("Financial RAG Platform — Starting up...")
    logger.info("=" * 60)

    settings = get_settings()

    # ── Initialize ChromaDB ───────────────────────────────────
    try:
        from backend.vectordb.chroma_client import ChromaDBClient

        chroma_client = ChromaDBClient()
        app_state["chroma_client"] = chroma_client
        logger.info("✓ ChromaDB initialized")
    except Exception as e:
        logger.error(f"✗ ChromaDB initialization failed: {e}")
        app_state["chroma_client"] = None

    # ── Initialize Embedding Service ──────────────────────────
    try:
        from backend.ingestion.embeddings import EmbeddingService

        embedding_service = EmbeddingService()
        app_state["embedding_service"] = embedding_service
        logger.info("✓ Embedding service initialized")
    except Exception as e:
        logger.error(f"✗ Embedding service initialization failed: {e}")
        app_state["embedding_service"] = None

    # ── Initialize Reranker ───────────────────────────────────
    try:
        from backend.retrieval.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        app_state["reranker"] = reranker
        logger.info("✓ Cross-encoder reranker initialized")
    except Exception as e:
        logger.error(f"✗ Reranker initialization failed: {e}")
        app_state["reranker"] = None

    # ── Initialize LLM Generator ──────────────────────────────
    try:
        from backend.llm.generator import LLMGenerator

        llm_generator = LLMGenerator()
        app_state["llm_generator"] = llm_generator
        logger.info(f"✓ LLM generator initialized (provider: {settings.llm_provider})")
    except Exception as e:
        logger.error(f"✗ LLM generator initialization failed: {e}")
        app_state["llm_generator"] = None

    # ── Initialize Document Parser ────────────────────────────
    try:
        from backend.ingestion.parser import DocumentParser

        parser = DocumentParser()
        app_state["parser"] = parser
        logger.info("✓ Document parser initialized")
    except Exception as e:
        logger.error(f"✗ Document parser initialization failed: {e}")
        app_state["parser"] = None

    # ── Initialize Document Chunker ───────────────────────────
    try:
        from backend.ingestion.chunker import DocumentChunker

        chunker = DocumentChunker()
        app_state["chunker"] = chunker
        logger.info("✓ Document chunker initialized")
    except Exception as e:
        logger.error(f"✗ Document chunker initialization failed: {e}")
        app_state["chunker"] = None

    # ── Initialize Knowledge Base RAG ─────────────────────────
    try:
        if all(
            app_state.get(k)
            for k in ["chroma_client", "embedding_service", "reranker", "llm_generator"]
        ):
            from backend.services.knowledge_base_rag import KnowledgeBaseRAG

            kb_rag = KnowledgeBaseRAG(
                chroma_client=app_state["chroma_client"],
                embedding_service=app_state["embedding_service"],
                reranker=app_state["reranker"],
                llm_generator=app_state["llm_generator"],
            )
            app_state["kb_rag"] = kb_rag
            logger.info("✓ Knowledge Base RAG service initialized")
        else:
            logger.warning(
                "✗ Knowledge Base RAG: Skipped — missing dependencies"
            )
            app_state["kb_rag"] = None
    except Exception as e:
        logger.error(f"✗ Knowledge Base RAG initialization failed: {e}")
        app_state["kb_rag"] = None

    # ── Initialize Runtime RAG ────────────────────────────────
    try:
        if all(
            app_state.get(k)
            for k in ["embedding_service", "reranker", "llm_generator"]
        ):
            from backend.services.runtime_rag import RuntimeRAG

            runtime_rag = RuntimeRAG(
                embedding_service=app_state["embedding_service"],
                reranker=app_state["reranker"],
                llm_generator=app_state["llm_generator"],
            )
            app_state["runtime_rag"] = runtime_rag
            logger.info("✓ Runtime RAG service initialized")
        else:
            logger.warning("✗ Runtime RAG: Skipped — missing dependencies")
            app_state["runtime_rag"] = None
    except Exception as e:
        logger.error(f"✗ Runtime RAG initialization failed: {e}")
        app_state["runtime_rag"] = None

    logger.info("=" * 60)
    logger.info("Financial RAG Platform — Ready!")
    logger.info(f"  ChromaDB:   {'✓' if app_state.get('chroma_client') else '✗'}")
    logger.info(f"  Embeddings: {'✓' if app_state.get('embedding_service') else '✗'}")
    logger.info(f"  Reranker:   {'✓' if app_state.get('reranker') else '✗'}")
    logger.info(f"  LLM:        {'✓' if app_state.get('llm_generator') else '✗'}")
    logger.info(f"  KB RAG:     {'✓' if app_state.get('kb_rag') else '✗'}")
    logger.info(f"  Runtime RAG:{'✓' if app_state.get('runtime_rag') else '✗'}")
    logger.info("=" * 60)

    yield

    # ── Shutdown ──────────────────────────────────────────────
    logger.info("Financial RAG Platform — Shutting down...")
    app_state.clear()
    logger.info("Shutdown complete.")


# ── FastAPI Application ──────────────────────────────────────


app = FastAPI(
    title="Financial RAG Platform",
    description=(
        "Production-grade Retrieval-Augmented Generation platform for "
        "financial document analysis. Supports PDF upload, hybrid search, "
        "cross-encoder reranking, and LLM-powered question answering."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS Middleware ──────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Routes ──────────────────────────────────────────

from backend.api.routes import router

app.include_router(router)


# ── Root Endpoint ─────────────────────────────────────────────


@app.get("/", tags=["System"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Financial RAG Platform",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }

"""
Financial RAG Platform — API Routes

FastAPI router with endpoints for document upload, querying,
health checks, and document management.
"""

from __future__ import annotations

import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
)
from fastapi.responses import JSONResponse

from backend.config import get_settings
from backend.models.schemas import (
    DeleteResponse,
    DocumentInfo,
    ErrorResponse,
    HealthResponse,
    ComponentHealth,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)
from backend.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter()


# ── Dependency: API Key Validation ────────────────────────────


async def verify_api_key(
    x_api_key: Optional[str] = Header(None),
) -> None:
    """Validate API key if configured."""
    settings = get_settings()
    if settings.api_key:
        if not x_api_key or x_api_key != settings.api_key:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key",
            )


# ── Helper: Get services from app state ───────────────────────


def _get_services():
    """Get initialized services from the module-level state."""
    from backend.main import app_state
    return app_state


# ── GET /health ───────────────────────────────────────────────


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns the status of all platform components.
    """
    services = _get_services()
    components: dict[str, ComponentHealth] = {}

    # Check ChromaDB
    try:
        if services.get("chroma_client"):
            is_healthy = services["chroma_client"].health_check()
            count = services["chroma_client"].count()
            components["chromadb"] = ComponentHealth(
                status="healthy" if is_healthy else "unhealthy",
                details=f"{count} chunks indexed",
            )
        else:
            components["chromadb"] = ComponentHealth(
                status="not_initialized", details="ChromaDB client not available"
            )
    except Exception as e:
        components["chromadb"] = ComponentHealth(
            status="unhealthy", details=str(e)
        )

    # Check Embedding Service
    try:
        if services.get("embedding_service"):
            components["embeddings"] = ComponentHealth(
                status="healthy",
                details=f"Model: {services['embedding_service'].model_name}, "
                        f"dim={services['embedding_service'].dimension}",
            )
        else:
            components["embeddings"] = ComponentHealth(
                status="not_initialized", details="Embedding service not available"
            )
    except Exception as e:
        components["embeddings"] = ComponentHealth(
            status="unhealthy", details=str(e)
        )

    # Check LLM
    try:
        if services.get("llm_generator"):
            components["llm"] = ComponentHealth(
                status="healthy",
                details=f"Provider: {get_settings().llm_provider}, "
                        f"Model: {get_settings().ollama_model if get_settings().llm_provider == 'ollama' else get_settings().hf_model}",
            )
        else:
            components["llm"] = ComponentHealth(
                status="not_initialized", details="LLM generator not available"
            )
    except Exception as e:
        components["llm"] = ComponentHealth(
            status="unhealthy", details=str(e)
        )

    # Check Reranker
    try:
        if services.get("reranker"):
            components["reranker"] = ComponentHealth(
                status="healthy",
                details=f"Model: {services['reranker'].model_name}",
            )
        else:
            components["reranker"] = ComponentHealth(
                status="not_initialized", details="Reranker not available"
            )
    except Exception as e:
        components["reranker"] = ComponentHealth(
            status="unhealthy", details=str(e)
        )

    # Overall status
    all_healthy = all(
        c.status == "healthy" for c in components.values()
    )

    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        timestamp=datetime.now(timezone.utc).isoformat(),
        components=components,
    )


# ── POST /upload ──────────────────────────────────────────────


@router.post(
    "/upload",
    response_model=UploadResponse,
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)
async def upload_document(
    file: UploadFile = File(..., description="PDF file to upload"),
) -> UploadResponse:
    """
    Upload a PDF document to the persistent knowledge base.

    The document will be parsed, chunked, embedded, and stored in ChromaDB.
    """
    settings = get_settings()
    services = _get_services()

    # ── Validate file type ────────────────────────────────────
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Only PDF files are accepted. Got: {file.filename}",
        )

    # ── Validate content type ─────────────────────────────────
    if file.content_type and file.content_type != "application/pdf":
        # Some clients may not set content_type, so we only reject if it's set and wrong
        if "pdf" not in file.content_type.lower():
            raise HTTPException(
                status_code=400,
                detail=f"Invalid content type: {file.content_type}. Expected application/pdf.",
            )

    # ── Read and validate file size ───────────────────────────
    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    if len(file_bytes) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File size ({len(file_bytes) / (1024*1024):.1f} MB) "
                   f"exceeds maximum allowed size ({settings.max_file_size_mb} MB)",
        )

    logger.info(
        f"Uploading document: {file.filename} ({len(file_bytes) / 1024:.1f} KB)",
        extra={"upload_filename": file.filename, "size_bytes": len(file_bytes)},
    )

    # ── Save to temporary file ────────────────────────────────
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False
        ) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        # ── Parse PDF ─────────────────────────────────────────
        logger.info("Parsing PDF...")
        parser = services.get("parser")
        if not parser:
            from backend.ingestion.parser import DocumentParser
            parser = DocumentParser()

        documents = await parser.parse(
            file_path=tmp_path,
            original_filename=file.filename,
            file_bytes=file_bytes,
        )

        if not documents:
            raise HTTPException(
                status_code=422,
                detail="Failed to extract any text from the PDF",
            )

        # ── Chunk documents ───────────────────────────────────
        logger.info(f"Chunking {len(documents)} pages...")
        chunker = services.get("chunker")
        if not chunker:
            from backend.ingestion.chunker import DocumentChunker
            chunker = DocumentChunker()

        chunks = chunker.chunk_documents(documents)

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No text chunks could be created from the document",
            )

        # ── Generate embeddings ───────────────────────────────
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        embedding_service = services["embedding_service"]

        chunk_texts = [c.text for c in chunks]
        embeddings = embedding_service.embed_documents(chunk_texts)

        # ── Store in ChromaDB ─────────────────────────────────
        logger.info("Storing in ChromaDB...")
        chroma_client = services["chroma_client"]

        # Add upload timestamp to metadata
        upload_date = datetime.now(timezone.utc).isoformat()
        chunk_ids = [c.metadata["chunk_id"] for c in chunks]
        chunk_metadatas = [
            {**c.metadata, "upload_date": upload_date}
            for c in chunks
        ]

        chroma_client.insert(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=chunk_texts,
            metadatas=chunk_metadatas,
        )

        # ── Rebuild BM25 index ────────────────────────────────
        kb_rag = services.get("kb_rag")
        if kb_rag:
            kb_rag.rebuild_search_index()

        document_id = documents[0].metadata.get("document_id", "unknown")

        logger.info(
            f"Upload complete: {file.filename} → {len(chunks)} chunks",
            extra={
                "document_id": document_id,
                "upload_filename": file.filename,
                "num_chunks": len(chunks),
                "num_pages": len(documents),
            },
        )

        return UploadResponse(
            document_id=document_id,
            filename=file.filename,
            num_chunks=len(chunks),
            num_pages=len(documents),
            status="success",
            message=f"Document '{file.filename}' uploaded and indexed successfully. "
                    f"Created {len(chunks)} chunks from {len(documents)} pages.",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process document: {str(e)}",
        )
    finally:
        # Clean up temporary file
        try:
            if "tmp_path" in locals():
                os.unlink(tmp_path)
        except OSError:
            pass


# ── POST /query ───────────────────────────────────────────────


@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["Query"],
    dependencies=[Depends(verify_api_key)],
)
async def query_knowledge_base(
    request: QueryRequest,
) -> QueryResponse:
    """
    Query the persistent knowledge base.

    Performs hybrid search, reranking, and LLM generation.
    """
    settings = get_settings()
    services = _get_services()

    # Validate query length
    if len(request.question) > settings.max_query_length:
        raise HTTPException(
            status_code=400,
            detail=f"Query too long ({len(request.question)} chars). "
                   f"Maximum: {settings.max_query_length} chars.",
        )

    logger.info(
        f"Query: '{request.question[:80]}...'",
        extra={"question_preview": request.question[:80]},
    )

    kb_rag = services.get("kb_rag")
    if not kb_rag:
        raise HTTPException(
            status_code=503,
            detail="Knowledge base RAG service is not initialized. "
                   "Please check that all components are running.",
        )

    try:
        response = kb_rag.query(
            question=request.question,
            top_k=request.top_k,
        )
        return response

    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process query: {str(e)}",
        )


# ── GET /documents ────────────────────────────────────────────


@router.get(
    "/documents",
    response_model=list[DocumentInfo],
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)
async def list_documents() -> list[DocumentInfo]:
    """List all indexed documents in the knowledge base."""
    services = _get_services()
    chroma_client = services.get("chroma_client")

    if not chroma_client:
        raise HTTPException(
            status_code=503, detail="ChromaDB not initialized"
        )

    try:
        docs = chroma_client.get_unique_documents()
        return [
            DocumentInfo(
                document_id=d["document_id"],
                filename=d["filename"],
                num_chunks=d["num_chunks"],
                upload_date=d.get("upload_date", "unknown"),
            )
            for d in docs
        ]
    except Exception as e:
        logger.error(f"Failed to list documents: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── DELETE /documents/{document_id} ──────────────────────────


@router.delete(
    "/documents/{document_id}",
    response_model=DeleteResponse,
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)
async def delete_document(document_id: str) -> DeleteResponse:
    """
    Delete a document and all its chunks from the knowledge base.
    """
    services = _get_services()
    chroma_client = services.get("chroma_client")

    if not chroma_client:
        raise HTTPException(
            status_code=503, detail="ChromaDB not initialized"
        )

    try:
        chunks_removed = chroma_client.delete_by_doc_id(document_id)

        if chunks_removed == 0:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{document_id}' not found in the knowledge base",
            )

        # Rebuild BM25 index
        kb_rag = services.get("kb_rag")
        if kb_rag:
            kb_rag.rebuild_search_index()

        logger.info(
            f"Deleted document: {document_id} ({chunks_removed} chunks)",
            extra={"document_id": document_id, "chunks_removed": chunks_removed},
        )

        return DeleteResponse(
            document_id=document_id,
            status="deleted",
            message=f"Document '{document_id}' and {chunks_removed} chunks deleted successfully",
            chunks_removed=chunks_removed,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

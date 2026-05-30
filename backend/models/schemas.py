"""
Financial RAG Platform — Pydantic Models / Schemas

Request and response models for the API layer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ── Source Citation ────────────────────────────────────────────


class SourceInfo(BaseModel):
    """A source citation from a retrieved document chunk."""

    filename: str = Field(..., description="Source PDF filename")
    page_number: int = Field(..., description="Page number in the source PDF")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    relevance_score: float = Field(
        ..., ge=0.0, le=1.0, description="Relevance score of this chunk"
    )


# ── Retrieved Chunk ───────────────────────────────────────────


class RetrievedChunk(BaseModel):
    """A chunk of text retrieved from the knowledge base."""

    chunk_id: str
    text: str
    source_file: str
    page: int
    score: float


# ── Query ─────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    """Request model for querying the knowledge base."""

    question: str = Field(
        ..., min_length=3, max_length=2000, description="The question to ask"
    )
    top_k: int = Field(
        default=25, ge=1, le=100, description="Number of top results to return"
    )


class QueryResponse(BaseModel):
    """Response model for a knowledge base query."""

    answer: str = Field(..., description="Generated answer")
    sources: list[SourceInfo] = Field(
        default_factory=list, description="Source citations"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score of the answer"
    )
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list, description="Retrieved document chunks"
    )
    query: str = Field(..., description="Original query")
    processing_time_seconds: float = Field(
        ..., description="Total processing time in seconds"
    )


# ── Upload ────────────────────────────────────────────────────


class UploadResponse(BaseModel):
    """Response model for document upload."""

    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    num_chunks: int = Field(..., description="Number of chunks created")
    num_pages: int = Field(..., description="Number of pages parsed")
    status: str = Field(default="success", description="Upload status")
    message: str = Field(default="Document uploaded and indexed successfully")


# ── Document Info ─────────────────────────────────────────────


class DocumentInfo(BaseModel):
    """Information about an indexed document."""

    document_id: str
    filename: str
    num_chunks: int
    upload_date: str
    file_size_bytes: Optional[int] = None


# ── Health ────────────────────────────────────────────────────


class ComponentHealth(BaseModel):
    """Health status of an individual component."""

    status: str = Field(..., description="Component status: healthy / unhealthy")
    details: Optional[str] = None


class HealthResponse(BaseModel):
    """Response model for the health check endpoint."""

    status: str = Field(..., description="Overall platform status")
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat(),
        description="Health check timestamp",
    )
    components: dict[str, ComponentHealth] = Field(
        default_factory=dict, description="Individual component health"
    )


# ── Delete ────────────────────────────────────────────────────


class DeleteResponse(BaseModel):
    """Response model for document deletion."""

    document_id: str
    status: str = "deleted"
    message: str = "Document and associated chunks deleted successfully"
    chunks_removed: int = 0


# ── Error ─────────────────────────────────────────────────────


class ErrorResponse(BaseModel):
    """Standard error response model."""

    error: str
    detail: str
    status_code: int

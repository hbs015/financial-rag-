"""
Financial RAG Platform — Configuration Module

Centralized configuration using Pydantic Settings.
All values are configurable via environment variables or .env file.
"""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM Provider ──────────────────────────────────────────
    llm_provider: Literal["ollama", "huggingface", "gemini"] = "ollama"

    # ── Ollama ────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3:8b"

    # ── HuggingFace ───────────────────────────────────────────
    hf_api_token: Optional[str] = None
    hf_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    # ── Gemini (Google AI Studio — free tier available) ───────
    gemini_api_key: Optional[str] = None
    # Free-tier models: gemini-2.0-flash, gemini-1.5-flash, gemini-2.5-flash-preview
    gemini_model: str = "gemini-2.0-flash"


    # ── LlamaParse ────────────────────────────────────────────
    llama_cloud_api_key: Optional[str] = None
    llama_cloud_base_url: Optional[str] = None

    # ── Embedding Model ───────────────────────────────────────
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # ── ChromaDB ──────────────────────────────────────────────
    chroma_db_path: str = "./chroma_db"
    chroma_collection: str = "financial_docs"

    # ── Chunking ──────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 200
    # "semantic" = keep tables/sections intact; "character" = legacy splitter only
    chunk_strategy: Literal["semantic", "character"] = "semantic"
    # Optional regex shortcuts for quarterly reports (off = LLM answers from context)
    use_structured_financial_extractors: bool = False

    # ── Retrieval ─────────────────────────────────────────────
    vector_search_weight: float = 0.7
    bm25_search_weight: float = 0.3
    top_k_retrieval: int = 50
    top_k_rerank: int = 25

    # ── Reranker ──────────────────────────────────────────────
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Security ──────────────────────────────────────────────
    max_file_size_mb: int = 50
    max_query_length: int = 2000
    api_key: Optional[str] = None

    # ── Server ────────────────────────────────────────────────
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    frontend_port: int = 8501

    # ── Logging ───────────────────────────────────────────────
    log_level: str = "INFO"
    log_file: str = "logs/rag_platform.log"

    # ── Derived Properties ────────────────────────────────────
    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def upload_dir(self) -> Path:
        path = Path("uploads")
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def log_dir(self) -> Path:
        path = Path(self.log_file).parent
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()

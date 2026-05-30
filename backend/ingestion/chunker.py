"""
Financial RAG Platform — Document Chunker

Splits parsed documents into chunks using LangChain's RecursiveCharacterTextSplitter.
Preserves and propagates metadata through chunks.
"""

from __future__ import annotations

import uuid
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_settings
from backend.ingestion.cleaner import TextCleaner
from backend.ingestion.parser import ParsedDocument
from backend.logging_config import get_logger

logger = get_logger(__name__)


class DocumentChunk:
    """A chunk of text from a parsed document with full metadata."""

    def __init__(self, text: str, metadata: dict) -> None:
        self.text = text
        self.metadata = metadata
        self.page_content = text  # LangChain compatibility

    def __repr__(self) -> str:
        return (
            f"DocumentChunk(id={self.metadata.get('chunk_id', '?')}, "
            f"source={self.metadata.get('source_file', '?')}, "
            f"page={self.metadata.get('page', '?')}, "
            f"len={len(self.text)})"
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "text": self.text,
            "metadata": self.metadata,
        }


class DocumentChunker:
    """
    Splits parsed documents into overlapping chunks for embedding.

    Uses LangChain's RecursiveCharacterTextSplitter with configurable
    chunk size and overlap. Cleans text before chunking and preserves
    all document metadata through the process.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        self.settings = get_settings()
        self.chunk_size = chunk_size or self.settings.chunk_size
        self.chunk_overlap = chunk_overlap or self.settings.chunk_overlap
        self.cleaner = TextCleaner()

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",     # Paragraph breaks
                "\n",       # Line breaks
                ". ",       # Sentence boundaries
                ", ",       # Clause boundaries
                " ",        # Word boundaries
                "",         # Character-level fallback
            ],
            is_separator_regex=False,
        )

        logger.info(
            f"DocumentChunker initialized: chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}"
        )

    def chunk_documents(
        self,
        documents: list[ParsedDocument],
        clean: bool = True,
    ) -> list[DocumentChunk]:
        """
        Split a list of parsed documents into chunks.

        Args:
            documents: List of ParsedDocument objects from the parser.
            clean: Whether to clean text before chunking.

        Returns:
            List of DocumentChunk objects with propagated metadata.
        """
        all_chunks: list[DocumentChunk] = []
        document_id = documents[0].metadata.get("document_id", "unknown") if documents else "unknown"

        logger.info(
            f"Chunking {len(documents)} document pages",
            extra={"document_id": document_id},
        )

        for doc in documents:
            text = doc.text
            if clean:
                text = self.cleaner.clean(text)

            if not text or not text.strip():
                logger.debug(
                    f"Skipping empty page {doc.metadata.get('page', '?')} "
                    f"from {doc.metadata.get('source_file', '?')}"
                )
                continue

            # Split the page text into chunks
            text_chunks = self.splitter.split_text(text)

            for chunk_idx, chunk_text in enumerate(text_chunks):
                chunk_id = f"{document_id}_p{doc.metadata.get('page', 0)}_c{chunk_idx}"

                chunk_metadata = {
                    **doc.metadata,  # Inherit all document metadata
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_idx,
                    "chunk_size": len(chunk_text),
                    "total_chunks_in_page": len(text_chunks),
                }

                all_chunks.append(
                    DocumentChunk(text=chunk_text, metadata=chunk_metadata)
                )

        logger.info(
            f"Created {len(all_chunks)} chunks from {len(documents)} pages",
            extra={
                "document_id": document_id,
                "num_chunks": len(all_chunks),
                "num_pages": len(documents),
                "avg_chunk_size": (
                    sum(len(c.text) for c in all_chunks) / len(all_chunks)
                    if all_chunks
                    else 0
                ),
            },
        )

        return all_chunks

    def chunk_text(self, text: str, metadata: Optional[dict] = None) -> list[DocumentChunk]:
        """
        Chunk a single text string.

        Convenience method for chunking text that's not from a ParsedDocument.

        Args:
            text: Text to chunk.
            metadata: Optional base metadata to attach to chunks.

        Returns:
            List of DocumentChunk objects.
        """
        metadata = metadata or {}
        text_chunks = self.splitter.split_text(text)
        chunks: list[DocumentChunk] = []

        for idx, chunk_text in enumerate(text_chunks):
            chunk_metadata = {
                **metadata,
                "chunk_id": f"{metadata.get('document_id', 'unknown')}_c{idx}",
                "chunk_index": idx,
                "chunk_size": len(chunk_text),
            }
            chunks.append(DocumentChunk(text=chunk_text, metadata=chunk_metadata))

        return chunks

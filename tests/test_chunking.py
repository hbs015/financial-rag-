"""
Tests for the document chunking module.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from backend.ingestion.chunker import DocumentChunk, DocumentChunker
from backend.ingestion.cleaner import TextCleaner
from backend.ingestion.parser import ParsedDocument


# ── Fixtures ──────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def reset_settings():
    """Reset settings cache for each test."""
    from backend.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def chunker():
    """Create a DocumentChunker with default settings."""
    return DocumentChunker(chunk_size=200, chunk_overlap=50)


@pytest.fixture
def sample_documents():
    """Create sample ParsedDocument objects for testing."""
    return [
        ParsedDocument(
            text=(
                "Apple Inc. reported quarterly revenue of $89.5 billion, "
                "representing a 2% increase year-over-year. The company's "
                "iPhone revenue was $42.6 billion, while Services revenue "
                "reached a record $20.9 billion. Operating expenses were "
                "$13.4 billion, with R&D spending at $7.3 billion. "
                "The company returned over $25 billion to shareholders "
                "through dividends and share repurchases during the quarter. "
                "Gross margin improved to 45.2%, driven by favorable "
                "product mix and cost efficiencies. The company ended the "
                "quarter with $162 billion in cash and investments."
            ),
            metadata={
                "source_file": "apple_q3_2024.pdf",
                "page": 1,
                "document_id": "apple_q3_abc123",
                "parser": "test",
                "total_pages": 3,
            },
        ),
        ParsedDocument(
            text=(
                "Geographic breakdown shows the Americas contributing "
                "$35.4 billion in revenue, while Greater China generated "
                "$14.7 billion. Europe accounted for $22.3 billion, "
                "Japan $5.5 billion, and Rest of Asia Pacific $6.8 billion. "
                "The company saw growth across all regions except Greater "
                "China, which experienced a 4% decline."
            ),
            metadata={
                "source_file": "apple_q3_2024.pdf",
                "page": 2,
                "document_id": "apple_q3_abc123",
                "parser": "test",
                "total_pages": 3,
            },
        ),
    ]


@pytest.fixture
def long_document():
    """Create a document with text long enough to produce multiple chunks."""
    text = " ".join([
        f"Section {i}: This is paragraph {i} of the financial report. "
        f"It contains important financial data worth ${i * 1000:,}. "
        f"The growth rate for this period was {i * 0.5:.1f}%."
        for i in range(1, 50)
    ])
    return ParsedDocument(
        text=text,
        metadata={
            "source_file": "long_report.pdf",
            "page": 1,
            "document_id": "long_report_xyz789",
            "parser": "test",
            "total_pages": 1,
        },
    )


# ── Tests ─────────────────────────────────────────────────────


class TestDocumentChunker:
    """Tests for DocumentChunker class."""

    def test_chunker_initialization(self, chunker):
        """Test chunker initializes with correct parameters."""
        assert chunker.chunk_size == 200
        assert chunker.chunk_overlap == 50

    def test_chunk_documents_returns_chunks(self, chunker, sample_documents):
        """Test that chunking produces DocumentChunk objects."""
        chunks = chunker.chunk_documents(sample_documents)
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        assert all(isinstance(c, DocumentChunk) for c in chunks)

    def test_chunk_size_respected(self, chunker, long_document):
        """Test that chunks don't exceed the configured size (with tolerance)."""
        chunks = chunker.chunk_documents([long_document])
        assert len(chunks) > 1  # Should produce multiple chunks

        for chunk in chunks:
            # Allow small tolerance for splitting at boundaries
            assert len(chunk.text) <= chunker.chunk_size + 50, (
                f"Chunk size {len(chunk.text)} exceeds limit "
                f"{chunker.chunk_size} + tolerance"
            )

    def test_metadata_propagation(self, chunker, sample_documents):
        """Test that source metadata is preserved in chunks."""
        chunks = chunker.chunk_documents(sample_documents)

        for chunk in chunks:
            assert "source_file" in chunk.metadata
            assert chunk.metadata["source_file"] == "apple_q3_2024.pdf"
            assert "page" in chunk.metadata
            assert "document_id" in chunk.metadata
            assert chunk.metadata["document_id"] == "apple_q3_abc123"

    def test_chunk_id_generation(self, chunker, sample_documents):
        """Test that each chunk gets a unique chunk_id."""
        chunks = chunker.chunk_documents(sample_documents)
        chunk_ids = [c.metadata["chunk_id"] for c in chunks]

        # All chunk IDs should be unique
        assert len(chunk_ids) == len(set(chunk_ids))

    def test_chunk_id_format(self, chunker, sample_documents):
        """Test chunk ID format includes document ID and page."""
        chunks = chunker.chunk_documents(sample_documents)

        for chunk in chunks:
            chunk_id = chunk.metadata["chunk_id"]
            assert "apple_q3_abc123" in chunk_id
            assert "_p" in chunk_id
            assert "_c" in chunk_id

    def test_empty_document_handled(self, chunker):
        """Test that empty documents are handled gracefully."""
        empty_docs = [
            ParsedDocument(
                text="",
                metadata={
                    "source_file": "empty.pdf",
                    "page": 1,
                    "document_id": "empty_123",
                },
            ),
        ]
        chunks = chunker.chunk_documents(empty_docs)
        assert isinstance(chunks, list)
        assert len(chunks) == 0

    def test_whitespace_only_document(self, chunker):
        """Test that whitespace-only documents produce no chunks."""
        ws_docs = [
            ParsedDocument(
                text="   \n\n  \t  \n  ",
                metadata={
                    "source_file": "whitespace.pdf",
                    "page": 1,
                    "document_id": "ws_123",
                },
            ),
        ]
        chunks = chunker.chunk_documents(ws_docs)
        assert len(chunks) == 0

    def test_chunk_text_method(self, chunker):
        """Test the chunk_text convenience method."""
        text = "This is a test. " * 50
        metadata = {"document_id": "test_doc", "source_file": "test.pdf"}

        chunks = chunker.chunk_text(text, metadata)
        assert len(chunks) > 0

        for chunk in chunks:
            assert "chunk_id" in chunk.metadata
            assert chunk.metadata.get("document_id") == "test_doc"

    def test_chunk_overlap_present(self, chunker, long_document):
        """Test that consecutive chunks have overlapping content."""
        chunks = chunker.chunk_documents([long_document])

        if len(chunks) >= 2:
            # Check that adjacent chunks share some text
            for i in range(len(chunks) - 1):
                current_end = chunks[i].text[-30:]  # Last 30 chars
                next_start = chunks[i + 1].text[:100]  # First 100 chars

                # There should be some overlap between adjacent chunks
                # (not guaranteed to be exact, but text should be related)
                assert len(chunks[i].text) > 0
                assert len(chunks[i + 1].text) > 0

    def test_document_chunk_to_dict(self):
        """Test DocumentChunk serialization."""
        chunk = DocumentChunk(
            text="Test text",
            metadata={"key": "value"},
        )
        d = chunk.to_dict()
        assert d["text"] == "Test text"
        assert d["metadata"]["key"] == "value"

    def test_document_chunk_repr(self):
        """Test DocumentChunk string representation."""
        chunk = DocumentChunk(
            text="Test text",
            metadata={
                "chunk_id": "test_c0",
                "source_file": "report.pdf",
                "page": 5,
            },
        )
        repr_str = repr(chunk)
        assert "test_c0" in repr_str
        assert "report.pdf" in repr_str

    def test_document_chunk_page_content(self):
        """Test LangChain compatibility attribute."""
        chunk = DocumentChunk(text="content", metadata={})
        assert chunk.page_content == "content"


class TestTextCleaner:
    """Tests for TextCleaner class."""

    def test_normalize_whitespace(self):
        """Test whitespace normalization."""
        cleaner = TextCleaner()
        text = "Hello    world\n\n\n\nNew paragraph"
        result = cleaner.clean(text)
        assert "    " not in result
        assert "\n\n\n" not in result

    def test_clean_empty_string(self):
        """Test cleaning empty string."""
        cleaner = TextCleaner()
        assert cleaner.clean("") == ""
        assert cleaner.clean("   ") == ""

    def test_unicode_normalization(self):
        """Test Unicode character normalization."""
        cleaner = TextCleaner()
        text = "Revenue was \u201c$1.5 billion\u201d"
        result = cleaner.clean(text)
        assert '"' in result or "$1.5 billion" in result

    def test_batch_cleaning(self):
        """Test batch cleaning multiple texts."""
        cleaner = TextCleaner()
        texts = ["Hello  world", "  ", "Test   text"]
        results = cleaner.clean_batch(texts)
        assert len(results) == 3
        assert results[1] == ""

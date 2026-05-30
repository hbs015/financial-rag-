"""
Tests for the document parser module.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.ingestion.parser import DocumentParser, ParsedDocument


# ── Fixtures ──────────────────────────────────────────────────


@pytest.fixture
def parser():
    """Create a DocumentParser with no LlamaParse key."""
    with patch.dict(os.environ, {"LLAMA_CLOUD_API_KEY": ""}, clear=False):
        from backend.config import Settings, get_settings
        get_settings.cache_clear()
        p = DocumentParser()
        yield p
        get_settings.cache_clear()


@pytest.fixture
def sample_pdf_bytes():
    """Create a minimal valid PDF in memory."""
    # Minimal valid PDF structure
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        b"4 0 obj\n<< /Length 44 >>\nstream\n"
        b"BT /F1 12 Tf 100 700 Td (Test financial data) Tj ET\n"
        b"endstream\nendobj\n"
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000266 00000 n \n"
        b"0000000360 00000 n \n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n441\n%%EOF"
    )
    return pdf_content


# ── Tests ─────────────────────────────────────────────────────


class TestDocumentParser:
    """Tests for DocumentParser class."""

    def test_parser_initialization(self, parser):
        """Test parser initializes without LlamaParse when key is missing."""
        assert parser is not None
        assert parser._llama_parser is None

    def test_generate_document_id(self, parser):
        """Test document ID generation is deterministic."""
        content = b"test content"
        id1 = parser._generate_document_id("test.pdf", content)
        id2 = parser._generate_document_id("test.pdf", content)
        assert id1 == id2

    def test_generate_document_id_different_content(self, parser):
        """Test different content produces different IDs."""
        id1 = parser._generate_document_id("test.pdf", b"content1")
        id2 = parser._generate_document_id("test.pdf", b"content2")
        assert id1 != id2

    def test_generate_document_id_format(self, parser):
        """Test document ID format includes filename stem."""
        doc_id = parser._generate_document_id("Annual_Report.pdf", b"data")
        assert doc_id.startswith("Annual_Report_")

    def test_parse_sync_with_fallback(self, parser, sample_pdf_bytes):
        """Test synchronous parsing with fallback parser."""
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(sample_pdf_bytes)
            f.flush()
            tmp_path = f.name

        try:
            # This may or may not extract text depending on PDF library availability
            results = parser.parse_sync(
                file_path=tmp_path,
                original_filename="test_doc.pdf",
                file_bytes=sample_pdf_bytes,
            )
            assert isinstance(results, list)
            assert len(results) >= 1

            # Check metadata structure
            for doc in results:
                assert isinstance(doc, ParsedDocument)
                assert "source_file" in doc.metadata
                assert "page" in doc.metadata
                assert "document_id" in doc.metadata
                assert doc.metadata["source_file"] == "test_doc.pdf"
        finally:
            os.unlink(tmp_path)

    def test_parsed_document_repr(self):
        """Test ParsedDocument string representation."""
        doc = ParsedDocument(
            text="Sample text",
            metadata={"source_file": "report.pdf", "page": 1},
        )
        repr_str = repr(doc)
        assert "report.pdf" in repr_str
        assert "1" in repr_str

    def test_parsed_document_page_content(self):
        """Test ParsedDocument has page_content for LangChain compatibility."""
        doc = ParsedDocument(
            text="Financial data",
            metadata={"source_file": "test.pdf", "page": 1},
        )
        assert doc.page_content == "Financial data"
        assert doc.text == doc.page_content

    def test_metadata_preserved(self, parser, sample_pdf_bytes):
        """Test that metadata is preserved through parsing."""
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(sample_pdf_bytes)
            tmp_path = f.name

        try:
            results = parser.parse_sync(
                file_path=tmp_path,
                original_filename="financial_report_2024.pdf",
                file_bytes=sample_pdf_bytes,
            )

            for doc in results:
                assert doc.metadata["source_file"] == "financial_report_2024.pdf"
                assert isinstance(doc.metadata["page"], int)
                assert doc.metadata["page"] >= 1
                assert "document_id" in doc.metadata
                assert "parser" in doc.metadata
        finally:
            os.unlink(tmp_path)


class TestParserEdgeCases:
    """Test edge cases for the parser."""

    def test_empty_filename(self, parser):
        """Test document ID generation with empty filename."""
        doc_id = parser._generate_document_id("", b"content")
        assert isinstance(doc_id, str)
        assert len(doc_id) > 0

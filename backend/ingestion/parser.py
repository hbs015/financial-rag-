"""
Financial RAG Platform — Document Parser

Parses PDF documents using LlamaParse with fallback to basic extraction.
Preserves page numbers, tables, and metadata.
"""

from __future__ import annotations

import hashlib
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from backend.config import get_settings
from backend.logging_config import get_logger

logger = get_logger(__name__)

# Placeholder values from .env.example — treated as "not configured"
_PLACEHOLDER_KEY_MARKERS = (
    "your_key_here",
    "your_token_here",
    "changeme",
    "xxx",
)


def _is_real_api_key(key: Optional[str]) -> bool:
    """Return True if the key looks like a real credential, not a template."""
    if not key or not key.strip():
        return False
    lowered = key.strip().lower()
    return not any(marker in lowered for marker in _PLACEHOLDER_KEY_MARKERS)


class ParsedDocument:
    """Represents a parsed document page with text and metadata."""

    def __init__(
        self,
        text: str,
        metadata: dict,
    ) -> None:
        self.text = text
        self.metadata = metadata
        self.page_content = text  # LangChain compatibility

    def __repr__(self) -> str:
        return (
            f"ParsedDocument(source={self.metadata.get('source_file', '?')}, "
            f"page={self.metadata.get('page', '?')}, "
            f"len={len(self.text)})"
        )


class DocumentParser:
    """
    Parses PDF documents using LlamaParse.

    Falls back to basic page-by-page text extraction if LlamaParse
    API key is not configured.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._llama_parser = None
        self._init_parser()

    def _init_parser(self) -> None:
        """Initialize LlamaParse if API key is available."""
        api_key = self.settings.llama_cloud_api_key
        if not _is_real_api_key(api_key):
            if api_key:
                logger.warning(
                    "LLAMA_CLOUD_API_KEY looks like a placeholder. "
                    "Replace it with a real key from https://cloud.llamaindex.ai/ "
                    "Using fallback PDF parser."
                )
            else:
                logger.info(
                    "LLAMA_CLOUD_API_KEY not set. Using fallback PDF parser. "
                    "Set the key in .env for better parsing quality."
                )
            return

        try:
            from llama_parse import LlamaParse

            base_url = self.settings.llama_cloud_base_url
            llama_kwargs = {"base_url": base_url} if base_url else {}

            self._llama_parser = LlamaParse(
                api_key=api_key,
                result_type="markdown",
                verbose=False,
                language="en",
                **llama_kwargs,
                system_prompt=(
                    "Extract all text from this document accurately. "
                    "Preserve tables as markdown with headers and rows. "
                    "Keep numbers, dates, labels, and layout faithful to the source. "
                    "Do not summarize or omit rows from tables."
                ),
            )
            logger.info(
                "LlamaParse initialized successfully"
                + (f" (base_url={base_url})" if base_url else "")
            )
        except Exception as e:
            logger.warning(f"Failed to initialize LlamaParse: {e}. Using fallback parser.")
            self._llama_parser = None

    def _generate_document_id(self, filename: str, content_bytes: bytes) -> str:
        """Generate a deterministic document ID from filename and content hash."""
        content_hash = hashlib.md5(content_bytes).hexdigest()[:8]
        return f"{Path(filename).stem}_{content_hash}"

    async def parse(
        self,
        file_path: str | Path,
        original_filename: str,
        file_bytes: Optional[bytes] = None,
    ) -> list[ParsedDocument]:
        """
        Parse a PDF document and return a list of ParsedDocument objects.

        Args:
            file_path: Path to the PDF file on disk.
            original_filename: Original filename of the uploaded document.
            file_bytes: Raw bytes of the file (for ID generation).

        Returns:
            List of ParsedDocument objects, one per page/section.
        """
        file_path = Path(file_path)
        logger.info(
            f"Parsing document: {original_filename}",
            extra={"file_path": str(file_path)},
        )

        if file_bytes is None:
            file_bytes = file_path.read_bytes()

        document_id = self._generate_document_id(original_filename, file_bytes)

        if self._llama_parser is not None:
            return await self._parse_with_llama(
                file_path, original_filename, document_id
            )
        else:
            return self._parse_fallback(file_path, original_filename, document_id)

    async def _parse_with_llama(
        self,
        file_path: Path,
        original_filename: str,
        document_id: str,
    ) -> list[ParsedDocument]:
        """Parse using LlamaParse API."""
        try:
            from llama_parse import LlamaParse

            # LlamaParse returns a list of Document objects
            llama_documents = await self._llama_parser.aload_data(str(file_path))

            # LlamaParse returns an empty list on network/API failure without raising an exception
            if not llama_documents:
                logger.warning(
                    f"LlamaParse returned 0 pages for {original_filename} (likely a network or API error). Falling back."
                )
                return self._parse_fallback(file_path, original_filename, document_id)

            parsed_docs: list[ParsedDocument] = []
            for idx, doc in enumerate(llama_documents):
                text = doc.text if hasattr(doc, "text") else str(doc)
                page_num = idx + 1

                metadata = {
                    "source_file": original_filename,
                    "page": page_num,
                    "document_id": document_id,
                    "parser": "llama_parse",
                    "total_pages": len(llama_documents),
                }

                parsed_docs.append(ParsedDocument(text=text, metadata=metadata))

            logger.info(
                f"LlamaParse: Parsed {len(parsed_docs)} pages from {original_filename}",
                extra={"document_id": document_id, "num_pages": len(parsed_docs)},
            )
            return parsed_docs

        except Exception as e:
            logger.error(
                f"LlamaParse failed for {original_filename}: {e}. Falling back.",
                exc_info=True,
            )
            return self._parse_fallback(file_path, original_filename, document_id)

    def _parse_fallback(
        self,
        file_path: Path,
        original_filename: str,
        document_id: str,
    ) -> list[ParsedDocument]:
        """
        Fallback parser: pdfplumber (tables as markdown) when available,
        otherwise PyPDF2 plain text extraction.
        """
        try:
            parser_name = ""
            pdf = None
            pages = None

            # Prefer pdfplumber for generic table → markdown extraction
            try:
                import pdfplumber

                pdf = pdfplumber.open(str(file_path))
                pages = pdf.pages
                parser_name = "pdfplumber"
            except ImportError:
                try:
                    from PyPDF2 import PdfReader

                    reader = PdfReader(str(file_path))
                    pages = reader.pages
                    parser_name = "pypdf2"
                except ImportError:
                    # Absolute minimal fallback - read raw text
                    logger.warning(
                        "No PDF library available. Install PyPDF2 or pdfplumber."
                    )
                    text = file_path.read_text(errors="ignore")
                    return [
                        ParsedDocument(
                            text=text,
                            metadata={
                                "source_file": original_filename,
                                "page": 1,
                                "document_id": document_id,
                                "parser": "raw",
                                "total_pages": 1,
                            },
                        )
                    ]

            from backend.ingestion.table_text import extract_pdfplumber_page_text

            parsed_docs: list[ParsedDocument] = []
            total_pages = len(pages)

            if parser_name == "pdfplumber":
                for idx, page in enumerate(pages):
                    text = extract_pdfplumber_page_text(page)
                    if text.strip():
                        parsed_docs.append(
                            ParsedDocument(
                                text=text,
                                metadata={
                                    "source_file": original_filename,
                                    "page": idx + 1,
                                    "document_id": document_id,
                                    "parser": parser_name,
                                    "total_pages": total_pages,
                                },
                            )
                        )
                pdf.close()
            elif parser_name == "pypdf2":
                for idx, page in enumerate(pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        parsed_docs.append(
                            ParsedDocument(
                                text=text,
                                metadata={
                                    "source_file": original_filename,
                                    "page": idx + 1,
                                    "document_id": document_id,
                                    "parser": parser_name,
                                    "total_pages": total_pages,
                                },
                            )
                        )

            # If no text was extracted, create a single empty document
            if not parsed_docs:
                parsed_docs.append(
                    ParsedDocument(
                        text="[No extractable text found in PDF]",
                        metadata={
                            "source_file": original_filename,
                            "page": 1,
                            "document_id": document_id,
                            "parser": parser_name,
                            "total_pages": 0,
                        },
                    )
                )

            logger.info(
                f"Fallback parser: Parsed {len(parsed_docs)} pages from {original_filename}",
                extra={
                    "document_id": document_id,
                    "num_pages": len(parsed_docs),
                    "parser": parser_name,
                },
            )
            return parsed_docs

        except Exception as e:
            logger.error(
                f"Fallback parser failed for {original_filename}: {e}",
                exc_info=True,
            )
            raise ValueError(f"Failed to parse PDF '{original_filename}': {e}") from e

    def parse_sync(
        self,
        file_path: str | Path,
        original_filename: str,
        file_bytes: Optional[bytes] = None,
    ) -> list[ParsedDocument]:
        """
        Synchronous wrapper for parse().

        Used in contexts where async is not available (e.g., tests).
        """
        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # If already in async context, use fallback directly
            file_path = Path(file_path)
            if file_bytes is None:
                file_bytes = file_path.read_bytes()
            document_id = self._generate_document_id(original_filename, file_bytes)
            return self._parse_fallback(file_path, original_filename, document_id)
        else:
            return asyncio.run(self.parse(file_path, original_filename, file_bytes))

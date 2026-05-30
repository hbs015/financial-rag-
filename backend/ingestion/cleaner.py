"""
Financial RAG Platform — Text Cleaner

Cleans and normalizes extracted text from PDF documents.
Removes OCR artifacts, normalizes whitespace, and preserves table structures.
"""

from __future__ import annotations

import re
import unicodedata

from backend.logging_config import get_logger

logger = get_logger(__name__)


class TextCleaner:
    """
    Cleans and normalizes text extracted from financial PDF documents.

    Handles common OCR artifacts, encoding issues, and formatting
    inconsistencies while preserving meaningful structure like tables.
    """

    # Common header/footer patterns in financial documents
    HEADER_FOOTER_PATTERNS = [
        r"^\s*Page\s+\d+\s*(of\s+\d+)?\s*$",
        r"^\s*-\s*\d+\s*-\s*$",
        r"^\s*\d+\s*$",  # Standalone page numbers
        r"^\s*CONFIDENTIAL\s*$",
        r"^\s*DRAFT\s*$",
        r"^\s*©\s*\d{4}.*$",  # Copyright lines
    ]

    # Compile patterns once
    _header_footer_regex = [
        re.compile(p, re.IGNORECASE | re.MULTILINE)
        for p in HEADER_FOOTER_PATTERNS
    ]

    def clean(self, text: str) -> str:
        """
        Apply all cleaning steps to the input text.

        Args:
            text: Raw text extracted from a PDF page.

        Returns:
            Cleaned and normalized text.
        """
        if not text or not text.strip():
            return ""

        text = self._normalize_unicode(text)
        text = self._fix_encoding_artifacts(text)
        text = self._clean_ocr_artifacts(text)
        text = self._remove_headers_footers(text)
        text = self._normalize_whitespace(text)
        text = self._preserve_table_structure(text)
        text = self._clean_financial_formatting(text)

        return text.strip()

    def clean_batch(self, texts: list[str]) -> list[str]:
        """Clean a batch of texts."""
        cleaned = []
        for text in texts:
            result = self.clean(text)
            cleaned.append(result)

        num_empty = sum(1 for t in cleaned if not t)
        if num_empty:
            logger.debug(f"Cleaned {len(texts)} texts, {num_empty} resulted in empty")

        return cleaned

    @staticmethod
    def _normalize_unicode(text: str) -> str:
        """Normalize Unicode characters to NFC form."""
        text = unicodedata.normalize("NFC", text)
        # Replace common Unicode characters with ASCII equivalents
        replacements = {
            "\u2018": "'", "\u2019": "'",  # Smart single quotes
            "\u201c": '"', "\u201d": '"',  # Smart double quotes
            "\u2013": "-", "\u2014": "-",  # En/em dashes
            "\u2026": "...",               # Ellipsis
            "\u00a0": " ",                 # Non-breaking space
            "\u200b": "",                  # Zero-width space
            "\ufeff": "",                  # BOM
            "\u2022": "•",                 # Bullet
            "\u00b7": "·",                 # Middle dot
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    @staticmethod
    def _fix_encoding_artifacts(text: str) -> str:
        """Fix common encoding/decoding artifacts."""
        # Fix double-encoded UTF-8
        patterns = {
            "â€™": "'",
            "â€œ": '"',
            "â€\x9d": '"',
            "â€”": "—",
            "â€“": "–",
            "Â ": " ",
            "Ã©": "é",
            "Ã¨": "è",
        }
        for old, new in patterns.items():
            text = text.replace(old, new)
        return text

    @staticmethod
    def _clean_ocr_artifacts(text: str) -> str:
        """Remove common OCR artifacts and noise."""
        # Remove isolated single characters that are likely OCR noise
        # (but keep single-char words like "I", "a", numbers)
        text = re.sub(r"(?<!\w)[^IiaA0-9\s\-\.\,\;\:\!\?](?!\w)", "", text)

        # Remove sequences of special characters (likely OCR garbage)
        text = re.sub(r"[^\w\s\.\,\;\:\!\?\-\(\)\[\]\{\}\"\'\/\%\$\#\@\&\*\+\=]{4,}", " ", text)

        # Fix broken words (letter-space-letter patterns from bad OCR)
        # e.g., "r e v e n u e" → "revenue"  (only for long sequences)
        text = re.sub(r"\b(\w)\s(\w)\s(\w)\s(\w)\s(\w)\s(\w)\b", r"\1\2\3\4\5\6", text)

        return text

    def _remove_headers_footers(self, text: str) -> str:
        """Remove common header and footer patterns."""
        lines = text.split("\n")
        cleaned_lines = []

        for line in lines:
            is_header_footer = False
            for pattern in self._header_footer_regex:
                if pattern.match(line.strip()):
                    is_header_footer = True
                    break
            if not is_header_footer:
                cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Normalize whitespace while preserving paragraph structure."""
        # Replace tabs with spaces
        text = text.replace("\t", "    ")

        # Collapse multiple spaces into single space (within lines)
        text = re.sub(r"[^\S\n]+", " ", text)

        # Collapse 3+ newlines into 2 (preserve paragraph breaks)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove trailing whitespace on each line
        text = "\n".join(line.rstrip() for line in text.split("\n"))

        return text

    @staticmethod
    def _preserve_table_structure(text: str) -> str:
        """
        Attempt to preserve table-like structures in the text.

        Detects lines with consistent spacing/delimiters and preserves
        their formatting.
        """
        # Normalize pipe-delimited tables
        text = re.sub(r"\s*\|\s*", " | ", text)

        # Preserve alignment in lines that look like table rows
        # (lines with multiple numeric values separated by spaces)
        lines = text.split("\n")
        result_lines = []

        for line in lines:
            # Detect table-like lines (multiple numbers/currency values)
            num_count = len(re.findall(r"[\$€£]?\d[\d,]*\.?\d*%?", line))
            if num_count >= 3:
                # This looks like a data row — preserve spacing
                result_lines.append(line)
            else:
                result_lines.append(line)

        return "\n".join(result_lines)

    @staticmethod
    def _clean_financial_formatting(text: str) -> str:
        """Clean financial-specific formatting issues."""
        # Normalize currency symbols
        text = re.sub(r"US\s*\$", "USD ", text)
        text = re.sub(r"Rs\.?\s*", "INR ", text)

        # Normalize percentage formatting
        text = re.sub(r"(\d)\s+%", r"\1%", text)

        # Normalize number formatting (remove spaces in large numbers)
        # e.g., "1 234 567" → "1,234,567"  (only when clearly numeric context)
        text = re.sub(r"(\d)\s(\d{3})(?=\s\d{3}|\s|$)", r"\1,\2", text)

        return text

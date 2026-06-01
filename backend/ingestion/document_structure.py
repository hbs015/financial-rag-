"""
Generic document structure detection for chunking.

Splits text into logical blocks (tables, headers, paragraphs) so chunking
never tears tables apart — works for any PDF content, not only financial reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class BlockType(str, Enum):
    TABLE = "table"
    HEADER = "header"
    PARAGRAPH = "paragraph"
    LIST = "list"


@dataclass(frozen=True)
class TextBlock:
    block_type: BlockType
    text: str

    @property
    def length(self) -> int:
        return len(self.text)


_MARKDOWN_HEADER = re.compile(r"^#{1,6}\s+\S")
_MARKDOWN_TABLE_SEP = re.compile(r"^\s*\|?[\s\-\|:]+\|?\s*$")
_BULLET_LINE = re.compile(r"^\s*([•\-\*]|\d+\.)\s+\S")


def _is_table_line(line: str) -> bool:
    """True if the line looks like part of a table (markdown or plain)."""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.count("|") >= 2:
        return True
    if _MARKDOWN_TABLE_SEP.match(stripped) and "-" in stripped:
        return True
    # Row with multiple numeric / currency cells (generic data tables)
    cells = re.findall(r"[\$€£]?\d[\d,]*\.?\d*%?", stripped)
    if len(cells) >= 2:
        return True
    # Tab-separated or multi-space aligned columns
    if "\t" in stripped:
        parts = [p for p in stripped.split("\t") if p.strip()]
        if len(parts) >= 2:
            return True
    return False


def _is_header_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _MARKDOWN_HEADER.match(stripped):
        return True
    if len(stripped) < 120 and stripped.isupper() and any(c.isalpha() for c in stripped):
        return True
    return False


def segment_text(text: str) -> list[TextBlock]:
    """
    Split document text into logical blocks without domain-specific rules.
    """
    if not text or not text.strip():
        return []

    lines = text.split("\n")
    blocks: list[TextBlock] = []
    paragraph_buf: list[str] = []
    list_buf: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_buf
        if paragraph_buf:
            joined = "\n".join(paragraph_buf).strip()
            if joined:
                blocks.append(TextBlock(BlockType.PARAGRAPH, joined))
            paragraph_buf = []

    def flush_list() -> None:
        nonlocal list_buf
        if list_buf:
            blocks.append(TextBlock(BlockType.LIST, "\n".join(list_buf)))
            list_buf = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            flush_list()
            i += 1
            continue

        # Table: consecutive table-like lines
        if _is_table_line(line):
            flush_paragraph()
            flush_list()
            table_lines: list[str] = []
            while i < len(lines):
                current = lines[i]
                if not current.strip():
                    if table_lines:
                        break
                    i += 1
                    continue
                if _is_table_line(current) or _MARKDOWN_TABLE_SEP.match(current.strip()):
                    table_lines.append(current.rstrip())
                    i += 1
                else:
                    break
            if table_lines:
                blocks.append(TextBlock(BlockType.TABLE, "\n".join(table_lines)))
            continue

        if _is_header_line(line):
            flush_paragraph()
            flush_list()
            blocks.append(TextBlock(BlockType.HEADER, stripped))
            i += 1
            continue

        if _BULLET_LINE.match(line):
            flush_paragraph()
            list_buf.append(line.rstrip())
            i += 1
            continue

        flush_list()
        paragraph_buf.append(line.rstrip())
        i += 1

    flush_paragraph()
    flush_list()
    return blocks


def merge_blocks_into_chunks(
    blocks: list[TextBlock],
    max_chunk_size: int,
    overlap: int,
) -> list[str]:
    """
    Pack blocks into chunks up to max_chunk_size.

    Tables are kept intact even if slightly larger than max_chunk_size.
    """
    if not blocks:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    def emit_chunk() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            chunks.append("\n\n".join(current_parts))
            current_parts = []
            current_len = 0

    def overlap_tail(parts: list[str]) -> list[str]:
        if not parts or overlap <= 0:
            return []
        tail: list[str] = []
        tail_len = 0
        for part in reversed(parts):
            if tail_len + len(part) > overlap:
                break
            tail.insert(0, part)
            tail_len += len(part) + 2
        return tail

    for block in blocks:
        block_text = block.text.strip()
        if not block_text:
            continue

        separator = 2 if current_parts else 0
        added_len = len(block_text) + separator

        # Never split a table block — one table = one atomic unit
        if block.block_type == BlockType.TABLE:
            if current_parts and current_len + added_len > max_chunk_size:
                emit_chunk()
                current_parts = overlap_tail(current_parts)
                current_len = sum(len(p) for p in current_parts) + max(0, 2 * (len(current_parts) - 1))
            current_parts.append(block_text)
            current_len += added_len
            continue

        if current_parts and current_len + added_len > max_chunk_size:
            emit_chunk()
            current_parts = overlap_tail(current_parts)
            current_len = sum(len(p) for p in current_parts) + max(0, 2 * (len(current_parts) - 1))

        current_parts.append(block_text)
        current_len += added_len

    emit_chunk()
    return chunks

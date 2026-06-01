"""Tests for generic document structure and semantic chunking."""

from __future__ import annotations

from backend.ingestion.document_structure import (
    BlockType,
    merge_blocks_into_chunks,
    segment_text,
)
from backend.ingestion.table_text import table_rows_to_markdown


SAMPLE_TABLE_PAGE = """
Sample Financial Report

| Quarter | Revenue ($) | Expenses ($) | Profit ($) |
| --- | --- | --- | --- |
| Q1 | 120,000 | 80,000 | 40,000 |
| Q2 | 135,000 | 85,000 | 50,000 |
| Q3 | 150,000 | 92,000 | 58,000 |
| Q4 | 165,000 | 100,000 | 65,000 |

Key insights listed below.
"""


class TestTableMarkdown:
    def test_table_rows_to_markdown(self):
        md = table_rows_to_markdown(
            [["Quarter", "Revenue"], ["Q1", "120,000"]]
        )
        assert "| Quarter | Revenue |" in md
        assert "| Q1 | 120,000 |" in md


class TestDocumentStructure:
    def test_detects_markdown_table_block(self):
        blocks = segment_text(SAMPLE_TABLE_PAGE)
        table_blocks = [b for b in blocks if b.block_type == BlockType.TABLE]
        assert len(table_blocks) >= 1
        assert "120,000" in table_blocks[0].text
        assert "Q4" in table_blocks[0].text

    def test_table_stays_in_one_chunk(self):
        blocks = segment_text(SAMPLE_TABLE_PAGE)
        chunks = merge_blocks_into_chunks(blocks, max_chunk_size=80, overlap=0)
        table_chunk = next(c for c in chunks if "120,000" in c and "165,000" in c)
        assert "Q1" in table_chunk
        assert "Q4" in table_chunk

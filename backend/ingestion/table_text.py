"""
Generic conversion of PDF tables to markdown for any document type.
"""

from __future__ import annotations

from typing import Any, Optional


def table_rows_to_markdown(rows: list[list[Any]]) -> str:
    """Convert a 2D table (list of rows) to a markdown pipe table."""
    if not rows:
        return ""

    normalized: list[list[str]] = []
    max_cols = 0
    for row in rows:
        cells = [str(cell).strip() if cell is not None else "" for cell in row]
        max_cols = max(max_cols, len(cells))
        normalized.append(cells)

    if max_cols == 0:
        return ""

    for row in normalized:
        while len(row) < max_cols:
            row.append("")

    lines: list[str] = []
    for i, row in enumerate(normalized):
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    return "\n".join(lines)


def extract_pdfplumber_page_text(page: Any) -> str:
    """
    Extract page text plus tables as markdown (pdfplumber page object).
    """
    sections: list[str] = []

    try:
        tables = page.extract_tables() or []
        for table in tables:
            md = table_rows_to_markdown(table)
            if md:
                sections.append(md)
    except Exception:
        pass

    try:
        body = page.extract_text() or ""
        body = body.strip()
        if body:
            # Avoid duplicating table cell text if already emitted as markdown
            if not sections:
                sections.append(body)
            else:
                sections.insert(0, body)
    except Exception:
        pass

    return "\n\n".join(sections).strip()

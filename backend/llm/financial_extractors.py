"""
Structured extractors for common financial table questions.

Used before the LLM so quarter/revenue/profit answers come from parsed
table data instead of confused column or quarter labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from backend.retrieval.vector_search import SearchResult

# Match comma-formatted or any digits (avoids treating "Q2" / "4" as dollars when attached to letters)
_MONEY_PATTERN = re.compile(
    r"(?<![a-zA-Z])-?\$?\d{1,3}(?:,\d{3})+(?:\.\d{2})?|(?<![a-zA-Z])-?\$?\d+(?:\.\d{2})?"
)
_QUARTER_LINE = re.compile(r"^[*_]*\s*Q([1-4])\s*[*_]*$", re.IGNORECASE)
_QUARTER_PREFIX = re.compile(r"^[*_]*\s*Q([1-4])\b", re.IGNORECASE)


@dataclass(frozen=True)
class QuarterRow:
    revenue: int
    expenses: int
    profit: int


def _combined_context(chunks: list[SearchResult]) -> str:
    return "\n".join(chunk.text for chunk in chunks)


def _is_quarter_label(line: str) -> bool:
    return bool(_QUARTER_LINE.match(line.strip()))


def _parse_money_tokens(text: str) -> list[int]:
    """Extract plausible dollar amounts; ignore minor single-digit noise or obvious years."""
    values: list[int] = []
    for match in _MONEY_PATTERN.finditer(text):
        raw = match.group(0).replace("$", "").replace(",", "")
        
        is_negative = raw.startswith("-")
        if is_negative:
            raw = raw[1:]
            
        if "." in raw:
            raw = raw.split(".")[0]
            
        if not raw.isdigit():
            continue
            
        amount = int(raw)
        if is_negative:
            amount = -amount
            
        # Ignore single-digit noise (e.g., footnotes) unless it has a dollar sign
        if not is_negative and amount < 10 and "$" not in match.group(0):
            continue
            
        # Ignore obvious years unless they have a dollar sign
        if 1980 <= amount <= 2050 and not is_negative and "$" not in match.group(0):
            continue
            
        values.append(amount)
    return values


def _collect_amounts_following(lines: list[str], start_index: int) -> list[int]:
    """Collect up to 3 monetary values after a quarter label; skip other Q labels."""
    amounts: list[int] = []
    for candidate in lines[start_index:]:
        if _is_quarter_label(candidate):
            break
        for amount in _parse_money_tokens(candidate):
            amounts.append(amount)
            if len(amounts) >= 3:
                return amounts
    return amounts


def _find_stacked_quarter_block(lines: list[str]) -> Optional[tuple[list[str], int]]:
    """
    Detect PDF layout where quarter labels are listed, then all numeric columns:

        Q1 / Q2 / Q3 / Q4
        120,000 / 135,000 / ...
        80,000 / ...
        40,000 / ...
    """
    for start in range(len(lines)):
        quarters: list[str] = []
        idx = start
        while idx < len(lines) and _is_quarter_label(lines[idx]):
            quarters.append(lines[idx].upper())
            idx += 1
        if len(quarters) < 2:
            continue

        amounts: list[int] = []
        while idx < len(lines) and len(amounts) < len(quarters) * 3:
            if _is_quarter_label(lines[idx]):
                break
            amounts.extend(_parse_money_tokens(lines[idx]))
            idx += 1

        needed = len(quarters) * 3
        if len(amounts) >= needed:
            return quarters, start
    return None


def _table_from_stacked_layout(lines: list[str]) -> dict[str, QuarterRow]:
    block = _find_stacked_quarter_block(lines)
    if not block:
        return {}

    quarters, start = block
    idx = start + len(quarters)
    amounts: list[int] = []
    while idx < len(lines) and len(amounts) < len(quarters) * 3:
        if _is_quarter_label(lines[idx]):
            break
        amounts.extend(_parse_money_tokens(lines[idx]))
        idx += 1

    table: dict[str, QuarterRow] = {}
    for qi, quarter in enumerate(quarters):
        base = qi * 3
        if base + 2 < len(amounts):
            table[quarter] = QuarterRow(
                revenue=amounts[base],
                expenses=amounts[base + 1],
                profit=amounts[base + 2],
            )
    return table


def _quarters_in_question(question: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for match in re.finditer(r"\bQ([1-4])\b", question, re.IGNORECASE):
        label = f"Q{match.group(1)}"
        if label not in seen:
            seen.add(label)
            ordered.append(label)
    return ordered


def _is_plausible_table(table: dict[str, QuarterRow]) -> bool:
    if len(table) < 2:
        return False
    return True


def extract_quarter_table(context: str) -> dict[str, QuarterRow]:
    """Parse quarter rows (revenue, expenses, profit) from financial table text."""
    lines = [line.strip() for line in context.splitlines() if line.strip()]
    table: dict[str, QuarterRow] = {}

    # Layout A: quarters listed vertically, then numeric columns
    stacked = _table_from_stacked_layout(lines)
    if _is_plausible_table(stacked):
        return stacked

    # Layout B: Q1 on its own line, then three dollar amounts (row-wise)
    for index, line in enumerate(lines):
        match = _QUARTER_LINE.match(line)
        if not match:
            continue
        quarter = f"Q{match.group(1)}"
        amounts = _collect_amounts_following(lines, index + 1)
        if len(amounts) >= 3:
            table[quarter] = QuarterRow(
                revenue=amounts[0],
                expenses=amounts[1],
                profit=amounts[2],
            )

    if _is_plausible_table(table):
        return table

    # Layout C: Q1 120,000 80,000 40,000 on one line
    table = {}
    for line in lines:
        match = _QUARTER_PREFIX.match(line)
        if not match:
            continue
        quarter = f"Q{match.group(1)}"
        amounts = _parse_money_tokens(line)
        if len(amounts) >= 3:
            table[quarter] = QuarterRow(
                revenue=amounts[0],
                expenses=amounts[1],
                profit=amounts[2],
            )

    if _is_plausible_table(table):
        return table

    # Layout D: markdown | Q1 | 120,000 | 80,000 | 40,000 |
    table = {}
    for line in lines:
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|") if c.strip()]
        if not cells:
            continue
        q_match = _QUARTER_LINE.match(cells[0])
        if not q_match:
            continue
        amounts: list[int] = []
        for cell in cells[1:]:
            amounts.extend(_parse_money_tokens(cell))
        if len(amounts) >= 3:
            quarter = f"Q{q_match.group(1)}"
            table[quarter] = QuarterRow(
                revenue=amounts[0],
                expenses=amounts[1],
                profit=amounts[2],
            )

    if _is_plausible_table(table):
        return table

    return {}


def extract_quarter_revenue(context: str) -> dict[str, int]:
    table = extract_quarter_table(context)
    if table:
        return {q: row.revenue for q, row in table.items()}
    return {}


def try_quarter_profit_answer(
    question: str,
    context_chunks: list[SearchResult],
) -> Optional[str]:
    if "profit" not in question.lower():
        return None

    table = extract_quarter_table(_combined_context(context_chunks))
    if not table:
        return None

    quarters = _quarters_in_question(question)
    source_file = context_chunks[0].metadata.get("source_file", "document")
    page = context_chunks[0].metadata.get("page", "?")
    cite = f"(Source: {source_file}, Page {page})"

    if len(quarters) >= 2:
        q_from, q_to = quarters[0], quarters[1]
        if q_from not in table or q_to not in table:
            return None
        profit_from = table[q_from].profit
        profit_to = table[q_to].profit
        change = profit_to - profit_from
        direction = "increase" if change >= 0 else "decrease"
        
        # Calculate total if we can infer intermediate quarters
        q_from_num = int(q_from[1])
        q_to_num = int(q_to[1])
        start_q, end_q = min(q_from_num, q_to_num), max(q_from_num, q_to_num)
        
        total_profit = 0
        all_present = True
        for q_num in range(start_q, end_q + 1):
            q_name = f"Q{q_num}"
            if q_name in table:
                total_profit += table[q_name].profit
            else:
                all_present = False
                
        total_str = f"- **Total Profit (Q{start_q} to Q{end_q}):** ${total_profit:,}\n" if all_present else ""

        return (
            f"Based on the **Profit** column in the uploaded document:\n\n"
            f"- **{q_from} profit:** ${profit_from:,}\n"
            f"- **{q_to} profit:** ${profit_to:,}\n"
            f"- **Change from {q_from} to {q_to}:** "
            f"{'+' if change >= 0 else ''}${change:,} ({direction})\n"
            f"{total_str}\n"
            f"{cite}"
        )

    if len(quarters) == 1 and quarters[0] in table:
        q = quarters[0]
        row = table[q]
        return (
            f"**{q} profit:** ${row.profit:,} "
            f"(revenue ${row.revenue:,}, expenses ${row.expenses:,}).\n\n"
            f"{cite}"
        )

    return None


def try_quarter_revenue_comparison(
    question: str,
    context_chunks: list[SearchResult],
) -> Optional[str]:
    question_lower = question.lower()
    if "revenue" not in question_lower:
        return None
    if not any(
        word in question_lower
        for word in ("highest", "lowest", "maximum", "minimum", "most", "least")
    ):
        return None

    quarters = extract_quarter_revenue(_combined_context(context_chunks))
    if len(quarters) < 2:
        return None

    highest = max(quarters, key=quarters.get)
    lowest = min(quarters, key=quarters.get)
    source_file = context_chunks[0].metadata.get("source_file", "document")
    page = context_chunks[0].metadata.get("page", "?")

    return (
        f"Based on the financial data in the uploaded document:\n\n"
        f"- **Highest revenue:** {highest} with ${quarters[highest]:,}\n"
        f"- **Lowest revenue:** {lowest} with ${quarters[lowest]:,}\n\n"
        f"(Source: {source_file}, Page {page})"
    )


def try_structured_financial_answer(
    question: str,
    context_chunks: list[SearchResult],
) -> Optional[str]:
    return try_quarter_profit_answer(
        question, context_chunks
    ) or try_quarter_revenue_comparison(question, context_chunks)

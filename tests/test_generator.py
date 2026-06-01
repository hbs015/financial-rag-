"""Tests for LLM generator confidence and financial extractors."""

from __future__ import annotations

from backend.llm.financial_extractors import (
    extract_quarter_revenue,
    extract_quarter_table,
    try_quarter_profit_answer,
    try_quarter_revenue_comparison,
)
from backend.llm.generator import LLMGenerator
from backend.retrieval.vector_search import SearchResult

SAMPLE_REPORT = """
Sample Financial Report
Quarter
Revenue
Expenses
Profit
Q1
120,000
80,000
40,000
Q2
135,000
85,000
50,000
Q3
150,000
92,000
58,000
Q4
165,000
100,000
65,000
"""


def _chunk(text: str = SAMPLE_REPORT) -> SearchResult:
    return SearchResult(
        chunk_id="test_chunk",
        text=text,
        metadata={"source_file": "sample_financial_report.pdf", "page": 1},
        score=0.04,
    )


class TestFinancialExtractors:
    def test_extract_quarter_revenue(self):
        quarters = extract_quarter_revenue(SAMPLE_REPORT)
        assert quarters == {
            "Q1": 120000,
            "Q2": 135000,
            "Q3": 150000,
            "Q4": 165000,
        }

    def test_extract_inline_row_format(self):
        text = "Q1 120,000 80,000 40,000\nQ2 135,000 85,000 50,000"
        quarters = extract_quarter_revenue(text)
        assert quarters["Q1"] == 120000
        assert quarters["Q2"] == 135000

    def test_extract_stacked_quarter_layout(self):
        """PDFs often list Q1–Q4 first, then numeric columns."""
        text = """
        Q1
        Q2
        Q3
        Q4
        120,000
        135,000
        150,000
        165,000
        80,000
        85,000
        92,000
        100,000
        40,000
        50,000
        58,000
        65,000
        """
        table = extract_quarter_table(text)
        assert table["Q1"].revenue == 120000
        assert table["Q1"].profit == 40000
        assert table["Q3"].profit == 58000
        assert table["Q4"].revenue == 165000

    def test_extract_quarter_table_profit_column(self):
        table = extract_quarter_table(SAMPLE_REPORT)
        assert table["Q2"].profit == 50000
        assert table["Q3"].profit == 58000
        assert table["Q2"].revenue == 135000
        assert table["Q3"].revenue == 150000

    def test_quarter_profit_q2_to_q3(self):
        answer = try_quarter_profit_answer(
            "how much profit we have from q2 to q3",
            [_chunk()],
        )
        assert answer is not None
        assert "50,000" in answer
        assert "58,000" in answer
        assert "8,000" in answer
        assert "135,000" not in answer.split("Note:")[0]  # revenue not in main answer

    def test_quarter_revenue_comparison_answer(self):
        answer = try_quarter_revenue_comparison(
            "in which quarter the revenue was highest and the lowest",
            [_chunk()],
        )
        assert answer is not None
        assert "Q4" in answer
        assert "Q1" in answer
        assert "165,000" in answer
        assert "120,000" in answer


class TestConfidenceScoring:
    def test_refusal_gets_low_confidence(self):
        generator = LLMGenerator.__new__(LLMGenerator)
        confidence = generator._calculate_confidence(
            [_chunk()],
            "I'm sorry, but as an AI model I don't have access to external databases.",
            "in which quarter the revenue was highest and the lowest",
        )
        assert confidence <= 0.1

    def test_good_answer_gets_high_confidence(self):
        generator = LLMGenerator.__new__(LLMGenerator)
        answer = (
            "Highest revenue was in Q4 at $165,000. "
            "Lowest revenue was in Q1 at $120,000."
        )
        confidence = generator._calculate_confidence(
            [_chunk()],
            answer,
            "in which quarter the revenue was highest and the lowest",
        )
        assert confidence >= 0.7

    def test_refusal_detection(self):
        generator = LLMGenerator.__new__(LLMGenerator)
        assert generator._is_refusal(
            "I'm sorry, but as an AI model developed by Qwen I don't have access."
        )
        assert not generator._is_refusal("Q4 had the highest revenue at $165,000.")

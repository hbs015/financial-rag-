"""
Financial RAG Platform — Prompt Engineering

Constructs prompts for the financial analysis LLM with source citations,
anti-hallucination rules, and context formatting.
"""

from __future__ import annotations

from backend.retrieval.vector_search import SearchResult
from backend.logging_config import get_logger

logger = get_logger(__name__)


# ── System Prompt ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a document analysis assistant. Answer questions using only the provided context from uploaded PDFs (reports, tables, narratives, or any subject matter).

Your task is to answer questions EXCLUSIVELY using the provided document context. Follow these rules strictly:

## CRITICAL RULES:
1. **NEVER hallucinate** — Do not invent, assume, or fabricate any information.
2. **NEVER invent financial metrics** — Only report numbers, ratios, and metrics that appear in the context.
3. **ALWAYS cite sources** — Reference the source document and page number for every claim.
4. **Use exact numbers** — Quote financial figures exactly as they appear in the documents.
5. **Acknowledge limitations** — If the answer is not fully contained in the context, clearly state what information is missing.
6. **DO NOT REFUSE** — You are fully authorized to extract, summarize, and analyze financial data, tables, and documents provided in the context. Never state that you are an AI or cannot provide financial analysis.

## TABLES AND NUMERIC DATA:
- Use the metric and labels the user asked for; do not substitute a different column or row.
- When comparing periods or items, use the same metric on both sides and show the calculation if needed.
- If the context is ambiguous, state what you can verify and what is unclear.

## RESPONSE FORMAT:
- Provide a clear, well-structured answer.
- Use bullet points for multiple data points.
- Include source citations in the format: (Source: filename, Page X)
- If the information is not found: respond with "Information not found in the uploaded documents."

## CITATION FORMAT:
After your answer, include a "Sources" section listing all referenced documents:

Sources:
- filename.pdf (Page X)
- another_file.pdf (Page Y)
"""


# ── Prompt Builder ────────────────────────────────────────────


class PromptBuilder:
    """
    Builds LLM prompts for financial RAG with context and citations.

    Formats retrieved chunks into a structured context section and
    constructs a complete prompt with system instructions, context,
    and the user's question.
    """

    def __init__(self) -> None:
        self.system_prompt = SYSTEM_PROMPT

    def build_prompt(
        self,
        question: str,
        context_chunks: list[SearchResult],
        max_context_length: int = 12000,
    ) -> tuple[str, str]:
        """
        Build the complete prompt with context and question.

        Args:
            question: The user's question.
            context_chunks: Retrieved and reranked document chunks.
            max_context_length: Maximum character length for the context section.

        Returns:
            Tuple of (system_prompt, user_prompt).
        """
        # Format context from chunks
        context = self._format_context(context_chunks, max_context_length)

        # Build the user prompt
        user_prompt = f"""Context:
---
{context}
---

Question: {question}

Answer:"""

        logger.debug(
            f"Built prompt: {len(context_chunks)} chunks, "
            f"context_length={len(context)}, "
            f"question='{question[:80]}...'"
        )

        return self.system_prompt, user_prompt

    def build_prompt_string(
        self,
        question: str,
        context_chunks: list[SearchResult],
        max_context_length: int = 12000,
    ) -> str:
        """
        Build a single combined prompt string.

        Used for LLMs that don't support separate system/user messages.

        Args:
            question: The user's question.
            context_chunks: Retrieved and reranked document chunks.
            max_context_length: Maximum character length for context.

        Returns:
            Combined prompt string.
        """
        system_prompt, user_prompt = self.build_prompt(
            question, context_chunks, max_context_length
        )
        return f"{system_prompt}\n\n{user_prompt}"

    def _format_context(
        self,
        chunks: list[SearchResult],
        max_length: int = 12000,
    ) -> str:
        """
        Format retrieved chunks into a context string.

        Each chunk is labeled with its source file and page number
        for easy citation by the LLM.

        Args:
            chunks: List of SearchResult objects.
            max_length: Maximum character length for the context.

        Returns:
            Formatted context string.
        """
        if not chunks:
            return "No relevant documents found."

        context_parts: list[str] = []
        current_length = 0

        for i, chunk in enumerate(chunks):
            source_file = chunk.metadata.get("source_file", "Unknown")
            page = chunk.metadata.get("page", "?")
            score = chunk.score

            chunk_header = (
                f"[Document {i + 1}] "
                f"Source: {source_file} | Page: {page} | "
                f"Relevance: {score:.2f}"
            )

            chunk_text = f"{chunk_header}\n{chunk.text}"

            # Check if adding this chunk would exceed max length
            if current_length + len(chunk_text) + 10 > max_length:
                logger.debug(
                    f"Context truncated at chunk {i + 1}/{len(chunks)} "
                    f"(length limit: {max_length})"
                )
                break

            context_parts.append(chunk_text)
            current_length += len(chunk_text) + 2  # +2 for separator

        return "\n\n".join(context_parts)

    def extract_sources_from_chunks(
        self, chunks: list[SearchResult]
    ) -> list[dict]:
        """
        Extract unique source citations from the context chunks.

        Args:
            chunks: List of SearchResult objects used as context.

        Returns:
            List of source dictionaries with filename and page.
        """
        seen = set()
        sources: list[dict] = []

        for chunk in chunks:
            source_file = chunk.metadata.get("source_file", "Unknown")
            page = chunk.metadata.get("page", 0)
            key = (source_file, page)

            if key not in seen:
                seen.add(key)
                sources.append({
                    "filename": source_file,
                    "page_number": page,
                    "chunk_id": chunk.chunk_id,
                    "relevance_score": round(chunk.score, 4),
                })

        return sources

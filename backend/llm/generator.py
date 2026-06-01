"""
Financial RAG Platform — LLM Generator

Generates answers using configurable LLM providers (Ollama or HuggingFace).
Includes confidence scoring and source extraction.
"""

from __future__ import annotations

import os
import re
from typing import Any, Optional

from backend.config import get_settings
from backend.llm.financial_extractors import try_structured_financial_answer
from backend.llm.prompt import PromptBuilder
from backend.retrieval.vector_search import SearchResult
from backend.logging_config import get_logger

logger = get_logger(__name__)


class LLMGenerator:
    """
    Generates answers using LLM providers.

    Supports:
        - Ollama (local): qwen2.5:3b, llama3:8b, qwen2.5:7b, etc.
        - HuggingFace Inference API: remote hosted models
        - Gemini (Google AI Studio API): gemini-1.5-flash-latest

    Provider is configurable via settings (LLM_PROVIDER env var).
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.prompt_builder = PromptBuilder()
        self._llm = None
        self._init_llm()

    def _init_llm(self) -> None:
        """Initialize the LLM based on configured provider."""
        provider = self.settings.llm_provider.lower()

        if provider == "ollama":
            self._init_ollama()
        elif provider == "huggingface":
            self._init_huggingface()
        elif provider == "gemini":
            self._init_gemini()
        else:
            raise ValueError(
                f"Unsupported LLM provider: {provider}. "
                f"Use 'ollama', 'huggingface', or 'gemini'."
            )

    def _init_gemini(self) -> None:
        """Initialize Google Gemini LLM."""
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            api_key = self.settings.gemini_api_key or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY is required for Gemini provider. "
                    "Set it in your .env file or environment variables."
                )

            model = self.settings.gemini_model
            self._llm = ChatGoogleGenerativeAI(
                model=model,
                temperature=0.1,
                google_api_key=api_key,
            )
            logger.info(f"Gemini LLM initialized: model={model}")
        except ImportError:
            raise ImportError(
                "langchain-google-genai is required for Gemini provider. "
                "Install it: pip install langchain-google-genai"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Gemini LLM: {e}")
            raise

    def _init_ollama(self) -> None:
        """Initialize Ollama LLM."""
        try:
            from langchain_ollama import OllamaLLM

            self._llm = OllamaLLM(
                model=self.settings.ollama_model,
                base_url=self.settings.ollama_base_url,
                temperature=0.1,  # Low temperature for factual answers
                top_p=0.9,
                num_predict=2048,
            )

            logger.info(
                f"Ollama LLM initialized: model={self.settings.ollama_model}, "
                f"base_url={self.settings.ollama_base_url}"
            )
        except ImportError:
            raise ImportError(
                "langchain-ollama is required for Ollama provider. "
                "Install it: pip install langchain-ollama"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Ollama LLM: {e}")
            raise

    def _init_huggingface(self) -> None:
        """Initialize HuggingFace Inference API LLM."""
        try:
            from langchain_community.llms import HuggingFaceHub

            if not self.settings.hf_api_token:
                raise ValueError(
                    "HF_API_TOKEN is required for HuggingFace provider. "
                    "Set it in your .env file."
                )

            self._llm = HuggingFaceHub(
                repo_id=self.settings.hf_model,
                huggingfacehub_api_token=self.settings.hf_api_token,
                model_kwargs={
                    "temperature": 0.1,
                    "max_new_tokens": 2048,
                    "top_p": 0.9,
                    "repetition_penalty": 1.1,
                },
            )

            logger.info(
                f"HuggingFace LLM initialized: model={self.settings.hf_model}"
            )
        except ImportError:
            raise ImportError(
                "langchain-community is required for HuggingFace provider. "
                "Install it: pip install langchain-community"
            )
        except Exception as e:
            logger.error(f"Failed to initialize HuggingFace LLM: {e}")
            raise

    def generate(
        self,
        question: str,
        context_chunks: list[SearchResult],
    ) -> dict[str, Any]:
        """
        Generate an answer using the LLM with retrieved context.

        Args:
            question: The user's question.
            context_chunks: Retrieved and reranked document chunks.

        Returns:
            Dictionary with answer, sources, and confidence.
        """
        logger.info(
            f"Generating answer: question='{question[:80]}...', "
            f"num_chunks={len(context_chunks)}"
        )

        # Optional regex shortcuts for quarterly tables (disabled by default)
        structured_answer = None
        if self.settings.use_structured_financial_extractors:
            structured_answer = try_structured_financial_answer(
                question, context_chunks
            )
        if structured_answer:
            sources = self.prompt_builder.extract_sources_from_chunks(context_chunks)
            confidence = self._calculate_confidence(
                context_chunks, structured_answer, question
            )
            logger.info("Answer from financial extractor (structured table)")
            return {
                "answer": structured_answer,
                "sources": sources,
                "confidence": min(1.0, max(confidence, 0.85)),
            }

        # Build prompt
        system_prompt, user_prompt = self.prompt_builder.build_prompt(
            question, context_chunks
        )

        # Generate answer
        try:
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            answer = self._llm.invoke(full_prompt)

            # Handle LangChain ChatModel AIMessage objects (used by Gemini)
            if hasattr(answer, "content"):
                answer = answer.content

            # Clean up the answer
            answer = self._clean_answer(answer)

        except Exception as e:
            logger.error(f"LLM generation failed: {e}", exc_info=True)
            answer = (
                "I apologize, but I was unable to generate an answer at this time. "
                "Please ensure the LLM service is running and try again."
            )

        # Extract sources from context chunks
        sources = self.prompt_builder.extract_sources_from_chunks(context_chunks)

        # Calculate confidence score
        confidence = self._calculate_confidence(context_chunks, answer, question)

        logger.info(
            f"Answer generated: length={len(answer)}, "
            f"sources={len(sources)}, confidence={confidence:.2f}"
        )

        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
        }

    def _clean_answer(self, answer: str) -> str:
        """Clean and format the LLM's raw answer."""
        if not answer:
            return "No answer generated."

        # Remove common LLM artifacts
        answer = answer.strip()

        # Remove any "Answer:" prefix if the model echoed it
        if answer.lower().startswith("answer:"):
            answer = answer[7:].strip()

        return answer

    def _is_refusal(self, answer: str) -> bool:
        """Detect answers that ignore context or claim no access to documents."""
        answer_lower = answer.lower()
        refusal_phrases = [
            "as an ai",
            "i don't have access",
            "i do not have access",
            "i cannot access",
            "external databases",
            "my training data",
            "i'm sorry, but",
            "information not found",
            "not found in the uploaded",
            "unable to find",
            "no relevant information",
            "cannot determine",
            "not available in",
            "not mentioned in",
        ]
        return any(phrase in answer_lower for phrase in refusal_phrases)

    def _calculate_confidence(
        self,
        context_chunks: list[SearchResult],
        answer: str,
        question: str = "",
    ) -> float:
        """
        Calculate a confidence score for the generated answer.

        Based on:
        - Average relevance of top context chunks
        - Whether the answer indicates information was not found or is a refusal
        - Whether the answer contains figures/terms from the question domain
        - Number of sources cited
        """
        if not context_chunks:
            return 0.0

        top_chunks = context_chunks[:5]
        avg_relevance = sum(c.score for c in top_chunks) / len(top_chunks)

        if self._is_refusal(answer):
            return round(min(0.1, avg_relevance * 0.2), 4)

        # Boost when answer cites concrete financial figures from context
        has_numbers = bool(re.search(r"\$?\d{1,3}(?:,\d{3})+", answer))
        cites_quarters = bool(re.search(r"\bQ[1-4]\b", answer, re.IGNORECASE))
        if has_numbers and "revenue" in question.lower():
            avg_relevance = min(1.0, avg_relevance + 0.35)
        if has_numbers and cites_quarters:
            avg_relevance = max(avg_relevance, 0.72)

        unique_sources = len(
            set(c.metadata.get("source_file", "") for c in context_chunks[:10])
        )
        source_boost = min(0.1, unique_sources * 0.02)

        confidence = min(1.0, max(0.0, avg_relevance + source_boost))
        return round(confidence, 4)

    def health_check(self) -> bool:
        """Check if the LLM is accessible and responding."""
        try:
            response = self._llm.invoke("Say 'ok'.")
            if hasattr(response, "content"):
                response = response.content
            return bool(response and len(response.strip()) > 0)
        except Exception as e:
            logger.error(f"LLM health check failed: {e}")
            return False

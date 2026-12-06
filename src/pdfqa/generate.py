"""Prompt building and the single Gemini wrapper (retry + exponential backoff).

All Gemini calls in the project go through `GeminiLLM.complete`, including the
eval judge, so rate-limit handling lives in exactly one place.
"""

import os
import time
from collections.abc import Callable
from typing import Any, Protocol

from google import genai
from google.genai import errors

from pdfqa.store import RetrievedChunk

ABSTAIN_PHRASE = "I don't know"
RETRYABLE_CODES = {429, 503}


class QuotaExceededError(Exception):
    """Gemini kept returning 429/503 after all retries (rate or daily quota)."""


class GenerationError(Exception):
    """Gemini returned no usable text (e.g. blocked response)."""


class LLM(Protocol):
    def complete(self, prompt: str) -> str: ...


# ---------- pure helpers (no network) ----------


def build_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Build the grounded-answer prompt from retrieved chunks."""
    context = "\n\n".join(
        f"[{r.chunk.source_file}, p. {r.chunk.page}]\n{r.chunk.text}" for r in retrieved
    )
    return (
        "You answer questions about a PDF using ONLY the context below.\n"
        "Rules:\n"
        "- Use only information in the context. Do not use outside knowledge.\n"
        "- Cite the page for every claim as (p. N), using the page numbers shown in the context.\n"
        f'- If the context does not contain the answer, reply exactly "{ABSTAIN_PHRASE}" '
        "and nothing else.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def is_abstention(answer: str) -> bool:
    """True if the model declined to answer (said it doesn't know)."""
    normalized = answer.lower().replace("’", "'")
    return "i don't know" in normalized


# ---------- Gemini wrapper ----------


class GeminiLLM:
    """Gemini client with retry + exponential backoff on 429/503."""

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        max_retries: int = 5,
        base_delay: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model or os.environ.get("GEMINI_MODEL", "")
        if not self.model:
            raise ValueError("GEMINI_MODEL is not set")
        self.client = client or genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._sleep = sleep

    def complete(self, prompt: str) -> str:
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(model=self.model, contents=prompt)
            except errors.APIError as e:
                if e.code not in RETRYABLE_CODES:
                    raise
                if attempt == self.max_retries:
                    raise QuotaExceededError(
                        "Gemini quota or rate limit reached. Try demo mode or come back later."
                    ) from e
                self._sleep(self.base_delay * 2**attempt)
                continue
            text = response.text
            if not text:
                raise GenerationError("Gemini returned an empty response.")
            return text.strip()
        raise AssertionError("unreachable")  # loop always returns or raises


def generate_answer(question: str, retrieved: list[RetrievedChunk], llm: LLM) -> str:
    """Answer from retrieved chunks. With no context, abstain without an API call."""
    if not retrieved:
        return ABSTAIN_PHRASE
    return llm.complete(build_prompt(question, retrieved))

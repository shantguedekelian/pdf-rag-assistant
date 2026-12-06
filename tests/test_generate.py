from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from pdfqa.generate import (
    ABSTAIN_PHRASE,
    GeminiLLM,
    GenerationError,
    QuotaExceededError,
    build_prompt,
    generate_answer,
    is_abstention,
)
from pdfqa.ingest import Chunk
from pdfqa.store import RetrievedChunk


def _hit(text: str, page: int) -> RetrievedChunk:
    return RetrievedChunk(Chunk(text, "doc.pdf", page, f"doc.pdf-p{page}-c0"), 0.9)


class FakeClient:
    """Mimics client.models.generate_content; plays back scripted outcomes."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0
        self.models = self

    def generate_content(self, model: str, contents: str) -> Any:
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


def _llm(outcomes: list[Any], sleeps: list[float] | None = None) -> tuple[GeminiLLM, FakeClient]:
    client = FakeClient(outcomes)
    llm = GeminiLLM(
        client=client,
        model="test-model",
        max_retries=3,
        base_delay=1.0,
        sleep=(sleeps.append if sleeps is not None else lambda s: None),
    )
    return llm, client


def _api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"message": "x"}})


# ----- prompt -----


def test_prompt_contains_rules_context_and_question() -> None:
    prompt = build_prompt("What is X?", [_hit("X is apples.", 4), _hit("Y is pears.", 9)])
    assert "ONLY the context" in prompt
    assert "(p. N)" in prompt
    assert f'"{ABSTAIN_PHRASE}"' in prompt
    assert "[doc.pdf, p. 4]\nX is apples." in prompt
    assert "[doc.pdf, p. 9]\nY is pears." in prompt
    assert prompt.index("p. 4]") < prompt.index("p. 9]")  # retrieval order kept
    assert "Question: What is X?" in prompt


# ----- abstain handling -----


@pytest.mark.parametrize(
    "text", ["I don't know", "I don’t know.", "i DON'T KNOW", "Sorry, I don't know."]
)
def test_is_abstention_true(text: str) -> None:
    assert is_abstention(text)


def test_is_abstention_false() -> None:
    assert not is_abstention("Revenue was $5M (p. 3).")


def test_no_context_abstains_without_calling_llm() -> None:
    llm, client = _llm([])
    assert generate_answer("anything?", [], llm) == ABSTAIN_PHRASE
    assert client.calls == 0


def test_generate_answer_returns_model_text() -> None:
    llm, _ = _llm(["Apples (p. 4)."])
    assert generate_answer("What?", [_hit("apples", 4)], llm) == "Apples (p. 4)."


# ----- retry / backoff -----


def test_retries_then_succeeds_with_exponential_backoff() -> None:
    sleeps: list[float] = []
    llm, client = _llm([_api_error(429), _api_error(503), "ok"], sleeps)
    assert llm.complete("p") == "ok"
    assert client.calls == 3
    assert sleeps == [1.0, 2.0]


def test_quota_exceeded_after_max_retries() -> None:
    llm, client = _llm([_api_error(429)] * 4)
    with pytest.raises(QuotaExceededError):
        llm.complete("p")
    assert client.calls == 4  # first try + 3 retries


def test_non_retryable_error_propagates_immediately() -> None:
    llm, client = _llm([_api_error(400)])
    with pytest.raises(errors.APIError):
        llm.complete("p")
    assert client.calls == 1


def test_empty_response_raises() -> None:
    llm, _ = _llm([""])
    with pytest.raises(GenerationError):
        llm.complete("p")


def test_missing_model_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    with pytest.raises(ValueError):
        GeminiLLM(client=FakeClient([]))

from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.models.Collection import Collection

from pdfqa import store
from pdfqa.ingest import NoExtractableTextError
from pdfqa.pipeline import ask, extract_cited_pages, index_pdf
from tests.test_retrieve import FakeEmbedder


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def collection(fixture_pdf: Path) -> Iterator[Collection]:
    c = index_pdf(fixture_pdf, FakeEmbedder(), chunk_size=200, overlap=20, name="pipeline-test")
    yield c
    store.delete_collection("pipeline-test")


def test_extract_cited_pages() -> None:
    assert extract_cited_pages("A (p. 3) and B (p.12), again (p. 3).") == [3, 12]
    assert extract_cited_pages("no citations") == []


def test_ask_returns_cited_answer_with_sources(collection: Collection) -> None:
    llm = FakeLLM("Cherries are discussed (p. 3).")
    answer = ask("cherries?", collection, FakeEmbedder(), llm, top_k=2)
    assert answer.text == "Cherries are discussed (p. 3)."
    assert not answer.abstained
    assert answer.cited_pages == [3]
    assert len(answer.sources) == 2
    assert answer.sources[0].chunk.page == 3
    assert "cherries" in llm.prompts[0]  # retrieved context reached the prompt


def test_ask_handles_abstention(collection: Collection) -> None:
    answer = ask("capital of France?", collection, FakeEmbedder(), FakeLLM("I don't know"))
    assert answer.abstained
    assert answer.cited_pages == []


def test_ask_on_empty_collection_abstains_without_llm_call() -> None:
    empty = store.create_collection("pipeline-empty")
    llm = FakeLLM("should not be used")
    answer = ask("anything?", empty, FakeEmbedder(), llm)
    store.delete_collection("pipeline-empty")
    assert answer.abstained and llm.prompts == []


def test_index_pdf_rejects_scanned_pdf(blank_pdf: Path) -> None:
    with pytest.raises(NoExtractableTextError):
        index_pdf(blank_pdf, FakeEmbedder())

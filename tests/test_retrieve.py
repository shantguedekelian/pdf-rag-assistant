import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.models.Collection import Collection

from pdfqa import store
from pdfqa.ingest import Chunk, ingest_pdf
from pdfqa.retrieve import retrieve

VOCAB = ["apples", "bananas", "cherries", "fruit", "page"]


class FakeEmbedder:
    """Bag-of-words over a tiny vocabulary: deterministic, no model download."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(t.lower().count(w)) for w in VOCAB] + [0.01] for t in texts]


@pytest.fixture
def collection() -> Iterator[Collection]:
    name = f"test-{uuid.uuid4().hex}"
    yield store.create_collection(name)
    store.delete_collection(name)


def _chunk(text: str, page: int) -> Chunk:
    return Chunk(text=text, source_file="f.pdf", page=page, chunk_id=f"f.pdf-p{page}-c0")


def test_results_ordered_by_similarity(collection: Collection) -> None:
    chunks = [_chunk("bananas bananas", 2), _chunk("apples apples", 1), _chunk("cherries", 3)]
    store.add_chunks(collection, chunks, FakeEmbedder().embed([c.text for c in chunks]))
    results = retrieve("apples", collection, FakeEmbedder(), top_k=3)
    assert [r.chunk.page for r in results][0] == 1
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_top_k_limits_results_and_caps_at_collection_size(collection: Collection) -> None:
    chunks = [_chunk("apples", 1), _chunk("bananas", 2)]
    store.add_chunks(collection, chunks, FakeEmbedder().embed([c.text for c in chunks]))
    assert len(retrieve("fruit", collection, FakeEmbedder(), top_k=1)) == 1
    assert len(retrieve("fruit", collection, FakeEmbedder(), top_k=10)) == 2


def test_metadata_round_trips(collection: Collection) -> None:
    chunk = _chunk("apples", 7)
    store.add_chunks(collection, [chunk], FakeEmbedder().embed([chunk.text]))
    [hit] = retrieve("apples", collection, FakeEmbedder(), top_k=1)
    assert hit.chunk == chunk


def test_empty_collection_returns_nothing(collection: Collection) -> None:
    assert retrieve("apples", collection, FakeEmbedder()) == []


def test_invalid_top_k(collection: Collection) -> None:
    with pytest.raises(ValueError):
        retrieve("apples", collection, FakeEmbedder(), top_k=0)


def test_mismatched_lengths_rejected(collection: Collection) -> None:
    with pytest.raises(ValueError):
        store.add_chunks(collection, [_chunk("a", 1)], [])


def test_collections_are_isolated() -> None:
    a, b = f"test-{uuid.uuid4().hex}", f"test-{uuid.uuid4().hex}"
    ca, cb = store.create_collection(a), store.create_collection(b)
    chunk = _chunk("apples", 1)
    store.add_chunks(ca, [chunk], FakeEmbedder().embed([chunk.text]))
    assert retrieve("apples", cb, FakeEmbedder()) == []
    store.delete_collection(a)
    store.delete_collection(b)


def test_pdf_to_retrieval_finds_correct_page(fixture_pdf: Path, collection: Collection) -> None:
    chunks = ingest_pdf(fixture_pdf, chunk_size=200, overlap=20)
    store.add_chunks(collection, chunks, FakeEmbedder().embed([c.text for c in chunks]))
    [top] = retrieve("cherries", collection, FakeEmbedder(), top_k=1)
    assert top.chunk.page == 3

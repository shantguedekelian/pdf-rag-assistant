"""Ties the steps together: index a PDF, then ask(question, collection) -> Answer."""

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from chromadb.api.models.Collection import Collection

from pdfqa import store
from pdfqa.embed import Embedder
from pdfqa.generate import LLM, generate_answer, is_abstention
from pdfqa.ingest import Chunk, ingest_pdf
from pdfqa.retrieve import retrieve
from pdfqa.store import RetrievedChunk

_CITATION = re.compile(r"\(p\.\s*(\d+)\)")


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    abstained: bool
    cited_pages: list[int]  # pages the model cited, in order, no duplicates
    sources: list[RetrievedChunk]  # what retrieval returned, best first


def extract_cited_pages(text: str) -> list[int]:
    """Pull page numbers out of `(p. N)` citations, keeping first-seen order."""
    return list(dict.fromkeys(int(m) for m in _CITATION.findall(text)))


def index_chunks(chunks: list[Chunk], embedder: Embedder, name: str | None = None) -> Collection:
    """Embed chunks into a fresh collection (unique name per session by default)."""
    collection = store.create_collection(name or f"session-{uuid.uuid4().hex}")
    store.add_chunks(collection, chunks, embedder.embed([c.text for c in chunks]))
    return collection


def index_pdf(
    pdf: Path | bytes,
    embedder: Embedder,
    source_file: str | None = None,
    chunk_size: int = 500,
    overlap: int = 50,
    name: str | None = None,
) -> Collection:
    """Ingest a PDF and index it. Raises NoExtractableTextError for scanned PDFs."""
    chunks = ingest_pdf(pdf, source_file, chunk_size, overlap)
    return index_chunks(chunks, embedder, name)


def ask(
    question: str,
    collection: Collection,
    embedder: Embedder,
    llm: LLM,
    top_k: int = 5,
) -> Answer:
    """Retrieve context for the question and generate a cited answer."""
    sources = retrieve(question, collection, embedder, top_k)
    text = generate_answer(question, sources, llm)
    abstained = is_abstention(text)
    return Answer(
        question=question,
        text=text,
        abstained=abstained,
        cited_pages=[] if abstained else extract_cited_pages(text),
        sources=sources,
    )

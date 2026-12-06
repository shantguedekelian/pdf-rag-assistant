"""Chroma wrapper: one in-memory collection per upload/session.

Embeddings are always passed in explicitly, so Chroma never downloads or runs
its own default embedding model.
"""

from dataclasses import dataclass

import chromadb
from chromadb.api.models.Collection import Collection

from pdfqa.ingest import Chunk

_client = chromadb.EphemeralClient()


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity; higher is more relevant


def create_collection(name: str) -> Collection:
    """Create (or reset) a cosine-distance collection with the given name."""
    delete_collection(name)
    return _client.create_collection(name=name, metadata={"hnsw:space": "cosine"})


def delete_collection(name: str) -> None:
    """Delete a collection; silently does nothing if it does not exist."""
    try:
        _client.delete_collection(name)
    except Exception:  # chroma raises different errors by version when missing
        pass


def add_chunks(collection: Collection, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length")
    if not chunks:
        return
    collection.add(
        ids=[f"{i}:{c.chunk_id}" for i, c in enumerate(chunks)],
        embeddings=embeddings,  # pyright: ignore[reportArgumentType]
        documents=[c.text for c in chunks],
        metadatas=[
            {"source_file": c.source_file, "page": c.page, "chunk_id": c.chunk_id} for c in chunks
        ],
    )


def query(collection: Collection, embedding: list[float], k: int) -> list[RetrievedChunk]:
    """Return up to k nearest chunks, most similar first."""
    n = collection.count()
    if n == 0:
        return []
    res = collection.query(query_embeddings=[embedding], n_results=min(k, n))  # pyright: ignore[reportArgumentType]
    docs = (res["documents"] or [[]])[0]
    metas = (res["metadatas"] or [[]])[0]
    dists = (res["distances"] or [[]])[0]
    return [
        RetrievedChunk(
            chunk=Chunk(
                text=doc,
                source_file=str(meta["source_file"]),
                page=int(meta["page"]),  # pyright: ignore[reportArgumentType]
                chunk_id=str(meta["chunk_id"]),
            ),
            score=1.0 - dist,
        )
        for doc, meta, dist in zip(docs, metas, dists)
    ]

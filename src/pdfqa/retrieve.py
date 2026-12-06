"""Top-k retrieval: embed the question, query the collection."""

from chromadb.api.models.Collection import Collection

from pdfqa import store
from pdfqa.embed import Embedder
from pdfqa.store import RetrievedChunk


def retrieve(
    question: str, collection: Collection, embedder: Embedder, top_k: int = 5
) -> list[RetrievedChunk]:
    """Return the top_k chunks most similar to the question, best first."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    [vector] = embedder.embed([question])
    return store.query(collection, vector, top_k)

"""Step 1 of the pipeline: PDF -> page-tagged text -> chunks.

Everything except `extract_pages` is a pure function, so chunking can be
unit-tested without touching a PDF or the network.
"""

from dataclasses import dataclass
from pathlib import Path

import pymupdf

# A PDF whose pages hold fewer than this many characters in total is treated
# as scanned (image-only): there is nothing for us to embed.
MIN_TEXT_CHARS = 20


class NoExtractableTextError(Exception):
    """Raised when a PDF has no text layer (e.g. a scan)."""


@dataclass(frozen=True)
class Page:
    source_file: str
    page: int  # 1-indexed
    text: str


@dataclass(frozen=True)
class Chunk:
    text: str
    source_file: str
    page: int  # 1-indexed
    chunk_id: str  # unique within a document, e.g. "report.pdf-p3-c0"


def extract_pages(pdf: Path | bytes, source_file: str | None = None) -> list[Page]:
    """Extract text per page. Accepts a path or raw bytes (for in-memory uploads)."""
    if isinstance(pdf, bytes):
        name = source_file or "upload.pdf"
        doc = pymupdf.Document(stream=pdf, filetype="pdf")
    else:
        name = source_file or pdf.name
        doc = pymupdf.Document(pdf)
    with doc:
        return [
            Page(source_file=name, page=i + 1, text=str(doc[i].get_text()))  # pyright: ignore[reportUnknownMemberType]
            for i in range(doc.page_count)
        ]


def page_count(pdf: Path | bytes) -> int:
    """Number of pages, without extracting any text (cheap check for upload limits)."""
    doc = pymupdf.Document(stream=pdf, filetype="pdf") if isinstance(pdf, bytes) else pymupdf.Document(pdf)
    with doc:
        return doc.page_count


def has_extractable_text(pages: list[Page], min_chars: int = MIN_TEXT_CHARS) -> bool:
    """True if the pages contain at least `min_chars` non-whitespace characters."""
    return sum(len("".join(p.text.split())) for p in pages) >= min_chars


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into windows of up to `chunk_size` characters.

    Consecutive windows share `overlap` characters. Whitespace is normalised
    first so PDF line breaks do not waste chunk space.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    text = " ".join(text.split())
    if not text:
        return []
    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return chunks


def chunk_pages(pages: list[Page], chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Chunk each page separately so every chunk has exactly one page number."""
    chunks: list[Chunk] = []
    for page in pages:
        for i, text in enumerate(split_text(page.text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    text=text,
                    source_file=page.source_file,
                    page=page.page,
                    chunk_id=f"{page.source_file}-p{page.page}-c{i}",
                )
            )
    return chunks


def ingest_pdf(
    pdf: Path | bytes,
    source_file: str | None = None,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:
    """Extract and chunk a PDF. Raises NoExtractableTextError for scanned PDFs."""
    pages = extract_pages(pdf, source_file)
    if not has_extractable_text(pages):
        raise NoExtractableTextError(
            "This PDF has no extractable text (it may be a scan). "
            "Try a text-based PDF or use demo mode."
        )
    return chunk_pages(pages, chunk_size, overlap)

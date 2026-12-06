from pathlib import Path

import pytest

from pdfqa.ingest import (
    NoExtractableTextError,
    Page,
    chunk_pages,
    extract_pages,
    has_extractable_text,
    ingest_pdf,
    split_text,
)


def test_extract_pages_tags_one_indexed_pages(fixture_pdf: Path) -> None:
    pages = extract_pages(fixture_pdf)
    assert [p.page for p in pages] == [1, 2, 3]
    assert all(p.source_file == "fixture.pdf" for p in pages)
    assert "apples" in pages[0].text
    assert "cherries" in pages[2].text


def test_extract_pages_from_bytes(fixture_pdf: Path) -> None:
    pages = extract_pages(fixture_pdf.read_bytes(), source_file="up.pdf")
    assert len(pages) == 3
    assert pages[0].source_file == "up.pdf"


def test_blank_pdf_has_no_text(blank_pdf: Path) -> None:
    assert not has_extractable_text(extract_pages(blank_pdf))


def test_ingest_raises_on_scanned_pdf(blank_pdf: Path) -> None:
    with pytest.raises(NoExtractableTextError):
        ingest_pdf(blank_pdf)


def test_split_text_size_and_overlap() -> None:
    text = "abcdefghij" * 5  # 50 chars
    chunks = split_text(text, chunk_size=20, overlap=5)
    assert all(len(c) <= 20 for c in chunks)
    assert chunks[0] == text[:20]
    assert chunks[1] == text[15:35]  # step = 15
    assert chunks[-1].endswith(text[-1])
    for a, b in zip(chunks, chunks[1:]):
        assert a[-5:] == b[:5]


def test_split_text_short_text_is_one_chunk() -> None:
    assert split_text("hello   world\n", 100, 10) == ["hello world"]


def test_split_text_empty() -> None:
    assert split_text("   \n ", 100, 10) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_split_text_rejects_bad_params(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


def test_chunks_keep_page_metadata_and_unique_ids() -> None:
    pages = [Page("a.pdf", 1, "x" * 120), Page("a.pdf", 2, "y" * 120)]
    chunks = chunk_pages(pages, chunk_size=50, overlap=10)
    assert {c.page for c in chunks} == {1, 2}
    assert all(c.source_file == "a.pdf" for c in chunks)
    assert all(set(c.text) == ({"x"} if c.page == 1 else {"y"}) for c in chunks)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "a.pdf-p1-c0"


def test_ingest_pdf_end_to_end(fixture_pdf: Path) -> None:
    chunks = ingest_pdf(fixture_pdf, chunk_size=200, overlap=20)
    assert len(chunks) > 3
    assert {c.page for c in chunks} == {1, 2, 3}
    page2 = [c for c in chunks if c.page == 2]
    assert all("apples" not in c.text and "cherries" not in c.text for c in page2)
    assert all(len(c.text) <= 200 for c in chunks)

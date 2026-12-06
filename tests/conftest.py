from pathlib import Path

import pymupdf
import pytest


def _make_pdf(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def fixture_pdf(tmp_path: Path) -> Path:
    """Three-page text PDF with a distinctive sentence on each page."""
    texts = [
        "Page one talks about apples. " * 20,
        "Page two talks about bananas. " * 20,
        "Page three talks about cherries. " * 20,
    ]
    path = tmp_path / "fixture.pdf"
    path.write_bytes(_make_pdf(texts))
    return path


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    """Two pages with no text layer, standing in for a scanned PDF."""
    path = tmp_path / "scan.pdf"
    path.write_bytes(_make_pdf(["", ""]))
    return path

from pathlib import Path

import pytest

from pdfqa.config import Config, list_demo_pdfs, load_config
from pdfqa.ingest import page_count
from pdfqa.limits import RateLimiter, RateLimitError, UploadTooLargeError, check_upload


def test_defaults_and_byte_conversion() -> None:
    c = Config(max_upload_mb=1)
    assert c.max_upload_bytes == 1024 * 1024
    assert c.overlap < c.chunk_size


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pdfqa.config.load_dotenv", lambda: False)  # ignore the real .env
    monkeypatch.delenv("CHUNK_SIZE", raising=False)
    monkeypatch.setenv("MAX_PAGES", "7")
    monkeypatch.setenv("TOP_K", "3")
    c = load_config()
    assert c.max_pages == 7 and c.top_k == 3
    assert c.chunk_size == Config().chunk_size


def test_list_demo_pdfs(tmp_path: Path) -> None:
    (tmp_path / "b.pdf").write_bytes(b"")
    (tmp_path / "a.pdf").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in list_demo_pdfs(Config(demo_pdf_dir=tmp_path))] == ["a.pdf", "b.pdf"]


def test_repo_has_demo_pdfs() -> None:
    assert list_demo_pdfs(Config())  # benchmark PDFs are committed


def test_check_upload_limits() -> None:
    c = Config(max_upload_mb=1, max_pages=10)
    check_upload(1024, 10, c)  # at the limit is fine
    with pytest.raises(UploadTooLargeError, match="MB"):
        check_upload(2 * 1024 * 1024, 1, c)
    with pytest.raises(UploadTooLargeError, match="pages"):
        check_upload(1024, 11, c)


def test_page_count(fixture_pdf: Path) -> None:
    assert page_count(fixture_pdf) == 3
    assert page_count(fixture_pdf.read_bytes()) == 3


def test_rate_limiter_blocks_then_recovers() -> None:
    now = [0.0]
    rl = RateLimiter(max_calls=2, window_seconds=10, clock=lambda: now[0])
    rl.check()
    now[0] = 1
    rl.check()
    now[0] = 2
    with pytest.raises(RateLimitError):
        rl.check()
    now[0] = 10.5  # first call has left the window
    rl.check()

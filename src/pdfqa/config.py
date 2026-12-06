"""Central settings. Defaults live here; env vars override them.

Secrets (GEMINI_API_KEY) and the model name (GEMINI_MODEL) are read from the
environment where they are used, never stored here.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    max_upload_mb: float = 20.0
    max_pages: int = 200
    chunk_size: int = 500
    overlap: int = 50
    top_k: int = 5
    max_questions_per_session: int = 20  # protects the free-tier API budget
    rate_window_seconds: float = 3600.0
    demo_pdf_dir: Path = REPO_ROOT / "eval" / "benchmark_pdfs"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def load_config() -> Config:
    """Load .env (if present), then build a Config with any env overrides applied."""
    load_dotenv()
    d = Config()
    return Config(
        max_upload_mb=float(os.environ.get("MAX_UPLOAD_MB", d.max_upload_mb)),
        max_pages=int(os.environ.get("MAX_PAGES", d.max_pages)),
        chunk_size=int(os.environ.get("CHUNK_SIZE", d.chunk_size)),
        overlap=int(os.environ.get("CHUNK_OVERLAP", d.overlap)),
        top_k=int(os.environ.get("TOP_K", d.top_k)),
        max_questions_per_session=int(
            os.environ.get("MAX_QUESTIONS_PER_SESSION", d.max_questions_per_session)
        ),
        rate_window_seconds=float(os.environ.get("RATE_WINDOW_SECONDS", d.rate_window_seconds)),
        demo_pdf_dir=Path(os.environ.get("DEMO_PDF_DIR", d.demo_pdf_dir)),
    )


def list_demo_pdfs(config: Config) -> list[Path]:
    """Pre-loaded benchmark PDFs for demo mode, sorted by name."""
    return sorted(config.demo_pdf_dir.glob("*.pdf"))

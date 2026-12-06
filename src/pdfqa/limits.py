"""Upload limits and a per-session question rate limiter (pure, testable)."""

import time
from collections import deque
from collections.abc import Callable

from pdfqa.config import Config


class UploadTooLargeError(Exception):
    """File exceeds the configured size or page limit."""


class RateLimitError(Exception):
    """Session asked too many questions in the rate window."""


def check_upload(size_bytes: int, num_pages: int, config: Config) -> None:
    """Raise UploadTooLargeError with a user-facing message if over a limit."""
    if size_bytes > config.max_upload_bytes:
        raise UploadTooLargeError(
            f"File is too large ({size_bytes / 1024 / 1024:.1f} MB). "
            f"The limit is {config.max_upload_mb:g} MB."
        )
    if num_pages > config.max_pages:
        raise UploadTooLargeError(
            f"PDF has {num_pages} pages. The limit is {config.max_pages} pages."
        )


class RateLimiter:
    """Sliding window: at most `max_calls` per `window_seconds`. One per session."""

    def __init__(
        self,
        max_calls: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_calls = max_calls
        self.window = window_seconds
        self._clock = clock
        self._calls: deque[float] = deque()

    def check(self) -> None:
        """Record a call, or raise RateLimitError if the window is full."""
        now = self._clock()
        while self._calls and now - self._calls[0] >= self.window:
            self._calls.popleft()
        if len(self._calls) >= self.max_calls:
            wait = int(self.window - (now - self._calls[0])) + 1
            raise RateLimitError(
                f"Question limit reached ({self.max_calls} per session window). "
                f"Try again in about {wait} seconds, or use demo mode."
            )
        self._calls.append(now)

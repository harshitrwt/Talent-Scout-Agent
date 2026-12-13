import time
from typing import Callable, TypeVar

T = TypeVar("T")


def _is_retryable_status(exc: Exception) -> bool:
    """Check if an exception looks like a rate limit (429) or timeout/transient failure."""
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    return any(
        token in msg or token in name
        for token in ("429", "toomanyrequests", "resourceexhausted", "timeout", "timed out", "rate limit")
    )


def invoke_with_retry(
    fn: Callable[[], T | None],
    retries: int = 2,
    backoff: float = 1.0,
) -> tuple[T | None, Exception | None]:
    """Call fn() up to (retries + 1) times on 429/timeouts/None/errors with exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            result = fn()
            if result is not None:
                return result, None
            last_err = ValueError("LLM returned None")
        except Exception as exc:
            last_err = exc
            # Always retry up to `retries`; sleep longer on 429/timeout.
            if attempt < retries:
                delay = backoff * (2**attempt)
                if delay > 0 and (_is_retryable_status(exc) or backoff > 0):
                    time.sleep(delay)
                continue
        if attempt < retries and backoff > 0:
            time.sleep(backoff * (2**attempt))
    return None, last_err

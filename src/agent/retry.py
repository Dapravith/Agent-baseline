from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import threading
import time
from typing import Any, Callable

from unified_llm import ProviderError, ProviderRateLimitError


def run_bounded(
    fn: Callable[[], Any],
    *,
    timeout_seconds: float,
    cancel_event: threading.Event | None,
    clock: Callable[[], float],
) -> Any:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Run cancelled.")
    if timeout_seconds <= 0:
        raise TimeoutError("Deadline exceeded.")

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    end = clock() + timeout_seconds
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                future.cancel()
                raise InterruptedError("Run cancelled.")
            remaining = end - clock()
            if remaining <= 0:
                future.cancel()
                raise TimeoutError("Operation timed out.")
            try:
                return future.result(timeout=min(0.05, remaining))
            except FutureTimeoutError:
                continue
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def wait_backoff(
    delay: float,
    *,
    cancel_event: threading.Event | None,
    sleep_fn: Callable[[float], None],
) -> bool:
    if delay <= 0:
        return not (cancel_event is not None and cancel_event.is_set())
    if cancel_event is not None and sleep_fn is time.sleep:
        return not cancel_event.wait(timeout=delay)
    sleep_fn(delay)
    return not (cancel_event is not None and cancel_event.is_set())


class RetryPolicy:
    """Bounded exponential backoff retry policy for eligible transient errors only."""

    def __init__(self, *, max_retries: int, base_delay_seconds: float = 0.05) -> None:
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds

    def can_retry(self, exc: ProviderError, attempt: int) -> bool:
        return exc.retryable and attempt < self.max_retries

    def compute_delay(self, exc: ProviderError, attempt: int, remaining_seconds: float) -> float:
        if isinstance(exc, ProviderRateLimitError) and exc.retry_after_seconds is not None:
            raw_delay = exc.retry_after_seconds
        else:
            raw_delay = self.base_delay_seconds * (2**attempt)
        return max(0.0, min(raw_delay, remaining_seconds))

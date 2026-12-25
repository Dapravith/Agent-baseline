from __future__ import annotations

import random
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, TypeVar

from mitt_ai.core.errors import MittAIError

T = TypeVar("T")


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(MittAIError):
    def __init__(self, message: str = "Circuit breaker is open.") -> None:
        super().__init__(message, code="circuit_breaker_open", status_code=503)


class ConcurrencyBackpressureError(MittAIError):
    def __init__(self, message: str = "System busy; request rejected by backpressure.") -> None:
        super().__init__(message, code="concurrency_backpressure", status_code=503)


class ShutdownInProgressError(MittAIError):
    def __init__(self, message: str = "Service is shutting down.") -> None:
        super().__init__(message, code="shutdown_in_progress", status_code=503)


class CircuitBreaker:
    """Thread-safe circuit breaker supporting CLOSED, OPEN, and HALF_OPEN states."""

    def __init__(
        self,
        *,
        name: str = "default",
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive.")
        if recovery_timeout_seconds < 0:
            raise ValueError("recovery_timeout_seconds must be non-negative.")
        if half_open_max_calls <= 0:
            raise ValueError("half_open_max_calls must be positive.")

        self.name = name
        self._failure_threshold = failure_threshold
        self._recovery_timeout_seconds = recovery_timeout_seconds
        self._half_open_max_calls = half_open_max_calls
        self._clock = clock or time.monotonic

        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0
        self._half_open_successes = 0

    def _refresh_state_locked(self) -> None:
        if self._state is CircuitState.OPEN and self._opened_at is not None:
            if (self._clock() - self._opened_at) >= self._recovery_timeout_seconds:
                self._state = CircuitState.HALF_OPEN
                self._half_open_in_flight = 0
                self._half_open_successes = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._refresh_state_locked()
            return self._state

    def allow_request(self) -> bool:
        with self._lock:
            self._refresh_state_locked()
            if self._state is CircuitState.CLOSED:
                return True
            if self._state is CircuitState.OPEN:
                return False
            if self._half_open_in_flight < self._half_open_max_calls:
                self._half_open_in_flight += 1
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._refresh_state_locked()
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._half_open_successes += 1
                if self._half_open_successes >= self._half_open_max_calls:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    self._opened_at = None
                    self._half_open_in_flight = 0
                    self._half_open_successes = 0
            else:
                self._failure_count = 0

    def record_failure(self) -> None:
        with self._lock:
            self._refresh_state_locked()
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_successes = 0
                return

            self._failure_count += 1
            if self._failure_count >= self._failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        if not self.allow_request():
            raise CircuitBreakerOpenError(f"Circuit breaker '{self.name}' is open.")
        try:
            result = fn(*args, **kwargs)
        except BaseException:
            self.record_failure()
            raise
        self.record_success()
        return result

    def reset(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = 0
            self._half_open_successes = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_state_locked()
            return {
                "name": self.name,
                "state": self._state.value,
                "failure_count": self._failure_count,
                "half_open_in_flight": self._half_open_in_flight,
            }


class RetryWithJitter:
    """Bounded exponential backoff with jitter; skips non-retryable and non-idempotent calls."""

    def __init__(
        self,
        *,
        max_attempts: int = 3,
        base_delay_seconds: float = 0.25,
        max_delay_seconds: float = 10.0,
        multiplier: float = 2.0,
        jitter_ratio: float = 0.25,
        retryable_exceptions: tuple[type[BaseException], ...] = (
            TimeoutError,
            ConnectionError,
            OSError,
        ),
        non_retryable_exceptions: tuple[type[BaseException], ...] = (
            ValueError,
            TypeError,
            KeyError,
            MittAIError,
        ),
        is_retryable: Callable[[BaseException], bool] | None = None,
        rng: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive.")
        if base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be non-negative.")
        if max_delay_seconds < base_delay_seconds:
            raise ValueError("max_delay_seconds must be >= base_delay_seconds.")
        if multiplier < 1.0:
            raise ValueError("multiplier must be >= 1.0.")
        if not 0.0 <= jitter_ratio <= 1.0:
            raise ValueError("jitter_ratio must be between 0.0 and 1.0.")

        self.max_attempts = max_attempts
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self.multiplier = multiplier
        self.jitter_ratio = jitter_ratio
        self.retryable_exceptions = retryable_exceptions
        self.non_retryable_exceptions = non_retryable_exceptions
        self._is_retryable = is_retryable
        self._rng = rng or random.random
        self._sleep = sleep_fn or time.sleep

    def compute_delay(self, attempt: int) -> float:
        if attempt <= 0:
            raise ValueError("attempt must be >= 1.")
        raw = min(
            self.max_delay_seconds,
            self.base_delay_seconds * (self.multiplier ** (attempt - 1)),
        )
        if raw <= 0.0 or self.jitter_ratio == 0.0:
            return raw
        low = raw * (1.0 - self.jitter_ratio)
        sample = max(0.0, min(1.0, float(self._rng())))
        return low + (raw - low) * sample

    def should_retry(self, exc: BaseException, *, idempotent: bool = True) -> bool:
        if not idempotent:
            return False
        if isinstance(exc, self.non_retryable_exceptions):
            return False
        if self._is_retryable is not None:
            return self._is_retryable(exc)
        return isinstance(exc, self.retryable_exceptions)

    def execute(
        self,
        fn: Callable[..., T],
        *args: Any,
        idempotent: bool = True,
        on_retry: Callable[[int, BaseException, float], None] | None = None,
        **kwargs: Any,
    ) -> T:
        attempts_allowed = self.max_attempts if idempotent else 1
        for attempt in range(1, attempts_allowed + 1):
            try:
                return fn(*args, **kwargs)
            except BaseException as exc:
                if attempt >= attempts_allowed or not self.should_retry(exc, idempotent=idempotent):
                    raise
                delay = self.compute_delay(attempt)
                if on_retry is not None:
                    on_retry(attempt, exc, delay)
                if delay > 0.0:
                    self._sleep(delay)
        raise AssertionError("unreachable")


class BoundedConcurrencyGuard:
    """Enforces FIFO per-conversation ordering, global concurrency cap, and queue backpressure."""

    def __init__(
        self,
        *,
        max_global_concurrency: int = 16,
        max_queue_size: int = 64,
        max_per_conversation_queue: int = 8,
        acquire_timeout_seconds: float | None = None,
    ) -> None:
        if max_global_concurrency <= 0:
            raise ValueError("max_global_concurrency must be positive.")
        if max_queue_size < 0:
            raise ValueError("max_queue_size must be non-negative.")
        if max_per_conversation_queue <= 0:
            raise ValueError("max_per_conversation_queue must be positive.")

        self._max_global_concurrency = max_global_concurrency
        self._max_queue_size = max_queue_size
        self._max_per_conversation_queue = max_per_conversation_queue
        self._acquire_timeout_seconds = acquire_timeout_seconds

        self._global_semaphore = threading.BoundedSemaphore(max_global_concurrency)
        self._state_lock = threading.Lock()
        self._conv_queues: dict[str, deque[threading.Event]] = {}
        self._active_count = 0
        self._queued_count = 0

    def _dequeue_locked(self, conv_key: str, turn_event: threading.Event) -> None:
        queue = self._conv_queues.get(conv_key)
        if queue is None:
            return
        was_head = bool(queue) and queue[0] is turn_event
        try:
            queue.remove(turn_event)
        except ValueError:
            return
        if not queue:
            del self._conv_queues[conv_key]
        elif was_head:
            queue[0].set()

    @contextmanager
    def acquire(
        self,
        conversation_id: str | int,
        *,
        timeout_seconds: float | None = None,
    ) -> Iterator[None]:
        conv_key = str(conversation_id)
        timeout = (
            self._acquire_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        turn_event = threading.Event()

        with self._state_lock:
            queue = self._conv_queues.get(conv_key)
            conv_waiting = len(queue) if queue is not None else 0
            if conv_waiting >= self._max_per_conversation_queue:
                raise ConcurrencyBackpressureError(
                    "Too many pending requests for this conversation."
                )
            if self._active_count + self._queued_count >= (
                self._max_global_concurrency + self._max_queue_size
            ):
                raise ConcurrencyBackpressureError("Global request queue is full.")

            if queue is None:
                queue = deque()
                self._conv_queues[conv_key] = queue
            if not queue:
                turn_event.set()
            queue.append(turn_event)
            self._queued_count += 1

        deadline = None if timeout is None else (time.monotonic() + timeout)
        sem_acquired = False
        became_active = False
        try:
            wait_for_turn = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not turn_event.wait(timeout=wait_for_turn):
                raise ConcurrencyBackpressureError("Timed out waiting for conversation turn.")

            wait_for_sem = None if deadline is None else max(0.0, deadline - time.monotonic())
            if wait_for_sem is None:
                sem_acquired = self._global_semaphore.acquire()
            else:
                sem_acquired = self._global_semaphore.acquire(timeout=wait_for_sem)
            if not sem_acquired:
                raise ConcurrencyBackpressureError("Timed out waiting for execution slot.")

            with self._state_lock:
                self._queued_count = max(0, self._queued_count - 1)
                self._active_count += 1
                became_active = True

            yield
        finally:
            if sem_acquired:
                self._global_semaphore.release()
            with self._state_lock:
                if became_active:
                    self._active_count = max(0, self._active_count - 1)
                else:
                    self._queued_count = max(0, self._queued_count - 1)
                self._dequeue_locked(conv_key, turn_event)

    def run(
        self,
        conversation_id: str | int,
        fn: Callable[..., T],
        *args: Any,
        timeout_seconds: float | None = None,
        **kwargs: Any,
    ) -> T:
        with self.acquire(conversation_id, timeout_seconds=timeout_seconds):
            return fn(*args, **kwargs)

    def stats(self) -> dict[str, int]:
        with self._state_lock:
            return {
                "active": self._active_count,
                "queued": self._queued_count,
                "tracked_conversations": len(self._conv_queues),
            }


@dataclass
class ActiveRun:
    run_id: str
    chat_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.monotonic)
    superseded: bool = False

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()


class GracefulShutdownManager:
    """Tracks active runs, cancels obsolete per-chat runs, and drains gracefully on shutdown."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._drained = threading.Condition(self._lock)
        self._shutting_down = False
        self._active_runs: dict[str, ActiveRun] = {}
        self._chat_runs: dict[str, list[str]] = {}

    @property
    def is_shutting_down(self) -> bool:
        with self._lock:
            return self._shutting_down

    def register_run(
        self,
        chat_id: str | int,
        *,
        run_id: str | None = None,
        cancel_previous: bool = True,
    ) -> ActiveRun:
        chat_key = str(chat_id)
        resolved_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        with self._lock:
            if self._shutting_down:
                raise ShutdownInProgressError("Cannot accept new runs during shutdown.")
            if cancel_previous:
                for prev_id in list(self._chat_runs.get(chat_key, ())):
                    prev_run = self._active_runs.get(prev_id)
                    if prev_run is not None:
                        prev_run.superseded = True
                        prev_run.cancel_event.set()
            run = ActiveRun(
                run_id=resolved_run_id,
                chat_id=chat_key,
                started_at=self._clock(),
            )
            self._active_runs[resolved_run_id] = run
            self._chat_runs.setdefault(chat_key, []).append(resolved_run_id)
            return run

    def finish_run(self, run_id: str) -> None:
        with self._lock:
            run = self._active_runs.pop(run_id, None)
            if run is None:
                return
            chat_list = self._chat_runs.get(run.chat_id)
            if chat_list is not None:
                try:
                    chat_list.remove(run_id)
                except ValueError:
                    pass
                if not chat_list:
                    del self._chat_runs[run.chat_id]
            if not self._active_runs:
                self._drained.notify_all()

    @contextmanager
    def track_run(
        self,
        chat_id: str | int,
        *,
        run_id: str | None = None,
        cancel_previous: bool = True,
    ) -> Iterator[ActiveRun]:
        run = self.register_run(chat_id, run_id=run_id, cancel_previous=cancel_previous)
        try:
            yield run
        finally:
            self.finish_run(run.run_id)

    def cancel_chat_runs(self, chat_id: str | int) -> int:
        chat_key = str(chat_id)
        cancelled = 0
        with self._lock:
            for run_id in list(self._chat_runs.get(chat_key, ())):
                run = self._active_runs.get(run_id)
                if run is not None and not run.cancel_event.is_set():
                    run.cancel_event.set()
                    cancelled += 1
        return cancelled

    def cancel_all(self) -> int:
        cancelled = 0
        with self._lock:
            for run in self._active_runs.values():
                if not run.cancel_event.is_set():
                    run.cancel_event.set()
                    cancelled += 1
        return cancelled

    def active_run_count(self) -> int:
        with self._lock:
            return len(self._active_runs)

    def active_runs_for_chat(self, chat_id: str | int) -> list[ActiveRun]:
        chat_key = str(chat_id)
        with self._lock:
            return [
                self._active_runs[rid]
                for rid in self._chat_runs.get(chat_key, ())
                if rid in self._active_runs
            ]

    def initiate_shutdown(self, *, cancel_active: bool = False) -> None:
        with self._lock:
            self._shutting_down = True
            if cancel_active:
                for run in self._active_runs.values():
                    run.cancel_event.set()

    def drain(self, timeout_seconds: float = 10.0, *, cancel_on_timeout: bool = True) -> bool:
        deadline = self._clock() + max(0.0, timeout_seconds)
        with self._lock:
            self._shutting_down = True
            while self._active_runs:
                remaining = deadline - self._clock()
                if remaining <= 0.0:
                    if cancel_on_timeout:
                        for run in self._active_runs.values():
                            run.cancel_event.set()
                    return False
                self._drained.wait(timeout=remaining)
            return True

from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx
import pytest

from mitt_ai.core.errors import MittAIError
from mitt_ai.core.resilience import (
    BoundedConcurrencyGuard,
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
    ConcurrencyBackpressureError,
    GracefulShutdownManager,
    RetryWithJitter,
    ShutdownInProgressError,
)
from mitt_ai.telegram.transport import FakeTelegramTransport, HttpxTelegramTransport
from mitt_ai.telegram.ux import TelegramUXController


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestCircuitBreaker:
    def test_state_transitions_closed_open_half_open_closed(self) -> None:
        clock = FakeClock()
        cb = CircuitBreaker(
            name="llm",
            failure_threshold=2,
            recovery_timeout_seconds=10.0,
            half_open_max_calls=1,
            clock=clock,
        )
        assert cb.state is CircuitState.CLOSED
        assert cb.allow_request() is True

        cb.record_failure()
        assert cb.state is CircuitState.CLOSED
        cb.record_failure()
        assert cb.state is CircuitState.OPEN
        assert cb.allow_request() is False

        with pytest.raises(CircuitBreakerOpenError):
            cb.call(lambda: "blocked")

        clock.advance(9.9)
        assert cb.state is CircuitState.OPEN

        clock.advance(0.2)
        assert cb.state is CircuitState.HALF_OPEN
        assert cb.allow_request() is True
        assert cb.allow_request() is False

        cb.record_success()
        assert cb.state is CircuitState.CLOSED
        assert cb.snapshot()["failure_count"] == 0

    def test_half_open_failure_reopens_circuit(self) -> None:
        clock = FakeClock()
        cb = CircuitBreaker(
            failure_threshold=1,
            recovery_timeout_seconds=5.0,
            clock=clock,
        )
        with pytest.raises(RuntimeError):
            cb.call(self._boom)
        assert cb.state is CircuitState.OPEN

        clock.advance(5.0)
        assert cb.state is CircuitState.HALF_OPEN
        with pytest.raises(RuntimeError):
            cb.call(self._boom)
        assert cb.state is CircuitState.OPEN

        cb.reset()
        assert cb.state is CircuitState.CLOSED
        assert cb.call(lambda: "ok") == "ok"

    @staticmethod
    def _boom() -> str:
        raise RuntimeError("upstream failed")

    def test_invalid_configuration_raises(self) -> None:
        with pytest.raises(ValueError):
            CircuitBreaker(failure_threshold=0)
        with pytest.raises(ValueError):
            CircuitBreaker(recovery_timeout_seconds=-1.0)
        with pytest.raises(ValueError):
            CircuitBreaker(half_open_max_calls=0)


class TestRetryWithJitter:
    def test_backoff_and_jitter_bounds(self) -> None:
        low_retry = RetryWithJitter(
            max_attempts=5,
            base_delay_seconds=0.5,
            max_delay_seconds=3.0,
            multiplier=2.0,
            jitter_ratio=0.4,
            rng=lambda: 0.0,
        )
        high_retry = RetryWithJitter(
            max_attempts=5,
            base_delay_seconds=0.5,
            max_delay_seconds=3.0,
            multiplier=2.0,
            jitter_ratio=0.4,
            rng=lambda: 1.0,
        )
        for attempt, expected_cap in [(1, 0.5), (2, 1.0), (3, 2.0), (4, 3.0), (5, 3.0)]:
            low = low_retry.compute_delay(attempt)
            high = high_retry.compute_delay(attempt)
            assert pytest.approx(expected_cap * 0.6) == low
            assert pytest.approx(expected_cap) == high
            assert 0.0 <= low <= high <= 3.0

    def test_retries_transient_error_and_succeeds(self) -> None:
        sleeps: list[float] = []
        retries_seen: list[tuple[int, str, float]] = []
        retry = RetryWithJitter(
            max_attempts=3,
            base_delay_seconds=0.1,
            max_delay_seconds=1.0,
            jitter_ratio=0.5,
            rng=lambda: 0.5,
            sleep_fn=sleeps.append,
        )
        attempts = {"count": 0}

        def flaky() -> str:
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise TimeoutError("transient timeout")
            return "recovered"

        result = retry.execute(
            flaky,
            idempotent=True,
            on_retry=lambda n, exc, delay: retries_seen.append((n, type(exc).__name__, delay)),
        )
        assert result == "recovered"
        assert attempts["count"] == 3
        assert len(sleeps) == 2
        assert len(retries_seen) == 2
        assert sleeps[0] < sleeps[1]

    def test_skips_non_retryable_and_non_idempotent(self) -> None:
        sleeps: list[float] = []
        retry = RetryWithJitter(max_attempts=4, base_delay_seconds=0.1, sleep_fn=sleeps.append)

        non_retryable_calls = {"count": 0}

        def bad_value() -> None:
            non_retryable_calls["count"] += 1
            raise ValueError("invalid input")

        with pytest.raises(ValueError):
            retry.execute(bad_value, idempotent=True)
        assert non_retryable_calls["count"] == 1
        assert sleeps == []

        domain_calls = {"count": 0}

        def domain_error() -> None:
            domain_calls["count"] += 1
            raise MittAIError("domain error")

        with pytest.raises(MittAIError):
            retry.execute(domain_error, idempotent=True)
        assert domain_calls["count"] == 1

        non_idempotent_calls = {"count": 0}

        def side_effect() -> None:
            non_idempotent_calls["count"] += 1
            raise ConnectionError("network reset")

        with pytest.raises(ConnectionError):
            retry.execute(side_effect, idempotent=False)
        assert non_idempotent_calls["count"] == 1
        assert sleeps == []


class TestBoundedConcurrencyGuard:
    def test_per_conversation_fifo_ordering(self) -> None:
        guard = BoundedConcurrencyGuard(
            max_global_concurrency=4,
            max_queue_size=10,
            max_per_conversation_queue=10,
        )
        first_entered = threading.Event()
        release_first = threading.Event()
        order: list[str] = []
        active_in_chat = {"count": 0, "max": 0}
        lock = threading.Lock()

        def worker(label: str, hold: bool = False) -> None:
            with guard.acquire("chat-1"):
                with lock:
                    active_in_chat["count"] += 1
                    active_in_chat["max"] = max(active_in_chat["max"], active_in_chat["count"])
                    order.append(f"start:{label}")
                if hold:
                    first_entered.set()
                    release_first.wait(timeout=2.0)
                else:
                    time.sleep(0.01)
                with lock:
                    order.append(f"end:{label}")
                    active_in_chat["count"] -= 1

        t1 = threading.Thread(target=worker, args=("1", True))
        t1.start()
        assert first_entered.wait(timeout=2.0)

        t2 = threading.Thread(target=worker, args=("2", False))
        t2.start()
        time.sleep(0.02)
        t3 = threading.Thread(target=worker, args=("3", False))
        t3.start()
        time.sleep(0.02)

        release_first.set()
        for t in (t1, t2, t3):
            t.join(timeout=2.0)

        assert active_in_chat["max"] == 1
        assert order == ["start:1", "end:1", "start:2", "end:2", "start:3", "end:3"]
        assert guard.stats() == {"active": 0, "queued": 0, "tracked_conversations": 0}

    def test_global_concurrency_and_backpressure(self) -> None:
        guard = BoundedConcurrencyGuard(
            max_global_concurrency=1,
            max_queue_size=1,
            max_per_conversation_queue=2,
        )
        entered = threading.Event()
        release = threading.Event()

        def blocker() -> None:
            with guard.acquire("chat-a"):
                entered.set()
                release.wait(timeout=2.0)

        t1 = threading.Thread(target=blocker)
        t1.start()
        assert entered.wait(timeout=2.0)

        queued_started = threading.Event()

        def waiter() -> None:
            queued_started.set()
            with guard.acquire("chat-b"):
                pass

        t2 = threading.Thread(target=waiter)
        t2.start()
        assert queued_started.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while guard.stats()["queued"] < 1 and time.monotonic() < deadline:
            time.sleep(0.005)

        with pytest.raises(ConcurrencyBackpressureError):
            with guard.acquire("chat-c"):
                pass

        release.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        assert guard.stats() == {"active": 0, "queued": 0, "tracked_conversations": 0}

    def test_per_conversation_queue_backpressure_and_timeout(self) -> None:
        guard = BoundedConcurrencyGuard(
            max_global_concurrency=2,
            max_queue_size=10,
            max_per_conversation_queue=1,
        )
        entered = threading.Event()
        release = threading.Event()

        def holder() -> None:
            with guard.acquire("same-chat"):
                entered.set()
                release.wait(timeout=2.0)

        t = threading.Thread(target=holder)
        t.start()
        assert entered.wait(timeout=2.0)

        with pytest.raises(ConcurrencyBackpressureError):
            guard.run("same-chat", lambda: "never")

        release.set()
        t.join(timeout=2.0)

        timeout_guard = BoundedConcurrencyGuard(
            max_global_concurrency=1,
            max_queue_size=4,
            max_per_conversation_queue=4,
            acquire_timeout_seconds=0.05,
        )
        entered.clear()
        release.clear()

        def hold_global() -> None:
            with timeout_guard.acquire("chat-1"):
                entered.set()
                release.wait(timeout=2.0)

        t2 = threading.Thread(target=hold_global)
        t2.start()
        assert entered.wait(timeout=2.0)
        with pytest.raises(ConcurrencyBackpressureError):
            with timeout_guard.acquire("chat-2"):
                pass
        release.set()
        t2.join(timeout=2.0)
        assert timeout_guard.stats() == {"active": 0, "queued": 0, "tracked_conversations": 0}


class TestGracefulShutdownManager:
    def test_obsolete_run_cancellation_per_chat(self) -> None:
        mgr = GracefulShutdownManager()
        run1 = mgr.register_run("chat-1", run_id="r1")
        run_other = mgr.register_run("chat-2", run_id="r2")

        assert not run1.is_cancelled
        assert not run_other.is_cancelled
        assert mgr.active_run_count() == 2

        run1_new = mgr.register_run("chat-1", run_id="r3")
        assert run1.is_cancelled is True
        assert run1.superseded is True
        assert run1_new.is_cancelled is False
        assert run_other.is_cancelled is False

        mgr.finish_run(run1.run_id)
        mgr.finish_run(run1_new.run_id)
        mgr.finish_run(run_other.run_id)
        assert mgr.active_run_count() == 0

    def test_graceful_drain_and_reject_new_runs(self) -> None:
        mgr = GracefulShutdownManager()
        started = threading.Event()

        def worker() -> None:
            with mgr.track_run("chat-1", run_id="drain-1"):
                started.set()
                time.sleep(0.05)

        t = threading.Thread(target=worker)
        t.start()
        assert started.wait(timeout=2.0)

        drained = mgr.drain(timeout_seconds=2.0)
        t.join(timeout=2.0)
        assert drained is True
        assert mgr.is_shutting_down is True

        with pytest.raises(ShutdownInProgressError):
            mgr.register_run("chat-1")

    def test_drain_timeout_cancels_remaining_runs(self) -> None:
        mgr = GracefulShutdownManager()
        run = mgr.register_run("chat-1", run_id="stuck-1")
        drained = mgr.drain(timeout_seconds=0.03, cancel_on_timeout=True)
        assert drained is False
        assert run.is_cancelled is True
        mgr.finish_run(run.run_id)


class TestTransportPoolingAndMethods:
    def test_httpx_transport_reuses_persistent_client_and_closes(self) -> None:
        recorded: list[tuple[str, dict[str, Any]]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append((request.url.path, json.loads(request.content.decode("utf-8"))))
            return httpx.Response(200, json={"ok": True})

        shared_client = httpx.Client(transport=httpx.MockTransport(handler))
        transport = HttpxTelegramTransport("test-token", client=shared_client)
        assert transport.client is shared_client

        assert transport.send_message(101, "hello", buttons=(("Yes", "cb:yes"),)) is True
        assert transport.answer_callback_query("cbq-1", "done") is True
        assert transport.send_chat_action(101, action="typing") is True
        assert transport.edit_message_text(101, 55, "updated") is True
        assert transport.client is shared_client

        assert [path for path, _ in recorded] == [
            "/bottest-token/sendMessage",
            "/bottest-token/answerCallbackQuery",
            "/bottest-token/sendChatAction",
            "/bottest-token/editMessageText",
        ]
        assert recorded[2][1] == {"chat_id": 101, "action": "typing"}
        assert recorded[3][1] == {"chat_id": 101, "message_id": 55, "text": "updated"}

        # External client is not closed by transport.close()
        transport.close()
        assert shared_client.is_closed is False
        shared_client.close()

        # Owned client is created with persistent pooling and closed on exit
        with HttpxTelegramTransport(
            "owned-token",
            max_connections=12,
            max_keepalive_connections=6,
        ) as owned:
            owned_client = owned.client
            assert isinstance(owned_client, httpx.Client)
            assert owned_client.is_closed is False
        assert owned_client.is_closed is True

    def test_fake_telegram_transport_actions_and_edits(self) -> None:
        ok_transport = FakeTelegramTransport()
        assert ok_transport.send_chat_action(7) is True
        assert ok_transport.edit_message_text(7, 99, "progress") is True
        assert ok_transport.chat_actions == [(7, "typing")]
        assert ok_transport.edited_messages == [(7, 99, "progress")]

        failing = FakeTelegramTransport(should_fail=True)
        assert failing.send_chat_action(7) is False
        assert failing.edit_message_text(7, 99, "progress") is False


class TestTelegramUXController:
    def test_typing_indicators_rate_limited_and_long_op_context(self) -> None:
        clock = FakeClock()
        transport = FakeTelegramTransport()
        ux = TelegramUXController(
            transport,
            typing_interval_seconds=4.0,
            long_op_threshold_seconds=0.02,
            clock=clock,
        )

        assert ux.send_typing(10) is True
        assert ux.send_typing(10) is False
        clock.advance(4.1)
        assert ux.send_typing(10) is True
        assert transport.chat_actions == [(10, "typing"), (10, "typing")]

        # Short op finishing before delay should not emit extra typing
        with ux.typing_indicator(20, delay_seconds=0.5):
            pass
        assert (20, "typing") not in transport.chat_actions

        # Long op exceeding delay emits typing indicator
        with ux.typing_indicator(30, delay_seconds=0.01, refresh_interval_seconds=0.5):
            time.sleep(0.05)
        assert (30, "typing") in transport.chat_actions

    def test_edit_message_rate_limiting_and_dedup(self) -> None:
        clock = FakeClock()
        transport = FakeTelegramTransport()
        ux = TelegramUXController(transport, min_edit_interval_seconds=1.5, clock=clock)

        assert ux.edit_message(1, 50, "Step 1") is True
        assert ux.edit_message(1, 50, "Step 2") is False

        clock.advance(1.6)
        assert ux.edit_message(1, 50, "Step 1") is False
        assert ux.edit_message(1, 50, "Step 2") is True

        assert ux.edit_message(1, 50, "Final", force=True) is True
        assert transport.edited_messages == [
            (1, 50, "Step 1"),
            (1, 50, "Step 2"),
            (1, 50, "Final"),
        ]

    def test_duplicate_and_out_of_order_reply_prevention_with_cancellation(self) -> None:
        transport = FakeTelegramTransport()
        shutdown = GracefulShutdownManager()
        ux = TelegramUXController(transport, shutdown_manager=shutdown)

        turn1 = ux.begin_turn(42, turn_id="t1")
        assert ux.is_turn_current(turn1) is True

        turn2 = ux.begin_turn(42, turn_id="t2")
        assert turn1.is_cancelled is True
        assert ux.is_turn_current(turn1) is False
        assert ux.is_turn_current(turn2) is True

        # Out-of-order late reply from turn1 must be suppressed
        assert ux.send_reply(turn1, "stale reply") is False
        # Current turn2 reply succeeds once; duplicate reply is suppressed
        assert ux.send_reply(turn2, "fresh reply") is True
        assert ux.send_reply(turn2, "duplicate fresh reply") is False

        ux.finish_turn(turn1)
        ux.finish_turn(turn2)
        assert shutdown.active_run_count() == 0
        assert [m.text for m in transport.sent] == ["fresh reply"]

    def test_concise_redacted_recovery_messages(self) -> None:
        transport = FakeTelegramTransport()
        ux = TelegramUXController(transport)

        assert "temporarily unavailable" in ux.format_recovery_message(CircuitBreakerOpenError())
        assert "high traffic" in ux.format_recovery_message(ConcurrencyBackpressureError())
        assert "restarting" in ux.format_recovery_message(ShutdownInProgressError())
        assert "too long" in ux.format_recovery_message(TimeoutError())

        leaky_error = RuntimeError(
            "Failed calling https://api.telegram.org/bot12345678:ABCDEFGHIJKLMNOPQRSTUVWXYZ12345 "
            "with Bearer eyJhbGciOiJIUzI1NiJ9.secret.sig and "
            "postgresql://admin:supersecret@db.internal:5432/mitt "
            "at /Users/dev/mitt/src/mitt_ai/secret.py:99 sk-1234567890abcdef1234567890"
        )
        msg = ux.format_recovery_message(leaky_error, max_length=160)
        assert len(msg) <= 160
        assert "ABCDEFGHIJKLMNOPQRSTUVWXYZ12345" not in msg
        assert "supersecret" not in msg
        assert "eyJhbGciOiJIUzI1NiJ9" not in msg
        assert "sk-1234567890" not in msg
        assert "/Users/dev/mitt" not in msg

        with ux.track_turn(99) as turn:
            assert ux.send_recovery_message(turn, leaky_error) is True
        assert len(transport.sent) == 1
        assert "supersecret" not in transport.sent[0].text

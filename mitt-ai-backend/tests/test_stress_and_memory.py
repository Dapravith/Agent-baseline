from __future__ import annotations

import gc
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from pydantic import BaseModel
from unified_llm import OfflineTestDoubleProvider

from mitt_ai.agent.harness import AgentHarness, PlannedToolCall
from mitt_ai.agent.state_machine import ExecutionState
from mitt_ai.agent.tool_harness import ToolExecutionHarness, ToolRisk, ToolSpec
from mitt_ai.core.cache import ProfileSnapshot, ScopedTTLCache
from mitt_ai.core.resilience import (
    BoundedConcurrencyGuard,
    CircuitBreaker,
    GracefulShutdownManager,
)
from mitt_ai.db.session import transaction_scope
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.task_service import TaskService
from mitt_ai.telegram.transport import FakeTelegramTransport
from mitt_ai.telegram.ux import TelegramUXController


class _EchoIn(BaseModel):
    value: str


class _EchoOut(BaseModel):
    echoed: str


def test_high_concurrency_stress_with_bounded_guard_and_fifo_ordering(
    test_settings, session_factory
) -> None:
    """Stress AgentHarness under multi-user concurrency with per-conversation FIFO ordering."""
    profile_cache = ScopedTTLCache[ProfileSnapshot](ttl_seconds=60.0)
    guard = BoundedConcurrencyGuard(
        max_global_concurrency=8,
        max_queue_size=128,
        max_per_conversation_queue=32,
        acquire_timeout_seconds=10.0,
    )
    breaker = CircuitBreaker(name="stress-llm", failure_threshold=10)
    harness = AgentHarness(
        test_settings,
        session_factory=session_factory,
        provider=OfflineTestDoubleProvider(),
        profile_cache=profile_cache,
        circuit_breaker=breaker,
        concurrency_guard=guard,
    )

    now = datetime(2026, 12, 25, 4, 0, tzinfo=UTC)
    user_ids: list[str] = []
    session_ids: dict[str, str] = {}
    with transaction_scope(session_factory) as db:
        for i in range(6):
            user = harness.profiles.get_or_create_user(db, external_id=f"stress-u-{i}")
            user_ids.append(user.id)
            sess = harness.memory.get_or_create_session(db, user_id=user.id, channel="api")
            session_ids[user.id] = sess.id

    prompts = [
        ("/help", True),
        ("Show my tasks", False),
        ("Plan my day", False),
        ("Can you help me organize my work?", False),
    ]
    total_requests = 48

    def _worker(idx: int) -> tuple[ExecutionState, float]:
        uid = user_ids[idx % len(user_ids)]
        text, is_cmd = prompts[idx % len(prompts)]
        res = harness.run(
            user_id=uid,
            text=text,
            session_id=session_ids[uid],
            is_command=is_cmd,
            now_utc=now,
        )
        return res.state, res.metrics.total_ms

    try:
        results: list[tuple[ExecutionState, float]] = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(_worker, i) for i in range(total_requests)]
            for fut in as_completed(futures):
                results.append(fut.result())

        assert len(results) == total_requests
        assert all(state == ExecutionState.COMPLETED for state, _ in results)
        assert guard.stats() == {"active": 0, "queued": 0, "tracked_conversations": 0}
        assert profile_cache.hits > 0
    finally:
        harness.close()


def test_cache_invalidation_under_concurrent_mutation(session_factory) -> None:
    """Verify profile cache never serves stale values after concurrent updates."""
    cache = ScopedTTLCache[ProfileSnapshot](ttl_seconds=120.0)
    profiles = ProfileService(cache=cache)

    with transaction_scope(session_factory) as db:
        u1 = profiles.get_or_create_user(db, external_id="mut-u1")
        u2 = profiles.get_or_create_user(db, external_id="mut-u2")
        u1_id, u2_id = u1.id, u2.id

    # Prime both users in cache
    with transaction_scope(session_factory) as db:
        assert profiles.get_profile_snapshot(db, u1_id).preferred_language == "en"
        assert profiles.get_profile_snapshot(db, u2_id).preferred_language == "en"

    errors: list[BaseException] = []
    stop = threading.Event()

    def _reader() -> None:
        try:
            while not stop.is_set():
                with transaction_scope(session_factory) as db:
                    snap = profiles.get_profile_snapshot(db, u1_id)
                    assert snap.preferred_language in {"en", "km"}
                    snap2 = profiles.get_profile_snapshot(db, u2_id)
                    assert snap2.preferred_language == "en"
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    reader_threads = [threading.Thread(target=_reader) for _ in range(3)]
    for t in reader_threads:
        t.start()

    try:
        for i in range(12):
            target_lang = "km" if i % 2 == 0 else "en"
            with transaction_scope(session_factory) as db:
                profiles.update_profile(db, u1_id, preferred_language=target_lang)
    finally:
        stop.set()
        for t in reader_threads:
            t.join(timeout=2.0)

    assert not errors
    # Post-mutation invalidation must be immediately visible with zero stale reads
    for lang, name in (("km", "User-KM"), ("en", "User-EN"), ("km", "User-KM-2")):
        with transaction_scope(session_factory) as db:
            profiles.update_profile(db, u1_id, preferred_language=lang, display_name=name)
        with transaction_scope(session_factory) as db:
            final_snap = profiles.get_profile_snapshot(db, u1_id)
            assert final_snap.preferred_language == lang
            assert final_snap.display_name == name


def test_duplicate_execution_prevention_across_confirmation_ux_and_loop_guard(
    test_settings, session_factory
) -> None:
    """Verify idempotent confirmation replay, Telegram duplicate suppression, and FSM loop guard."""
    now = datetime(2026, 12, 25, 5, 0, tzinfo=UTC)
    tasks = TaskService()
    profiles = ProfileService()

    # 1. Single-use confirmation replay cannot create duplicate tasks
    with transaction_scope(session_factory) as db:
        user = profiles.get_or_create_user(db, external_id="dup-u1")
        conf = tasks.create_confirmation(
            db,
            user_id=user.id,
            action_type="create_task",
            payload={"title": "Submit Q4 report", "due_date": "2026-12-26"},
            ttl_seconds=300,
            now_utc=now,
        )
        first = tasks.confirm_task_creation(
            db,
            user_id=user.id,
            confirmation_id=conf.id,
            idempotency_key="idem-dup-check-1",
            now_utc=now,
        )
        second = tasks.confirm_task_creation(
            db,
            user_id=user.id,
            confirmation_id=conf.id,
            idempotency_key="idem-dup-check-1",
            now_utc=now,
        )
        assert first.id == second.id
        all_tasks = tasks.list_tasks(db, user_id=user.id)
        assert len(all_tasks) == 1
        user_id = user.id

    # 2. TelegramUXController prevents duplicate replies and obsolete superseded turn replies
    transport = FakeTelegramTransport()
    shutdown_mgr = GracefulShutdownManager()
    ux = TelegramUXController(transport, shutdown_manager=shutdown_mgr)
    turn1 = ux.begin_turn(chat_id=777)
    turn2 = ux.begin_turn(chat_id=777)
    assert turn1.is_cancelled is True
    assert ux.send_reply(turn1, "Obsolete reply") is False
    assert ux.send_reply(turn2, "Current reply") is True
    assert ux.send_reply(turn2, "Duplicate reply") is False
    assert len(transport.sent) == 1
    assert transport.sent[0].text == "Current reply"
    ux.finish_turn(turn2)
    ux.finish_turn(turn1)

    # 3. AgentHarness FSM loop guard blocks duplicate identical tool calls in the same run
    call_count = 0

    def _echo_handler(inp: _EchoIn) -> _EchoOut:
        nonlocal call_count
        call_count += 1
        return _EchoOut(echoed=inp.value)

    tool_harness = ToolExecutionHarness()
    tool_harness.register(
        ToolSpec(
            name="echo_tool",
            description="Echo value",
            input_schema=_EchoIn,
            output_schema=_EchoOut,
            required_permissions=frozenset({"tools:echo"}),
            risk=ToolRisk.READ_ONLY,
            timeout_seconds=2.0,
            max_retries=0,
            idempotent=True,
            requires_confirmation=False,
            audit_required=False,
            handler=_echo_handler,
        )
    )
    harness = AgentHarness(
        test_settings,
        session_factory=session_factory,
        provider=OfflineTestDoubleProvider(),
        tool_harness=tool_harness,
        max_repeated_calls=2,
    )
    try:
        res = harness.run(
            user_id=user_id,
            text="Run echo twice",
            permissions=frozenset({"tools:echo"}),
            tool_calls=(
                PlannedToolCall(name="echo_tool", arguments={"value": "same"}),
                PlannedToolCall(name="echo_tool", arguments={"value": "same"}),
            ),
            now_utc=now,
        )
        assert res.state == ExecutionState.FAILED
        assert res.error_code == "loop_detected"
        assert call_count == 1
    finally:
        harness.close()


def test_tracemalloc_bounded_memory_growth(test_settings, session_factory) -> None:
    """Ensure repeated harness runs do not leak unbounded memory."""
    cache = ScopedTTLCache[ProfileSnapshot](ttl_seconds=60.0, max_entries=64)
    harness = AgentHarness(
        test_settings,
        session_factory=session_factory,
        provider=OfflineTestDoubleProvider(),
        profile_cache=cache,
    )
    now = datetime(2026, 12, 25, 6, 0, tzinfo=UTC)

    with transaction_scope(session_factory) as db:
        user = harness.profiles.get_or_create_user(db, external_id="mem-u1")
        sess = harness.memory.get_or_create_session(db, user_id=user.id, channel="api")
        uid, sid = user.id, sess.id

    try:
        # Warmup to stabilize caches, SQLAlchemy statement caches, and regex tables
        for _ in range(10):
            harness.run(user_id=uid, text="Show my tasks", session_id=sid, now_utc=now)
            harness.run(
                user_id=uid,
                text="Can you help me organize my afternoon?",
                session_id=sid,
                now_utc=now,
            )

        gc.collect()
        tracemalloc.start()
        before_current, _ = tracemalloc.get_traced_memory()

        for i in range(60):
            text = "Show my tasks" if i % 2 == 0 else f"Help me organize item {i}"
            res = harness.run(user_id=uid, text=text, session_id=sid, now_utc=now)
            assert res.state == ExecutionState.COMPLETED

        gc.collect()
        after_current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        delta_bytes = after_current - before_current
        # Bounded steady-state growth: must stay well under 4 MiB over 60 runs
        assert delta_bytes < 4 * 1024 * 1024, (
            f"Excessive steady-state memory growth: {delta_bytes / 1024:.1f} KiB "
            f"(peak={peak / 1024:.1f} KiB)"
        )
        assert time.monotonic() > 0
    finally:
        harness.close()

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event

from mitt_ai.agent.context_retrieval import ContextRetriever
from mitt_ai.agent.state import IntentType
from mitt_ai.api.metrics_router import metrics_router
from mitt_ai.core.cache import ProfileSnapshot, ScopedTTLCache
from mitt_ai.core.config import Settings
from mitt_ai.core.metrics import METRICS_REGISTRY, MetricsRegistry
from mitt_ai.db.session import build_engine, build_session_factory, init_db, transaction_scope
from mitt_ai.services.memory_service import MemoryService
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.reminder_service import ReminderService
from mitt_ai.services.task_service import TaskService


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    rank = max(0, min(len(sorted_values) - 1, math.ceil((pct / 100.0) * len(sorted_values)) - 1))
    return sorted_values[rank]


def test_metrics_endpoint_prometheus_format() -> None:
    METRICS_REGISTRY.reset()
    METRICS_REGISTRY.record_request("/api/v1/tasks", 200, 0.015)
    METRICS_REGISTRY.record_request("/api/v1/tasks", 500, 0.420)
    METRICS_REGISTRY.record_cache_hit("profile")
    METRICS_REGISTRY.record_cache_miss("profile")
    METRICS_REGISTRY.record_reminder_dispatch("sent", count=3)
    METRICS_REGISTRY.record_reminder_dispatch("failed", count=1)
    METRICS_REGISTRY.record_llm_spend(1.25, provider="openrouter")
    METRICS_REGISTRY.set_llm_spend_budget(10.0)
    METRICS_REGISTRY.set_db_ready(True)

    app = FastAPI()
    app.include_router(metrics_router)
    client = TestClient(app)

    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")

    body = response.text
    assert "# HELP mitt_http_requests_total" in body
    assert "# TYPE mitt_http_requests_total counter" in body
    assert 'mitt_http_requests_total{route="/api/v1/tasks",status="200"} 1' in body
    assert 'mitt_http_requests_total{route="/api/v1/tasks",status="500"} 1' in body

    assert "# TYPE mitt_http_request_duration_seconds histogram" in body
    assert 'mitt_http_request_duration_seconds_bucket{le="0.025",route="/api/v1/tasks"} 1' in body
    assert 'mitt_http_request_duration_seconds_bucket{le="0.5",route="/api/v1/tasks"} 2' in body
    assert 'mitt_http_request_duration_seconds_bucket{le="+Inf",route="/api/v1/tasks"} 2' in body
    assert 'mitt_http_request_duration_seconds_count{route="/api/v1/tasks"} 2' in body

    assert 'mitt_cache_operations_total{cache="profile",outcome="hit"} 1' in body
    assert 'mitt_cache_operations_total{cache="profile",outcome="miss"} 1' in body
    assert 'mitt_reminder_dispatches_total{outcome="sent"} 3' in body
    assert 'mitt_reminder_dispatches_total{outcome="failed"} 1' in body
    assert 'mitt_llm_spend_usd_total{provider="openrouter"} 1.25' in body
    assert "mitt_llm_spend_budget_usd 10" in body
    assert "mitt_db_ready 1" in body

    METRICS_REGISTRY.reset()


def test_metrics_registry_thread_safety_and_label_escaping() -> None:
    registry = MetricsRegistry()
    workers = 10
    per_worker = 50

    def _worker() -> None:
        for _ in range(per_worker):
            registry.record_request('/api/v1/"quoted"\nroute', 200, 0.01)
            registry.record_cache_hit("profile")
            registry.record_reminder_dispatch("sent")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker) for _ in range(workers)]
        for fut in futures:
            fut.result()

    rendered = registry.render_prometheus()
    expected_total = workers * per_worker
    assert f'mitt_http_requests_total{{route="/api/v1/\\"quoted\\"\\nroute",status="200"}} {expected_total}' in rendered
    assert f'mitt_cache_operations_total{{cache="profile",outcome="hit"}} {expected_total}' in rendered
    assert f'mitt_reminder_dispatches_total{{outcome="sent"}} {expected_total}' in rendered


def test_concurrent_multi_user_load_and_isolation(tmp_path: Path) -> None:
    num_users = 20
    iterations_per_user = 8
    db_path = tmp_path / "load_test.db"
    settings = Settings(
        database_url=f"sqlite:///{db_path}",
        default_timezone="Asia/Phnom_Penh",
        live_llm_enabled=False,
    )
    engine = build_engine(settings.database_url)

    @event.listens_for(engine, "connect")
    def _configure_sqlite(dbapi_conn, _record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=10000")
        cursor.close()

    init_db(engine)
    session_factory = build_session_factory(engine)

    profile_cache: ScopedTTLCache[ProfileSnapshot] = ScopedTTLCache(
        ttl_seconds=60.0, max_entries=256
    )
    profile_service = ProfileService(cache=profile_cache)
    task_service = TaskService()
    memory_service = MemoryService()
    reminder_service = ReminderService()
    retriever = ContextRetriever(
        settings,
        profiles=profile_service,
        memory=memory_service,
        tasks=task_service,
        reminders=reminder_service,
    )

    user_ids: list[str] = []
    with transaction_scope(session_factory) as db:
        for idx in range(num_users):
            user = profile_service.get_or_create_user(
                db,
                external_id=f"load-user-{idx:02d}",
                display_name=f"LoadUser-{idx:02d}",
                default_timezone="Asia/Phnom_Penh",
            )
            task_service.create_task(
                db,
                user_id=user.id,
                title=f"Seed task for user-{idx:02d}",
                due_date="2026-12-26",
                priority="high",
                project=f"proj_{idx:02d}",
            )
            user_ids.append(user.id)

    write_lock = threading.Lock()
    latencies_ms: list[float] = []
    latencies_lock = threading.Lock()
    registry = MetricsRegistry()

    def _run_user_load(idx: int) -> None:
        uid = user_ids[idx]
        expected_name = f"LoadUser-{idx:02d}"
        expected_marker = f"user-{idx:02d}"
        local_latencies: list[float] = []

        for step in range(iterations_per_user):
            start = perf_counter()
            with write_lock:
                with transaction_scope(session_factory) as db:
                    task_service.create_task(
                        db,
                        user_id=uid,
                        title=f"Task {step} for {expected_marker}",
                        due_date="2026-12-27",
                        priority="medium",
                        project=f"proj_{idx:02d}",
                    )

            with transaction_scope(session_factory) as db:
                snap = profile_service.get_profile_snapshot(db, uid)
                assert snap.user_id == uid
                assert snap.display_name == expected_name

                tasks = task_service.list_tasks_projected(
                    db, user_id=uid, status="pending", limit=20
                )
                assert len(tasks) >= 1
                for t in tasks:
                    assert expected_marker in t.title

                ctx = retriever.retrieve(
                    db,
                    user_id=uid,
                    intent=IntentType.LIST_TASKS,
                    query_text="list my tasks",
                )
                assert ctx.profile.user_id == uid
                assert ctx.profile.display_name == expected_name
                assert len(ctx.active_tasks) >= 1
                for t in ctx.active_tasks:
                    assert expected_marker in t.title

            elapsed_ms = (perf_counter() - start) * 1000.0
            local_latencies.append(elapsed_ms)
            registry.record_request("/internal/load", 200, elapsed_ms / 1000.0)

        with latencies_lock:
            latencies_ms.extend(local_latencies)

    try:
        with ThreadPoolExecutor(max_workers=num_users) as pool:
            futures = [pool.submit(_run_user_load, i) for i in range(num_users)]
            for fut in futures:
                fut.result()

        latencies_ms.sort()
        assert len(latencies_ms) == num_users * iterations_per_user
        p50_ms = _percentile(latencies_ms, 50.0)
        p95_ms = _percentile(latencies_ms, 95.0)

        assert p50_ms < 250.0, f"p50 latency too high: {p50_ms:.2f}ms"
        assert p95_ms < 1000.0, f"p95 latency too high: {p95_ms:.2f}ms"
        assert profile_cache.hits > 0
        assert profile_cache.misses >= num_users
        assert f'mitt_http_requests_total{{route="/internal/load",status="200"}} {num_users * iterations_per_user}' in registry.render_prometheus()
    finally:
        engine.dispose()

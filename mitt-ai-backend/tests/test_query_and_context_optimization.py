from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient
from sqlalchemy import event

from mitt_ai.agent.context_retrieval import ContextRetriever
from mitt_ai.agent.orchestrator import MittOrchestrator
from mitt_ai.agent.state import IntentType
from mitt_ai.api.app import create_app
from mitt_ai.core.cache import ProfileSnapshot, ScopedTTLCache
from mitt_ai.db.session import sync_pool_metrics, transaction_scope
from mitt_ai.services.memory_service import MemoryService
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.reminder_service import ReminderService
from mitt_ai.services.task_service import TaskService


def test_intent_driven_context_retrieval_and_no_select_star(
    test_settings, db_engine, session_factory
) -> None:
    cache = ScopedTTLCache[ProfileSnapshot](ttl_seconds=60.0)
    profiles = ProfileService(cache=cache)
    memory = MemoryService(cache=cache)
    tasks = TaskService()
    reminders = ReminderService()
    retriever = ContextRetriever(
        test_settings, profiles=profiles, memory=memory, tasks=tasks, reminders=reminders
    )
    now = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)

    with transaction_scope(session_factory) as db:
        u1 = profiles.get_or_create_user(db, external_id="opt-u1")
        u2 = profiles.get_or_create_user(db, external_id="opt-u2")
        ses = memory.get_or_create_session(db, user_id=u1.id, channel="api")
        for i in range(15):
            memory.append_message(
                db,
                session_id=ses.id,
                user_id=u1.id,
                role="user" if i % 2 == 0 else "assistant",
                content=f"Turn {i}",
            )
        memory.save_summary(db, session_id=ses.id, user_id=u1.id, summary_text="Earlier chat summary.")
        memory.save_memory(
            db,
            user_id=u1.id,
            category="project",
            key="bpc",
            content="Working on BPC payment integration",
            importance=5,
            project="BPC",
        )
        memory.save_memory(
            db,
            user_id=u2.id,
            category="fact",
            key="other",
            content="Other user secret BPC note",
            importance=5,
        )
        tasks.create_task(db, user_id=u1.id, title="Today BPC task", due_date="2026-12-25", project="BPC")
        tasks.create_task(db, user_id=u1.id, title="Overdue task", due_date="2026-12-20", project="OPS")
        reminders.create_reminder(
            db, user_id=u1.id, title="Standup reminder", remind_at=now + timedelta(hours=2)
        )
        u1_id, ses_id = u1.id, ses.id

    executed_sql: list[str] = []

    @event.listens_for(db_engine, "before_cursor_execute")
    def _capture(_conn, _cursor, statement, _params, _ctx, _many) -> None:
        executed_sql.append(statement)

    try:
        # 1. GENERAL_CHAT fetches profile + recent messages (<=10) + summary (<=1); skips tasks/reminders/memories
        executed_sql.clear()
        with transaction_scope(session_factory) as db:
            ctx_chat = retriever.retrieve(
                db,
                user_id=u1_id,
                intent=IntentType.GENERAL_CHAT,
                query_text="Hello",
                session_id=ses_id,
                now_utc=now,
            )
        assert len(ctx_chat.recent_messages) == 10
        assert ctx_chat.conversation_summary == "Earlier chat summary."
        assert ctx_chat.active_tasks == ()
        assert ctx_chat.reminders == ()
        assert ctx_chat.memories == ()
        assert not any("SELECT *" in s.upper() for s in executed_sql)
        assert not any("FROM tasks" in s for s in executed_sql)
        assert not any("FROM reminders" in s for s in executed_sql)

        # 2. DAILY_PLANNING reuses cached profile (0 profile SQL!) and fetches today + overdue + reminders only
        executed_sql.clear()
        with transaction_scope(session_factory) as db:
            ctx_plan = retriever.retrieve(
                db,
                user_id=u1_id,
                intent=IntentType.DAILY_PLANNING,
                query_text="Plan my day",
                session_id=ses_id,
                now_utc=now,
            )
        assert len(ctx_plan.today_tasks) == 1
        assert len(ctx_plan.overdue_tasks) == 1
        assert len(ctx_plan.reminders) == 1
        assert ctx_plan.memories == ()
        assert cache.hits >= 1
        assert not any("FROM user_profiles" in s for s in executed_sql)
        assert not any("FROM memories" in s for s in executed_sql)

        # 3. Build LLM messages enforces single system prompt & chronological order
        llm_msgs = retriever.build_llm_messages(ctx_chat, "Next question")
        assert sum(1 for m in llm_msgs if m.role == "system") == 1
        assert llm_msgs[-1].content == "Next question"
    finally:
        event.remove(db_engine, "before_cursor_execute", _capture)


def test_memory_ranking_exclusions_and_cache_invalidation(session_factory) -> None:
    cache = ScopedTTLCache[ProfileSnapshot](ttl_seconds=60.0)
    profiles = ProfileService(cache=cache)
    memory = MemoryService(cache=cache)
    now = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)

    with transaction_scope(session_factory) as db:
        u1 = profiles.get_or_create_user(db, external_id="rank-u1")
        u2 = profiles.get_or_create_user(db, external_id="rank-u2")

        # Populate profile cache
        snap1 = profiles.get_profile_snapshot(db, u1.id)
        assert snap1.preferred_language == "en"
        # Update invalidates cache immediately
        profiles.update_profile(db, u1.id, preferred_language="km")
        snap2 = profiles.get_profile_snapshot(db, u1.id)
        assert snap2.preferred_language == "km"

        # Add valid, expired, unconfirmed, sensitive, deleted, and other-user memories
        memory.save_memory(
            db,
            user_id=u1.id,
            category="project",
            key="bpc_gateway",
            content="BPC payment gateway uses ISO 8583",
            importance=5,
            project="BPC",
            is_confirmed=True,
        )
        memory.save_memory(
            db,
            user_id=u1.id,
            category="preference",
            key="concise",
            content="Prefers concise bullet summaries",
            importance=3,
        )
        memory.save_memory(
            db,
            user_id=u1.id,
            category="fact",
            key="expired",
            content="Expired BPC temp note",
            expires_at=now - timedelta(hours=1),
        )
        memory.save_memory(
            db,
            user_id=u1.id,
            category="fact",
            key="unconfirmed",
            content="Unconfirmed BPC rumor",
            is_confirmed=False,
        )
        memory.save_memory(
            db,
            user_id=u1.id,
            category="fact",
            key="sensitive",
            content="Sensitive BPC credential hint",
            is_sensitive=True,
        )
        memory.save_memory(
            db,
            user_id=u2.id,
            category="project",
            key="other_bpc",
            content="User2 BPC private data",
        )

        ranked = memory.retrieve_relevant_memories(
            db,
            user_id=u1.id,
            query_text="Tell me about BPC payment gateway",
            project="BPC",
            limit=5,
            now_utc=now,
        )
        contents = [m.content for m in ranked]
        assert contents[0] == "BPC payment gateway uses ISO 8583"
        assert not any("Expired" in c for c in contents)
        assert not any("Unconfirmed" in c for c in contents)
        assert not any("Sensitive" in c for c in contents)
        assert not any("User2" in c for c in contents)


def test_reminder_dispatch_eliminates_n_plus_1(db_engine, session_factory) -> None:
    profiles = ProfileService()
    reminders = ReminderService()
    now = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)

    with transaction_scope(session_factory) as db:
        u1 = profiles.get_or_create_user(db, external_id="n1-u1")
        for i in range(30):
            reminders.create_reminder(
                db, user_id=u1.id, title=f"Batch reminder {i}", remind_at=now - timedelta(minutes=1)
            )

    queries: list[str] = []

    @event.listens_for(db_engine, "before_cursor_execute")
    def _count(_conn, _cursor, statement, _params, _ctx, _many) -> None:
        queries.append(statement)

    try:
        with transaction_scope(session_factory) as db:
            stats = reminders.dispatch_due_reminders(
                db, sender=lambda _u, _r, _t: True, now_utc=now
            )
        assert stats["sent"] == 30
        # Eliminated N+1: 3 SELECTs (reminders + profiles IN + deliveries IN) + batched INSERT/UPDATE
        select_queries = [q for q in queries if q.lstrip().upper().startswith("SELECT")]
        assert len(select_queries) == 3, f"Expected 3 SELECTs, got {len(select_queries)}"
    finally:
        event.remove(db_engine, "before_cursor_execute", _count)


def test_cursor_pagination_and_daily_planning_orchestrator(
    test_settings, db_engine, session_factory, fake_telegram
) -> None:
    app = create_app(
        test_settings,
        engine=db_engine,
        telegram_transport=fake_telegram,
        initialize_schema=False,
    )
    client = TestClient(app)
    headers = {"X-User-Id": "pag-user"}

    for i in range(5):
        resp = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"title": f"Paginated task {i}", "due_date": "2026-12-25"},
        )
        assert resp.status_code == 201

    seen_ids: list[str] = []
    cursor: str | None = None
    while True:
        params = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        page = client.get("/api/v1/tasks/paginated", headers=headers, params=params).json()
        seen_ids.extend(item["id"] for item in page["items"])
        if not page["has_more"]:
            break
        cursor = page["next_cursor"]

    assert len(seen_ids) == 5
    assert len(set(seen_ids)) == 5

    # Daily planning intent through orchestrator
    orch = MittOrchestrator(test_settings)
    with transaction_scope(session_factory) as db:
        u = orch.profiles.get_or_create_user(db, external_id="pag-user")
        plan_res = orch.handle_message(
            db,
            user_id=u.id,
            text="Plan my day",
            now_utc=datetime(2026, 12, 25, 2, 0, tzinfo=UTC),
        )
        assert plan_res.intent == IntentType.DAILY_PLANNING
        assert "Today's tasks:" in plan_res.reply_text

    metrics = sync_pool_metrics(db_engine)
    assert "pool_class" in metrics


def test_async_engine_config_and_pool_metrics() -> None:
    from mitt_ai.db.async_session import (
        build_async_engine,
        build_async_session_factory,
        pool_metrics,
    )

    engine = build_async_engine(
        "postgresql+psycopg://mitt:mitt@127.0.0.1:5432/mitt_ai",
        pool_size=5,
        max_overflow=10,
    )
    sf = build_async_session_factory(engine)
    assert sf is not None
    metrics = pool_metrics(engine)
    assert metrics["pool_class"] == "AsyncAdaptedQueuePool"
    assert metrics["size"] == 5

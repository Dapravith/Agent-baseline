from __future__ import annotations

import asyncio
import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import inspect, select, text

from alembic import command
from mitt_ai.core.errors import ConflictError
from mitt_ai.db.async_session import (
    async_transaction_scope,
    build_async_engine,
    build_async_session_factory,
    check_async_db_health,
    pool_metrics,
)
from mitt_ai.db.models import User
from mitt_ai.db.session import (
    build_engine,
    build_session_factory,
    check_db_health,
    transaction_scope,
)
from mitt_ai.services.memory_service import MemoryService
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.reminder_service import ReminderService
from mitt_ai.services.task_service import TaskService

POSTGRES_URL = os.environ.get("MITT_TEST_POSTGRES_URL", "").strip()
REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not POSTGRES_URL,
    reason="MITT_TEST_POSTGRES_URL is not set; skipping live PostgreSQL 16 integration tests.",
)


def _normalize_pg_url(url: str) -> str:
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url.removeprefix("postgres://")
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


def _alembic_config(pg_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", pg_url)
    return cfg


@pytest.fixture(scope="module")
def pg_url() -> str:
    return _normalize_pg_url(POSTGRES_URL)


@pytest.fixture(scope="module")
def pg_engine(pg_url: str):
    previous = os.environ.get("MITT_DATABASE_URL")
    os.environ["MITT_DATABASE_URL"] = pg_url
    try:
        cfg = _alembic_config(pg_url)
        command.upgrade(cfg, "head")
    finally:
        if previous is None:
            os.environ.pop("MITT_DATABASE_URL", None)
        else:
            os.environ["MITT_DATABASE_URL"] = previous

    engine = build_engine(pg_url, pool_size=5, max_overflow=5)
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def pg_session_factory(pg_engine):
    return build_session_factory(pg_engine)


def test_alembic_upgrade_downgrade_upgrade_cycle(pg_url: str) -> None:
    previous = os.environ.get("MITT_DATABASE_URL")
    os.environ["MITT_DATABASE_URL"] = pg_url
    cfg = _alembic_config(pg_url)
    try:
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "base")
        command.upgrade(cfg, "head")
    finally:
        if previous is None:
            os.environ.pop("MITT_DATABASE_URL", None)
        else:
            os.environ["MITT_DATABASE_URL"] = previous

    engine = build_engine(pg_url, pool_size=2, max_overflow=2)
    try:
        assert check_db_health(engine) is True
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        expected_tables = {
            "users",
            "user_profiles",
            "conversation_sessions",
            "conversation_messages",
            "conversation_summaries",
            "memories",
            "tasks",
            "pending_confirmations",
            "reminders",
            "notification_deliveries",
            "processed_updates",
            "audit_events",
            "spend_ledger",
            "alembic_version",
        }
        assert expected_tables.issubset(tables)

        with engine.connect() as conn:
            version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert version == "0002_query_context_opt"
    finally:
        engine.dispose()


def test_composite_indexes_used_in_explain(pg_engine, pg_session_factory) -> None:
    profiles = ProfileService()
    tasks = TaskService()
    memories = MemoryService()
    reminders = ReminderService()
    now = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)
    ext_id = f"pg-explain-{uuid.uuid4().hex[:10]}"

    with transaction_scope(pg_session_factory) as db:
        user = profiles.get_or_create_user(db, external_id=ext_id)
        session = memories.get_or_create_session(db, user_id=user.id, channel="api")
        for i in range(40):
            tasks.create_task(
                db,
                user_id=user.id,
                title=f"Explain task {i}",
                due_date=f"2026-12-{(i % 28) + 1:02d}",
                project="BPC" if i % 2 == 0 else "OPS",
            )
            memories.append_message(
                db,
                session_id=session.id,
                user_id=user.id,
                role="user" if i % 2 == 0 else "assistant",
                content=f"Explain message {i}",
            )
            memories.save_memory(
                db,
                user_id=user.id,
                category="project",
                key=f"k-{i}",
                content=f"Memory item {i} for BPC",
                importance=(i % 5) + 1,
                project="BPC",
            )
            reminders.create_reminder(
                db,
                user_id=user.id,
                title=f"Explain reminder {i}",
                remind_at=now + timedelta(minutes=i - 20),
            )
        user_id, session_id = user.id, session.id

    try:
        with pg_engine.begin() as conn:
            conn.execute(text("ANALYZE tasks, memories, reminders, conversation_messages"))
            # Force planner to prefer indexes even on modest test table sizes.
            conn.execute(text("SET LOCAL enable_seqscan = off"))

            cases = [
                (
                    "ix_tasks_user_status_project_due",
                    text(
                        "EXPLAIN SELECT id, title, due_date FROM tasks "
                        "WHERE user_id = :uid AND status = 'pending' AND project = 'BPC' "
                        "ORDER BY due_date LIMIT 10"
                    ),
                    {"uid": user_id},
                ),
                (
                    "ix_tasks_user_cursor",
                    text(
                        "EXPLAIN SELECT id, created_at FROM tasks "
                        "WHERE user_id = :uid ORDER BY created_at, id LIMIT 10"
                    ),
                    {"uid": user_id},
                ),
                (
                    "ix_memories_user_active_confirmed_imp",
                    text(
                        "EXPLAIN SELECT id, content FROM memories "
                        "WHERE user_id = :uid AND is_deleted = false AND is_confirmed = true "
                        "ORDER BY importance DESC, updated_at DESC LIMIT 5"
                    ),
                    {"uid": user_id},
                ),
                (
                    "ix_reminders_status_due_retry",
                    text(
                        "EXPLAIN SELECT id, remind_at_utc FROM reminders "
                        "WHERE status = 'scheduled' AND remind_at_utc <= :now LIMIT 10"
                    ),
                    {"now": now},
                ),
                (
                    "ix_conv_msg_user_session_active_created",
                    text(
                        "EXPLAIN SELECT id, content FROM conversation_messages "
                        "WHERE user_id = :uid AND session_id = :sid AND is_deleted = false "
                        "ORDER BY created_at DESC LIMIT 10"
                    ),
                    {"uid": user_id, "sid": session_id},
                ),
            ]

            for index_name, stmt, params in cases:
                plan = "\n".join(row[0] for row in conn.execute(stmt, params).fetchall())
                assert index_name in plan, f"Expected index {index_name} in plan:\n{plan}"
    finally:
        with pg_engine.begin() as conn:
            conn.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": user_id})


def test_async_engine_health_pool_and_rollback(pg_url: str) -> None:
    ext_id = f"pg-async-{uuid.uuid4().hex[:10]}"

    async def _run() -> None:
        engine = build_async_engine(pg_url, pool_size=4, max_overflow=4)
        session_factory = build_async_session_factory(engine)
        try:
            assert await check_async_db_health(engine) is True

            metrics = pool_metrics(engine)
            assert metrics["pool_class"] == "AsyncAdaptedQueuePool"
            assert metrics["size"] == 4

            user_id = f"u-{uuid.uuid4().hex[:12]}"
            async with async_transaction_scope(session_factory) as session:
                session.add(User(id=user_id, external_id=ext_id))

            async with async_transaction_scope(session_factory) as session:
                fetched = (
                    await session.execute(select(User).where(User.external_id == ext_id))
                ).scalar_one()
                assert fetched.id == user_id

            rollback_ext_id = f"pg-async-rb-{uuid.uuid4().hex[:10]}"
            with pytest.raises(RuntimeError, match="async rollback"):
                async with async_transaction_scope(session_factory) as session:
                    session.add(User(id=f"u-{uuid.uuid4().hex[:12]}", external_id=rollback_ext_id))
                    raise RuntimeError("async rollback")

            async with async_transaction_scope(session_factory) as session:
                rolled_back = (
                    await session.execute(select(User).where(User.external_id == rollback_ext_id))
                ).scalar_one_or_none()
                assert rolled_back is None
                await session.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": user_id})
        finally:
            await engine.dispose()

    asyncio.run(_run())


def test_full_crud_and_transaction_rollback(pg_engine, pg_session_factory) -> None:
    profiles = ProfileService()
    tasks = TaskService()
    memories = MemoryService()
    reminders = ReminderService()
    ext_id = f"pg-crud-{uuid.uuid4().hex[:10]}"
    now = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)

    with transaction_scope(pg_session_factory) as db:
        user = profiles.get_or_create_user(db, external_id=ext_id, display_name="Sokha")
        user_id = user.id

    try:
        with transaction_scope(pg_session_factory) as db:
            profile = profiles.update_profile(
                db,
                user_id,
                display_name="Sokha Chan",
                preferred_language="km",
                timezone_name="Asia/Phnom_Penh",
            )
            assert profile.display_name == "Sokha Chan"
            assert profile.preferred_language == "km"

            task = tasks.create_task(
                db,
                user_id=user_id,
                title="Deploy PG16 integration suite",
                due_date="2026-12-26",
                project="INFRA",
                priority="high",
            )
            updated_task = tasks.update_task(
                db,
                user_id=user_id,
                task_id=task.id,
                expected_version=1,
                title="Deploy PG16 integration suite v2",
            )
            assert updated_task.version == 2
            with pytest.raises(ConflictError):
                tasks.update_task(
                    db,
                    user_id=user_id,
                    task_id=task.id,
                    expected_version=1,
                    title="Stale update",
                )
            completed = tasks.complete_task(db, user_id=user_id, task_id=task.id)
            assert completed.status == "completed"

            mem = memories.save_memory(
                db,
                user_id=user_id,
                category="project",
                key="pg16",
                content="Runs integration tests on PostgreSQL 16",
                importance=4,
                project="INFRA",
            )
            corrected = memories.correct_memory(
                db,
                user_id=user_id,
                memory_id=mem.id,
                new_content="Runs full CI integration tests on PostgreSQL 16",
            )
            assert "full CI" in corrected.content
            assert len(memories.list_memories(db, user_id=user_id, query="PostgreSQL 16")) == 1
            assert memories.delete_memory(db, user_id=user_id, query="PostgreSQL 16") == 1
            assert memories.list_memories(db, user_id=user_id) == []

            rem = reminders.create_reminder(
                db,
                user_id=user_id,
                title="Check PG16 CI pipeline",
                remind_at=now + timedelta(hours=1),
            )
            assert rem.status == "scheduled"

        with pytest.raises(RuntimeError, match="simulated pg crash"):
            with transaction_scope(pg_session_factory) as db:
                tasks.create_task(
                    db,
                    user_id=user_id,
                    title="Must be rolled back on PostgreSQL",
                    due_date="2026-12-27",
                )
                raise RuntimeError("simulated pg crash")

        with transaction_scope(pg_session_factory) as db:
            titles = [t.title for t in tasks.list_tasks(db, user_id=user_id)]
            assert "Deploy PG16 integration suite v2" in titles
            assert "Must be rolled back on PostgreSQL" not in titles
    finally:
        with pg_engine.begin() as conn:
            conn.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": user_id})

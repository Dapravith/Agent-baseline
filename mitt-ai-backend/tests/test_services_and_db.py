from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from unified_llm import Usage

from mitt_ai.agent.emotion import assess_emotion
from mitt_ai.agent.tools import AgentToolRegistry, ToolDefinitionEntry
from mitt_ai.core.errors import (
    BudgetExceededError,
    ConfirmationError,
    ConflictError,
    UnauthorizedError,
    ValidationDomainError,
)
from mitt_ai.db.session import transaction_scope
from mitt_ai.services.audit_service import AuditService
from mitt_ai.services.memory_service import MemoryService
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.task_service import TaskService, extract_task_from_text


def test_profile_crud_and_validation(session_factory) -> None:
    profiles = ProfileService()
    with transaction_scope(session_factory) as db:
        user = profiles.get_or_create_user(db, external_id="u-prof", display_name="Dara")
        p = profiles.update_profile(
            db,
            user.id,
            display_name="Dara Sok",
            preferred_language="km",
            timezone_name="Asia/Phnom_Penh",
            quiet_hours_start="23:00",
            quiet_hours_end="06:30",
            memory_consent=False,
        )
        assert p.display_name == "Dara Sok"
        assert p.preferred_language == "km"
        assert p.memory_consent is False

        with pytest.raises(ValidationDomainError):
            profiles.update_profile(db, user.id, preferred_language="fr")
        with pytest.raises(ValidationDomainError):
            profiles.update_profile(db, user.id, timezone_name="Invalid/Zone")
        with pytest.raises(ValidationDomainError):
            profiles.update_profile(db, user.id, quiet_hours_start="25:99")


def test_memory_consent_dedup_correction_deletion_and_no_emotion_category(session_factory) -> None:
    profiles = ProfileService()
    mem = MemoryService()
    with transaction_scope(session_factory) as db:
        user = profiles.get_or_create_user(db, external_id="u-mem")

        # Emotion category is structurally rejected.
        with pytest.raises(ValidationDomainError):
            mem.save_memory(db, user_id=user.id, category="emotion", key="mood", content="tired")

        # Deduplication returns same row.
        m1 = mem.save_memory(
            db, user_id=user.id, category="project", key="bpc", content="Works on BPC payments"
        )
        m2 = mem.save_memory(
            db, user_id=user.id, category="project", key="bpc", content="  works on bpc payments "
        )
        assert m1.id == m2.id

        # Correction & query retrieval.
        updated = mem.correct_memory(
            db, user_id=user.id, memory_id=m1.id, new_content="Leads BPC payment integration"
        )
        assert "Leads BPC" in updated.content
        found = mem.list_memories(db, user_id=user.id, query="BPC")
        assert len(found) == 1

        # Consent disabled blocks new writes.
        profiles.update_profile(db, user.id, memory_consent=False)
        with pytest.raises(ValidationDomainError):
            mem.save_memory(db, user_id=user.id, category="fact", key="k", content="blocked")

        # Deletion removes item.
        removed = mem.delete_memory(db, user_id=user.id, query="BPC")
        assert removed == 1
        assert mem.list_memories(db, user_id=user.id) == []


def test_emotional_awareness_khmer_and_english_modes() -> None:
    tired_en = assess_emotion("I'm tired and just want to talk.")
    assert tired_en.cue == "tired"
    assert tired_en.mode == "listening"
    assert "tired" in tired_en.acknowledgement.lower()

    advice_en = assess_emotion("I'm stressed, what should I do about this deadline?")
    assert advice_en.cue == "stressed"
    assert advice_en.mode == "advice"

    tired_km = assess_emotion("ថ្ងៃនេះខ្ញុំហត់ណាស់")
    assert tired_km.cue == "tired"
    assert tired_km.language == "km"
    assert "ហត់" in tired_km.acknowledgement


def test_task_extraction_confirmation_dedup_concurrency_and_rollback(session_factory) -> None:
    profiles = ProfileService()
    tasks = TaskService()
    now_utc = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)  # 09:00 Asia/Phnom_Penh

    draft = extract_task_from_text(
        "I'm tired. Tomorrow I need to review BPC payment integration.",
        now_utc=now_utc,
        timezone_name="Asia/Phnom_Penh",
    )
    assert draft is not None
    assert draft.title == "Review BPC payment integration"
    assert draft.due_date == "2026-12-26"
    assert draft.due_time is None
    assert draft.priority is None

    # Khmer extraction with explicit date.
    km_draft = extract_task_from_text(
        "ថ្ងៃស្អែក ខ្ញុំត្រូវពិនិត្យ BPC payment",
        now_utc=now_utc,
        timezone_name="Asia/Phnom_Penh",
    )
    assert km_draft is not None
    assert km_draft.due_date == "2026-12-26"

    with transaction_scope(session_factory) as db:
        u1 = profiles.get_or_create_user(db, external_id="u-task-1")
        u2 = profiles.get_or_create_user(db, external_id="u-task-2")
        conf = tasks.create_confirmation(
            db,
            user_id=u1.id,
            action_type="create_task",
            payload=draft.to_payload(),
            ttl_seconds=60,
            now_utc=now_utc,
        )

        # Cross-user confirmation rejected.
        with pytest.raises(UnauthorizedError):
            tasks.confirm_task_creation(
                db,
                user_id=u2.id,
                confirmation_id=conf.id,
                idempotency_key="idem-1",
                now_utc=now_utc,
            )

        # Valid confirmation + idempotent replay.
        t1 = tasks.confirm_task_creation(
            db,
            user_id=u1.id,
            confirmation_id=conf.id,
            idempotency_key="idem-1",
            now_utc=now_utc,
        )
        t2 = tasks.confirm_task_creation(
            db,
            user_id=u1.id,
            confirmation_id=conf.id,
            idempotency_key="idem-1",
            now_utc=now_utc,
        )
        assert t1.id == t2.id

        # Duplicate active task rejected.
        with pytest.raises(ConflictError):
            tasks.create_task(
                db,
                user_id=u1.id,
                title="review bpc payment integration",
                due_date="2026-12-26",
            )

        # Optimistic concurrency version check.
        updated = tasks.update_task(
            db, user_id=u1.id, task_id=t1.id, expected_version=1, priority="high", project="BPC"
        )
        assert updated.version == 2
        with pytest.raises(ConflictError):
            tasks.update_task(db, user_id=u1.id, task_id=t1.id, expected_version=1, title="Stale")

        # Overdue detection & completion.
        overdue = tasks.list_tasks(db, user_id=u1.id, overdue_before="2026-12-27")
        assert len(overdue) == 1
        done = tasks.complete_task(db, user_id=u1.id, task_id=t1.id)
        assert done.status == "completed"

        # Expired confirmation rejected.
        conf_exp = tasks.create_confirmation(
            db,
            user_id=u1.id,
            action_type="create_task",
            payload={"title": "Late task", "due_date": None},
            ttl_seconds=10,
            now_utc=now_utc,
        )
        with pytest.raises(ConfirmationError):
            tasks.confirm_task_creation(
                db,
                user_id=u1.id,
                confirmation_id=conf_exp.id,
                idempotency_key="idem-exp",
                now_utc=now_utc + timedelta(seconds=30),
            )

    # Transaction rollback verification.
    with pytest.raises(RuntimeError):
        with transaction_scope(session_factory) as db:
            u1 = profiles.get_or_create_user(db, external_id="u-task-1")
            tasks.create_task(db, user_id=u1.id, title="Should rollback")
            raise RuntimeError("Simulated crash")

    with transaction_scope(session_factory) as db:
        u1 = profiles.get_or_create_user(db, external_id="u-task-1")
        titles = [t.title for t in tasks.list_tasks(db, user_id=u1.id)]
        assert "Should rollback" not in titles


def test_tool_registry_and_spend_budget_guard(session_factory) -> None:
    registry = AgentToolRegistry()
    registry.register(
        ToolDefinitionEntry(
            name="create_task",
            description="Create task",
            read_only=False,
            requires_confirmation=True,
            required_keys=frozenset({"title"}),
            optional_keys=frozenset({"due_date"}),
            handler=lambda **kw: kw,
        )
    )
    with pytest.raises(UnauthorizedError):
        registry.validate_and_authorize(
            "create_task", {"title": "Test"}, allowed_tools=frozenset({"create_task"}), confirmed=False
        )
    with pytest.raises(ValidationDomainError):
        registry.validate_and_authorize(
            "create_task",
            {"title": "Test", "extra": 1},
            allowed_tools=frozenset({"create_task"}),
            confirmed=True,
        )

    audit = AuditService()
    profiles = ProfileService()
    with transaction_scope(session_factory) as db:
        u = profiles.get_or_create_user(db, external_id="u-spend")
        audit.record_usage(
            db,
            user_id=u.id,
            provider="openrouter",
            model="openai/gpt-4o-mini",
            request_id="req-1",
            usage=Usage(input_tokens=100, output_tokens=50, total_tokens=150),
            estimated_cost_usd=0.95,
        )
        with pytest.raises(BudgetExceededError):
            audit.check_spend_budget(
                db, user_id=u.id, max_daily_spend_usd=1.0, estimated_next_cost_usd=0.10
            )

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from unified_llm import (
    ProviderCapabilities,
    ProviderRequest,
    ProviderResponse,
    Usage,
)

from mitt_ai.agent.orchestrator import MittOrchestrator
from mitt_ai.agent.state import IntentType
from mitt_ai.core.errors import ValidationDomainError
from mitt_ai.db.session import transaction_scope
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.task_service import extract_task_from_text
from mitt_ai.telegram.bot import TelegramBotService


class StubChatProvider:
    provider_name = "stub-llm"
    capabilities = ProviderCapabilities(supports_tools=False)

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        return ProviderResponse(
            provider=self.provider_name,
            model=request.model,
            finish_reason="stop",
            request_id="stub-req-1",
            usage=Usage(input_tokens=30, output_tokens=15, total_tokens=45),
            text="Here is a calm, grounded response from MITT AI.",
        )


def test_orchestrator_paths_khmer_advice_forget_reminder_and_live_provider(
    test_settings, session_factory
) -> None:
    profiles = ProfileService()
    orch = MittOrchestrator(test_settings)
    now_utc = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)

    with transaction_scope(session_factory) as db:
        u = profiles.get_or_create_user(db, external_id="u-orch")

        # Empty & oversized input rejected
        with pytest.raises(ValidationDomainError):
            orch.handle_message(db, user_id=u.id, text="   ")
        with pytest.raises(ValidationDomainError):
            orch.handle_message(db, user_id=u.id, text="x" * (test_settings.max_input_chars + 1))

        # List tasks when empty
        empty_list = orch.handle_message(db, user_id=u.id, text="Show my tasks", now_utc=now_utc)
        assert empty_list.intent == IntentType.LIST_TASKS

        # Advice request
        adv = orch.handle_message(
            db, user_id=u.id, text="I'm stressed, what should I do?", now_utc=now_utc
        )
        assert adv.intent == IntentType.ADVICE_REQUEST

        # Reminder at explicit HH:MM
        rem = orch.handle_message(
            db, user_id=u.id, text="Remind me at 14:30 to call the bank", now_utc=now_utc
        )
        assert rem.intent == IntentType.CREATE_REMINDER

        # General chat in Khmer & English
        km = orch.handle_message(db, user_id=u.id, text="សួស្តី", now_utc=now_utc)
        assert km.intent == IntentType.GENERAL_CHAT
        assert "MITT AI" in km.reply_text

        en = orch.handle_message(db, user_id=u.id, text="Hello there", now_utc=now_utc)
        assert en.intent == IntentType.GENERAL_CHAT

        # Forget memory via natural language
        orch.handle_message(db, user_id=u.id, text="Remember that I prefer morning meetings")
        fgt = orch.handle_message(db, user_id=u.id, text="forget morning")
        assert fgt.intent == IntentType.FORGET_MEMORY

        # With injected LLM provider + spend ledger recording
        orch_llm = MittOrchestrator(test_settings, provider=StubChatProvider())
        llm_res = orch_llm.handle_message(db, user_id=u.id, text="How is my day looking?", now_utc=now_utc)
        assert "grounded response" in llm_res.reply_text
        assert orch_llm.audit.daily_spend_usd(db, user_id=u.id, now_utc=now_utc) > 0


def test_task_extraction_explicit_time_priority_and_project() -> None:
    now_utc = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)
    draft = extract_task_from_text(
        "Today I need to deploy gateway at 16:30 high priority #BPC",
        now_utc=now_utc,
        timezone_name="Asia/Phnom_Penh",
    )
    assert draft is not None
    assert draft.due_date == "2026-12-25"
    assert draft.due_time == "16:30"
    assert draft.priority == "high"
    assert draft.project == "BPC"


def test_telegram_cancel_snooze_and_settings_branches(
    test_settings, session_factory, fake_telegram
) -> None:
    orch = MittOrchestrator(test_settings)
    bot = TelegramBotService(test_settings, transport=fake_telegram, orchestrator=orch)
    now_utc = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)

    with transaction_scope(session_factory) as db:
        r_draft = bot.handle_update(
            db,
            {
                "update_id": 200,
                "message": {
                    "from": {"id": 1001, "first_name": "Pravith"},
                    "chat": {"id": 1001},
                    "text": "Tomorrow I need to audit logs",
                },
            },
            now_utc=now_utc,
        )
        conf_id = r_draft["confirmation_id"]
        r_cancel = bot.handle_update(
            db,
            {
                "update_id": 201,
                "callback_query": {
                    "id": "cb-cancel",
                    "from": {"id": 1001},
                    "message": {"chat": {"id": 1001}},
                    "data": f"cancel:{conf_id}",
                },
            },
            now_utc=now_utc,
        )
        assert r_cancel["status"] == "callback_cancelled"

        # Settings commands
        for uid, cmd in [
            (202, "/settings timezone=Asia/Phnom_Penh"),
            (203, "/settings quiet_hours=22:30-06:30"),
            (204, "/settings memory_consent=false"),
            (205, "/settings bad=val"),
            (206, "/unknowncmd"),
            (207, "/done missing-id"),
        ]:
            res = bot.handle_update(
                db,
                {
                    "update_id": uid,
                    "message": {"from": {"id": 1001}, "chat": {"id": 1001}, "text": cmd},
                },
                now_utc=now_utc,
            )
            assert res["status"] == "command_handled"

        # Create reminder then snooze via inline callback
        rem_msg = bot.handle_update(
            db,
            {
                "update_id": 208,
                "message": {
                    "from": {"id": 1001},
                    "chat": {"id": 1001},
                    "text": "Remind me in 10 minutes to stretch",
                },
            },
            now_utc=now_utc,
        )
        assert rem_msg["intent"] == "create_reminder"
        user = orch.profiles.get_or_create_user(db, external_id="tg:1001", telegram_user_id=1001)
        rem_id = orch.reminders.list_reminders(db, user_id=user.id)[0].id
        snooze_res = bot.handle_update(
            db,
            {
                "update_id": 209,
                "callback_query": {
                    "id": "cb-snz",
                    "from": {"id": 1001},
                    "message": {"chat": {"id": 1001}},
                    "data": f"snooze:{rem_id}:15",
                },
            },
            now_utc=now_utc,
        )
        assert snooze_res["status"] == "callback_snoozed"


def test_orchestrator_runtime_provider_switching(test_settings) -> None:
    from mitt_ai.core.config import Settings

    for name, extra in [
        ("openai", {"openai_api_key": "sk-oa-test", "openai_model": "gpt-4o-mini"}),
        ("anthropic", {"anthropic_api_key": "sk-ant-test", "anthropic_model": "claude-3-5-haiku-latest"}),
        ("gemini", {"gemini_api_key": "gm-test", "gemini_model": "gemini-2.5-flash"}),
        ("openrouter", {"openrouter_api_key": "sk-or-test", "openrouter_model": "openai/gpt-4o-mini"}),
    ]:
        cfg = Settings(
            database_url=test_settings.database_url,
            live_llm_enabled=True,
            llm_provider=name,
            **extra,
        )
        orch = MittOrchestrator(cfg)
        provider = orch._get_provider()
        assert provider.provider_name == name

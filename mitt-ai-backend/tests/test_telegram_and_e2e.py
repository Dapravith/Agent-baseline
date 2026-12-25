from __future__ import annotations

from datetime import UTC, datetime

import pytest

from mitt_ai.agent.orchestrator import MittOrchestrator
from mitt_ai.core.errors import UnauthorizedError
from mitt_ai.db.session import transaction_scope
from mitt_ai.telegram.bot import TelegramBotService


def test_mandatory_telegram_e2e_flow_and_all_commands(
    test_settings, session_factory, fake_telegram
) -> None:
    orchestrator = MittOrchestrator(test_settings)
    bot = TelegramBotService(test_settings, transport=fake_telegram, orchestrator=orchestrator)
    now_utc = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)  # 09:00 Asia/Phnom_Penh

    # 1. Unauthorized Telegram user rejected.
    with pytest.raises(UnauthorizedError):
        with transaction_scope(session_factory) as db:
            bot.handle_update(
                db,
                {
                    "update_id": 1,
                    "message": {
                        "from": {"id": 9999, "first_name": "Intruder"},
                        "chat": {"id": 9999},
                        "text": "/start",
                    },
                },
                now_utc=now_utc,
            )

    def send_msg(update_id: int, text: str) -> dict:
        with transaction_scope(session_factory) as db:
            return bot.handle_update(
                db,
                {
                    "update_id": update_id,
                    "message": {
                        "from": {"id": 1001, "first_name": "Pravith"},
                        "chat": {"id": 1001},
                        "text": text,
                    },
                },
                now_utc=now_utc,
            )

    # 2. /start, /help, /profile, /settings
    assert "Welcome to MITT AI" in send_msg(10, "/start")["reply"]
    assert "/tomorrow" in send_msg(11, "/help")["reply"]
    assert "Asia/Phnom_Penh" in send_msg(12, "/profile")["reply"]
    assert "Updated preferred language" in send_msg(13, "/settings language=mixed")["reply"]

    # 3. Duplicate update_id is deduplicated cleanly.
    dup = send_msg(10, "/start")
    assert dup["status"] == "duplicate"

    # 4. Natural-language emotional + task message -> draft + inline confirmation buttons.
    draft_res = send_msg(
        14, "I'm tired. Tomorrow I need to review BPC payment integration."
    )
    assert draft_res["intent"] == "create_task"
    conf_id = draft_res["confirmation_id"]
    assert conf_id is not None
    assert "2026-12-26" in draft_res["reply"]
    assert len(fake_telegram.sent[-1].buttons) == 2

    # 5. Interactive confirmation callback -> commits task in DB transaction & notifies user.
    with transaction_scope(session_factory) as db:
        cb_res = bot.handle_update(
            db,
            {
                "update_id": 15,
                "callback_query": {
                    "id": "cb-1",
                    "from": {"id": 1001},
                    "message": {"chat": {"id": 1001}},
                    "data": f"confirm:{conf_id}",
                },
            },
            now_utc=now_utc,
        )
    assert cb_res["status"] == "callback_confirmed"
    assert "Saved task" in cb_res["reply"]

    # 6. Verify /tasks, /tomorrow, /today, /done
    tasks_reply = send_msg(16, "/tasks")["reply"]
    assert "Review BPC payment integration" in tasks_reply
    tmrw_reply = send_msg(17, "/tomorrow")["reply"]
    assert "Review BPC payment integration" in tmrw_reply
    assert "No tasks due today" in send_msg(18, "/today")["reply"]

    # Extract task id and complete via /done
    task_id = tasks_reply.split("[")[1].split("]")[0]
    assert "Completed task" in send_msg(19, f"/done {task_id}")["reply"]

    # 7. Reminder creation via natural language + /reminders
    rem_res = send_msg(20, "Remind me in 30 minutes to check deployment")
    assert rem_res["intent"] == "create_reminder"
    assert "check deployment" in send_msg(21, "/reminders")["reply"]

    # 8. Memory save, /memory, /forget
    mem_res = send_msg(22, "Remember that I work on the BPC payment gateway project.")
    assert mem_res["intent"] == "save_memory"
    assert "BPC payment gateway" in send_msg(23, "/memory")["reply"]
    assert "Deleted 1" in send_msg(24, "/forget BPC")["reply"]

    # 9. Venting only -> listening response, no task proposed, no emotion persisted.
    vent_res = send_msg(25, "I'm exhausted and just want to talk today.")
    assert vent_res["intent"] == "emotional_listening"
    assert vent_res["confirmation_id"] is None
    assert "No saved memories" in send_msg(26, "/memory")["reply"]

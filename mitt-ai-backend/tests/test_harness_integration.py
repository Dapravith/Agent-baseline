from __future__ import annotations

from datetime import UTC, datetime

from fastapi.testclient import TestClient

from mitt_ai.agent.harness import AgentHarness
from mitt_ai.agent.orchestrator import MittOrchestrator
from mitt_ai.api.app import create_app
from mitt_ai.core.resilience import GracefulShutdownManager
from mitt_ai.db.session import transaction_scope
from mitt_ai.telegram.bot import TelegramBotService
from mitt_ai.telegram.ux import TelegramUXController


def test_harness_run_endpoint_paths_metrics_and_auth(
    test_settings, db_engine, fake_telegram
) -> None:
    app = create_app(
        test_settings,
        engine=db_engine,
        telegram_transport=fake_telegram,
        initialize_schema=False,
    )
    assert isinstance(app.state.harness, AgentHarness)
    assert isinstance(app.state.shutdown_manager, GracefulShutdownManager)

    client = TestClient(app)

    # Unauthenticated request is rejected by the auth dependency.
    unauth = client.post("/api/v1/harness/run", json={"text": "/tasks"})
    assert unauth.status_code == 403

    headers = {"X-User-Id": "harness-api-user"}

    # FAST_PATH: explicit command
    cmd_resp = client.post(
        "/api/v1/harness/run",
        headers=headers,
        json={"text": "/tasks", "is_command": True},
    )
    assert cmd_resp.status_code == 200
    cmd_body = cmd_resp.json()
    assert cmd_body["run_id"]
    assert cmd_body["state"] == "completed"
    assert cmd_body["path"] == "fast_path"
    assert cmd_body["reply_text"]
    assert cmd_body["requires_confirmation"] is False
    assert cmd_body["confirmation_id"] is None
    for metric_key in (
        "routing_ms",
        "context_ms",
        "model_ms",
        "tool_ms",
        "total_ms",
        "db_queries",
        "est_tokens",
        "cache_hit",
    ):
        assert metric_key in cmd_body["metrics"]
    assert cmd_body["metrics"]["model_ms"] == 0.0

    # FAST_PATH: task listing intent
    list_resp = client.post(
        "/api/v1/harness/run",
        headers=headers,
        json={"text": "show my tasks"},
    )
    assert list_resp.status_code == 200
    list_body = list_resp.json()
    assert list_body["state"] == "completed"
    assert list_body["path"] == "fast_path"
    assert list_body["intent"] == "list_tasks"
    assert list_body["metrics"]["total_ms"] >= 0.0

    chat_resp = client.post(
        "/api/v1/harness/run",
        headers=headers,
        json={"text": "I need some advice on managing my morning focus."},
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert chat_body["run_id"]
    assert chat_body["state"] == "completed"
    assert chat_body["path"] == "standard_path"
    assert chat_body["intent"] == "general_chat"
    assert chat_body["reply_text"]
    assert chat_body["metrics"]["total_ms"] >= 0.0
    assert chat_body["metrics"]["db_queries"] >= 1


def test_harness_run_rejects_when_shutdown_in_progress(
    test_settings, db_engine, fake_telegram
) -> None:
    app = create_app(
        test_settings,
        engine=db_engine,
        telegram_transport=fake_telegram,
        initialize_schema=False,
    )
    app.state.shutdown_manager.initiate_shutdown()

    client = TestClient(app)
    resp = client.post(
        "/api/v1/harness/run",
        headers={"X-User-Id": "harness-shutdown-user"},
        json={"text": "show my tasks"},
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "shutdown_in_progress"


def test_telegram_bot_emits_typing_indicator_for_natural_language(
    test_settings, session_factory, fake_telegram
) -> None:
    orchestrator = MittOrchestrator(test_settings)
    bot = TelegramBotService(test_settings, transport=fake_telegram, orchestrator=orchestrator)
    assert isinstance(bot.ux, TelegramUXController)
    now_utc = datetime(2026, 12, 25, 2, 0, tzinfo=UTC)

    # Slash commands do not emit a typing indicator.
    with transaction_scope(session_factory) as db:
        cmd_res = bot.handle_update(
            db,
            {
                "update_id": 101,
                "message": {
                    "from": {"id": 1001, "first_name": "Pravith"},
                    "chat": {"id": 1001},
                    "text": "/help",
                },
            },
            now_utc=now_utc,
        )
    assert cmd_res["status"] == "command_handled"
    assert fake_telegram.chat_actions == []

    # Natural-language message emits typing action before sending the reply.
    with transaction_scope(session_factory) as db:
        nl_res = bot.handle_update(
            db,
            {
                "update_id": 102,
                "message": {
                    "from": {"id": 1001, "first_name": "Pravith"},
                    "chat": {"id": 1001},
                    "text": "I'm exhausted and just want to talk today.",
                },
            },
            now_utc=now_utc,
        )
    assert nl_res["status"] == "message_handled"
    assert fake_telegram.chat_actions == [(1001, "typing")]
    assert len(fake_telegram.sent) == 2

from __future__ import annotations

from fastapi.testclient import TestClient

from mitt_ai.api.app import create_app


def test_fastapi_endpoints_auth_confirmation_and_webhook(
    test_settings, db_engine, fake_telegram
) -> None:
    app = create_app(
        test_settings,
        engine=db_engine,
        telegram_transport=fake_telegram,
        initialize_schema=False,
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200

    # Missing auth header rejected.
    assert client.get("/api/v1/profile").status_code == 403

    headers = {"X-User-Id": "api-user-1"}
    prof = client.get("/api/v1/profile", headers=headers)
    assert prof.status_code == 200
    assert prof.json()["timezone"] == "Asia/Phnom_Penh"

    patched = client.patch(
        "/api/v1/profile",
        headers=headers,
        json={"display_name": "Sokha", "preferred_language": "km"},
    )
    assert patched.status_code == 200
    assert patched.json()["display_name"] == "Sokha"

    # Chat -> draft confirmation -> confirm via API
    chat_resp = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"text": "Tomorrow I need to prepare Q1 sprint review."},
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert body["requires_confirmation"] is True
    conf_id = body["confirmation_id"]

    confirmed = client.post(
        f"/api/v1/confirmations/{conf_id}/confirm",
        headers=headers,
        json={"idempotency_key": "api-idem-1"},
    )
    assert confirmed.status_code == 200
    task_id = confirmed.json()["id"]

    # List, update, complete task
    listed = client.get("/api/v1/tasks", headers=headers)
    assert len(listed.json()) == 1
    completed = client.post(f"/api/v1/tasks/{task_id}/complete", headers=headers)
    assert completed.json()["status"] == "completed"

    # Memory endpoints
    m_create = client.post(
        "/api/v1/memories",
        headers=headers,
        json={"category": "preference", "key": "lang", "content": "Prefers concise updates"},
    )
    assert m_create.status_code == 201
    assert len(client.get("/api/v1/memories", headers=headers).json()) == 1

    # Reminder endpoints
    r_create = client.post(
        "/api/v1/reminders",
        headers=headers,
        json={"title": "Weekly sync", "remind_at": "2026-12-26T09:00:00+07:00", "recurrence": "weekly"},
    )
    assert r_create.status_code == 201
    assert len(client.get("/api/v1/reminders", headers=headers).json()) == 1

    # Telegram webhook secret enforcement
    bad_wh = client.post("/telegram/webhook", json={"update_id": 500})
    assert bad_wh.status_code == 403
    ok_wh = client.post(
        "/telegram/webhook",
        headers={"X-Telegram-Bot-Api-Secret-Token": "test-webhook-secret"},
        json={
            "update_id": 501,
            "message": {"from": {"id": 1001, "first_name": "Pravith"}, "chat": {"id": 1001}, "text": "/help"},
        },
    )
    assert ok_wh.status_code == 200

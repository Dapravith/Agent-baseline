"""Local Telegram long-polling runner for MITT AI (no public webhook URL required).

Usage:
    python -m mitt_ai.telegram.polling
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from mitt_ai.agent.orchestrator import MittOrchestrator
from mitt_ai.core.config import Settings, get_settings
from mitt_ai.core.errors import MittAIError
from mitt_ai.core.logging import log_event
from mitt_ai.db.session import build_engine, build_session_factory, init_db, transaction_scope
from mitt_ai.telegram.bot import TelegramBotService
from mitt_ai.telegram.transport import HttpxTelegramTransport


def poll_once(
    *,
    bot_token: str,
    bot_service: TelegramBotService,
    session_factory: Any,
    offset: int,
    timeout_seconds: int = 25,
) -> int:
    url = f"https://api.telegram.org/bot{bot_token}/getUpdates"
    resp = httpx.get(
        url,
        params={"offset": offset, "timeout": timeout_seconds},
        timeout=timeout_seconds + 5,
    )
    resp.raise_for_status()
    payload = resp.json()
    updates = payload.get("result") or []
    next_offset = offset
    for update in updates:
        uid = int(update.get("update_id", 0))
        next_offset = max(next_offset, uid + 1)
        try:
            with transaction_scope(session_factory) as db:
                bot_service.handle_update(db, update)
        except MittAIError as exc:
            log_event(
                "telegram_poll_rejected",
                channel="telegram",
                outcome="rejected",
                error_code=exc.code,
            )
    return next_offset


def run_polling(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    if not cfg.telegram_bot_token.strip():
        raise SystemExit(
            "Error: MITT_TELEGRAM_BOT_TOKEN is not set. Add it to mitt-ai-backend/.env first."
        )
    if not cfg.authorized_telegram_user_ids:
        raise SystemExit(
            "Error: MITT_AUTHORIZED_TELEGRAM_USER_IDS is empty. "
            "Add your numeric Telegram user ID (e.g. [123456789]) to mitt-ai-backend/.env."
        )

    engine = build_engine(cfg.database_url, echo=cfg.sql_echo)
    init_db(engine)
    session_factory = build_session_factory(engine)
    orchestrator = MittOrchestrator(cfg)
    transport = HttpxTelegramTransport(cfg.telegram_bot_token)
    bot_service = TelegramBotService(cfg, transport=transport, orchestrator=orchestrator)

    log_event("telegram_polling_started", channel="telegram", outcome="started")
    offset = 0
    while True:
        try:
            offset = poll_once(
                bot_token=cfg.telegram_bot_token,
                bot_service=bot_service,
                session_factory=session_factory,
                offset=offset,
            )
        except KeyboardInterrupt:
            log_event("telegram_polling_stopped", channel="telegram", outcome="stopped")
            break
        except Exception:
            log_event(
                "telegram_polling_error",
                channel="telegram",
                outcome="error",
                error_code="poll_transient_error",
            )
            time.sleep(3.0)


if __name__ == "__main__":
    run_polling()

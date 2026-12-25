from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx


@dataclass(frozen=True)
class SentTelegramMessage:
    chat_id: int
    text: str
    buttons: tuple[tuple[str, str], ...] = ()


class TelegramTransport(Protocol):
    def send_message(
        self,
        chat_id: int,
        text: str,
        *,
        buttons: tuple[tuple[str, str], ...] = (),
    ) -> bool: ...

    def answer_callback_query(self, callback_query_id: str, text: str = "") -> bool: ...


class FakeTelegramTransport:
    """In-memory Telegram transport test double for deterministic automated tests."""

    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.sent: list[SentTelegramMessage] = []
        self.answered_callbacks: list[tuple[str, str]] = []

    def send_message(
        self,
        chat_id: int,
        text: str,
        *,
        buttons: tuple[tuple[str, str], ...] = (),
    ) -> bool:
        if self.should_fail:
            return False
        self.sent.append(SentTelegramMessage(chat_id=chat_id, text=text, buttons=buttons))
        return True

    def answer_callback_query(self, callback_query_id: str, text: str = "") -> bool:
        if self.should_fail:
            return False
        self.answered_callbacks.append((callback_query_id, text))
        return True


class HttpxTelegramTransport:
    """Live Telegram Bot API transport using HTTPX (never invoked in offline tests)."""

    def __init__(self, bot_token: str, *, timeout_seconds: float = 10.0) -> None:
        self._base_url = f"https://api.telegram.org/bot{bot_token}"
        self._timeout = timeout_seconds

    def send_message(
        self,
        chat_id: int,
        text: str,
        *,
        buttons: tuple[tuple[str, str], ...] = (),
    ) -> bool:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if buttons:
            payload["reply_markup"] = {
                "inline_keyboard": [
                    [{"text": label, "callback_data": data} for label, data in buttons]
                ]
            }
        resp = httpx.post(f"{self._base_url}/sendMessage", json=payload, timeout=self._timeout)
        return resp.status_code == 200

    def answer_callback_query(self, callback_query_id: str, text: str = "") -> bool:
        resp = httpx.post(
            f"{self._base_url}/answerCallbackQuery",
            json={"callback_query_id": callback_query_id, "text": text},
            timeout=self._timeout,
        )
        return resp.status_code == 200

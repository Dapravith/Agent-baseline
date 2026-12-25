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

    def send_chat_action(self, chat_id: int, action: str = "typing") -> bool: ...

    def edit_message_text(self, chat_id: int, message_id: int, text: str) -> bool: ...


class FakeTelegramTransport:
    """In-memory Telegram transport test double for deterministic automated tests."""

    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.sent: list[SentTelegramMessage] = []
        self.answered_callbacks: list[tuple[str, str]] = []
        self.chat_actions: list[tuple[int, str]] = []
        self.edited_messages: list[tuple[int, int, str]] = []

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

    def send_chat_action(self, chat_id: int, action: str = "typing") -> bool:
        if self.should_fail:
            return False
        self.chat_actions.append((chat_id, action))
        return True

    def edit_message_text(self, chat_id: int, message_id: int, text: str) -> bool:
        if self.should_fail:
            return False
        self.edited_messages.append((chat_id, message_id, text))
        return True


class HttpxTelegramTransport:
    """Live Telegram Bot API transport using a persistent pooled HTTPX client."""

    def __init__(
        self,
        bot_token: str,
        *,
        timeout_seconds: float = 10.0,
        max_connections: int = 20,
        max_keepalive_connections: int = 10,
        keepalive_expiry: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = f"https://api.telegram.org/bot{bot_token}"
        self._timeout = timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_seconds,
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                keepalive_expiry=keepalive_expiry,
            ),
        )

    @property
    def client(self) -> httpx.Client:
        return self._client

    def close(self) -> None:
        if self._owns_client and not self._client.is_closed:
            self._client.close()

    def __enter__(self) -> HttpxTelegramTransport:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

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
        resp = self._client.post(f"{self._base_url}/sendMessage", json=payload)
        return resp.status_code == 200

    def answer_callback_query(self, callback_query_id: str, text: str = "") -> bool:
        resp = self._client.post(
            f"{self._base_url}/answerCallbackQuery",
            json={"callback_query_id": callback_query_id, "text": text},
        )
        return resp.status_code == 200

    def send_chat_action(self, chat_id: int, action: str = "typing") -> bool:
        resp = self._client.post(
            f"{self._base_url}/sendChatAction",
            json={"chat_id": chat_id, "action": action},
        )
        return resp.status_code == 200

    def edit_message_text(self, chat_id: int, message_id: int, text: str) -> bool:
        resp = self._client.post(
            f"{self._base_url}/editMessageText",
            json={"chat_id": chat_id, "message_id": message_id, "text": text},
        )
        return resp.status_code == 200

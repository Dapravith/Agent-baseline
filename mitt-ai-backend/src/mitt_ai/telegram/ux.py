from __future__ import annotations

import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from unified_llm import redact_secrets

from mitt_ai.core.resilience import (
    CircuitBreakerOpenError,
    ConcurrencyBackpressureError,
    GracefulShutdownManager,
    ShutdownInProgressError,
)
from mitt_ai.telegram.transport import TelegramTransport

_EXTRA_REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bbot\d+:[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"(?:postgres(?:ql)?|mysql|redis|amqp|mongodb)://[^\s]+", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
    re.compile(r"(?:/[\w.-]+){2,}\.py(?::\d+)?"),
)


def _redact_text(text: str) -> str:
    sanitized = redact_secrets(text)
    for pattern in _EXTRA_REDACTION_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return " ".join(sanitized.split())


@dataclass
class ChatTurn:
    chat_id: int
    turn_id: str
    sequence: int
    cancel_event: threading.Event = field(default_factory=threading.Event)
    replied: bool = False

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()


class TelegramUXController:
    """Manages typing indicators, rate-limited edits, turn ordering, and redacted recovery UX."""

    def __init__(
        self,
        transport: TelegramTransport,
        *,
        min_edit_interval_seconds: float = 1.0,
        typing_interval_seconds: float = 4.0,
        long_op_threshold_seconds: float = 0.5,
        shutdown_manager: GracefulShutdownManager | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if min_edit_interval_seconds < 0:
            raise ValueError("min_edit_interval_seconds must be non-negative.")
        if typing_interval_seconds < 0:
            raise ValueError("typing_interval_seconds must be non-negative.")
        if long_op_threshold_seconds < 0:
            raise ValueError("long_op_threshold_seconds must be non-negative.")

        self._transport = transport
        self._min_edit_interval_seconds = min_edit_interval_seconds
        self._typing_interval_seconds = typing_interval_seconds
        self._long_op_threshold_seconds = long_op_threshold_seconds
        self._shutdown_manager = shutdown_manager
        self._clock = clock or time.monotonic

        self._lock = threading.Lock()
        self._chat_sequences: dict[int, int] = {}
        self._active_turns: dict[int, ChatTurn] = {}
        self._last_typing_at: dict[int, float] = {}
        self._last_edit_at: dict[tuple[int, int], float] = {}
        self._last_edit_text: dict[tuple[int, int], str] = {}

    def begin_turn(self, chat_id: int, *, turn_id: str | None = None) -> ChatTurn:
        resolved_turn_id = turn_id or f"turn_{uuid.uuid4().hex[:12]}"
        with self._lock:
            seq = self._chat_sequences.get(chat_id, 0) + 1
            self._chat_sequences[chat_id] = seq

            prev = self._active_turns.get(chat_id)
            if prev is not None:
                prev.cancel_event.set()

            if self._shutdown_manager is not None:
                active_run = self._shutdown_manager.register_run(
                    chat_id,
                    run_id=resolved_turn_id,
                    cancel_previous=True,
                )
                turn = ChatTurn(
                    chat_id=chat_id,
                    turn_id=resolved_turn_id,
                    sequence=seq,
                    cancel_event=active_run.cancel_event,
                )
            else:
                turn = ChatTurn(
                    chat_id=chat_id,
                    turn_id=resolved_turn_id,
                    sequence=seq,
                )
            self._active_turns[chat_id] = turn
            return turn

    def finish_turn(self, turn: ChatTurn) -> None:
        with self._lock:
            current = self._active_turns.get(turn.chat_id)
            if current is turn:
                del self._active_turns[turn.chat_id]
        if self._shutdown_manager is not None:
            self._shutdown_manager.finish_run(turn.turn_id)

    @contextmanager
    def track_turn(self, chat_id: int, *, turn_id: str | None = None) -> Iterator[ChatTurn]:
        turn = self.begin_turn(chat_id, turn_id=turn_id)
        try:
            yield turn
        finally:
            self.finish_turn(turn)

    def is_turn_current(self, turn: ChatTurn) -> bool:
        with self._lock:
            latest = self._chat_sequences.get(turn.chat_id, 0)
            return (not turn.cancel_event.is_set()) and turn.sequence == latest

    def send_typing(self, chat_id: int, *, force: bool = False) -> bool:
        now = self._clock()
        with self._lock:
            last = self._last_typing_at.get(chat_id)
            if (
                not force
                and last is not None
                and (now - last) < self._typing_interval_seconds
            ):
                return False
            self._last_typing_at[chat_id] = now

        ok = self._transport.send_chat_action(chat_id, action="typing")
        if not ok:
            with self._lock:
                if self._last_typing_at.get(chat_id) == now:
                    self._last_typing_at.pop(chat_id, None)
        return ok

    @contextmanager
    def typing_indicator(
        self,
        chat_id: int,
        *,
        delay_seconds: float | None = None,
        refresh_interval_seconds: float | None = None,
    ) -> Iterator[None]:
        delay = self._long_op_threshold_seconds if delay_seconds is None else delay_seconds
        refresh = (
            self._typing_interval_seconds
            if refresh_interval_seconds is None
            else refresh_interval_seconds
        )
        stop_event = threading.Event()

        def _loop() -> None:
            if delay > 0.0 and stop_event.wait(timeout=delay):
                return
            while not stop_event.is_set():
                self.send_typing(chat_id, force=True)
                wait_s = refresh if refresh > 0.0 else 4.0
                if stop_event.wait(timeout=wait_s):
                    return

        if delay <= 0.0:
            self.send_typing(chat_id, force=True)
            if refresh <= 0.0:
                yield
                return
            started = threading.Event()

            def _refresh_only() -> None:
                started.set()
                while not stop_event.wait(timeout=refresh):
                    self.send_typing(chat_id, force=True)

            worker = threading.Thread(target=_refresh_only, daemon=True)
            worker.start()
            started.wait(timeout=0.5)
        else:
            worker = threading.Thread(target=_loop, daemon=True)
            worker.start()

        try:
            yield
        finally:
            stop_event.set()
            worker.join(timeout=1.0)

    def edit_message(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        *,
        force: bool = False,
    ) -> bool:
        key = (chat_id, message_id)
        now = self._clock()
        with self._lock:
            if not force:
                if self._last_edit_text.get(key) == text:
                    return False
                last = self._last_edit_at.get(key)
                if last is not None and (now - last) < self._min_edit_interval_seconds:
                    return False

        ok = self._transport.edit_message_text(chat_id, message_id, text)
        if ok:
            with self._lock:
                self._last_edit_at[key] = now
                self._last_edit_text[key] = text
        return ok

    def send_reply(
        self,
        turn: ChatTurn,
        text: str,
        *,
        buttons: tuple[tuple[str, str], ...] = (),
    ) -> bool:
        with self._lock:
            latest = self._chat_sequences.get(turn.chat_id, 0)
            if turn.replied or turn.cancel_event.is_set() or turn.sequence < latest:
                return False
            turn.replied = True

        ok = self._transport.send_message(turn.chat_id, text, buttons=buttons)
        if not ok:
            with self._lock:
                turn.replied = False
        return ok

    def format_recovery_message(
        self,
        error: BaseException | str,
        *,
        max_length: int = 220,
    ) -> str:
        if isinstance(error, CircuitBreakerOpenError):
            msg = "MITT AI is temporarily unavailable while upstream services recover. Please try again shortly."
        elif isinstance(error, ConcurrencyBackpressureError):
            msg = "MITT AI is handling high traffic right now. Please resend your message in a moment."
        elif isinstance(error, ShutdownInProgressError):
            msg = "MITT AI is restarting to apply updates. Please try again in a few seconds."
        elif isinstance(error, TimeoutError):
            msg = "That request took too long to complete. Please try again."
        else:
            raw = str(error) if not isinstance(error, str) else error
            cleaned = _redact_text(raw)
            if cleaned:
                msg = f"Sorry, I couldn't complete that request ({cleaned}). Please try again."
            else:
                msg = "Sorry, something went wrong while processing your request. Please try again."

        if len(msg) > max_length:
            return msg[: max(0, max_length - 3)].rstrip() + "..."
        return msg

    def send_recovery_message(
        self,
        turn: ChatTurn,
        error: BaseException | str,
        *,
        max_length: int = 220,
    ) -> bool:
        return self.send_reply(turn, self.format_recovery_message(error, max_length=max_length))

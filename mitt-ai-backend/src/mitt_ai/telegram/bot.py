from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from mitt_ai.agent.orchestrator import MittOrchestrator
from mitt_ai.core.config import Settings
from mitt_ai.core.errors import (
    ConfirmationError,
    NotFoundError,
    UnauthorizedError,
    ValidationDomainError,
)
from mitt_ai.core.logging import log_event
from mitt_ai.db.models import ProcessedUpdate, utcnow
from mitt_ai.services.audit_service import AuditService
from mitt_ai.services.memory_service import MemoryService
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.reminder_service import ReminderService
from mitt_ai.services.task_service import TaskService
from mitt_ai.telegram.transport import TelegramTransport
from mitt_ai.telegram.ux import TelegramUXController

HELP_TEXT = (
    "MITT AI Commands:\n"
    "/start - Initialize your profile\n"
    "/help - Show available commands\n"
    "/profile - View your profile\n"
    "/tasks - List pending tasks\n"
    "/today - List tasks due today\n"
    "/tomorrow - List tasks due tomorrow\n"
    "/done <task_id> - Mark a task completed\n"
    "/reminders - List scheduled reminders\n"
    "/memory - View saved long-term memories\n"
    "/forget <query|all> - Delete saved memories\n"
    "/settings <key=value> - Update language, timezone, quiet_hours, or memory_consent\n"
    "Or just send a message in English or Khmer."
)


class TelegramBotService:
    """Private Telegram bot handler with auth, update deduplication, commands, and callbacks."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: TelegramTransport,
        orchestrator: MittOrchestrator,
        profile_service: ProfileService | None = None,
        memory_service: MemoryService | None = None,
        task_service: TaskService | None = None,
        reminder_service: ReminderService | None = None,
        audit_service: AuditService | None = None,
        ux_controller: TelegramUXController | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport
        self.orchestrator = orchestrator
        self.profiles = profile_service or orchestrator.profiles
        self.memory = memory_service or orchestrator.memory
        self.tasks = task_service or orchestrator.tasks
        self.reminders = reminder_service or orchestrator.reminders
        self.audit = audit_service or orchestrator.audit
        self.ux = ux_controller or TelegramUXController(self.transport)

    def _is_authorized(self, telegram_user_id: int) -> bool:
        return telegram_user_id in set(self.settings.authorized_telegram_user_ids)

    def _is_duplicate_update(self, db: Session, update_id: str) -> bool:
        existing = db.execute(
            select(ProcessedUpdate).where(
                ProcessedUpdate.channel == "telegram",
                ProcessedUpdate.update_id == update_id,
            )
        ).scalar_one_or_none()
        return existing is not None

    def _mark_update_processed(
        self, db: Session, update_id: str, user_id: str | None = None
    ) -> None:
        db.add(
            ProcessedUpdate(
                id=f"upd_{uuid.uuid4().hex[:16]}",
                channel="telegram",
                update_id=update_id,
                user_id=user_id,
                processed_at=utcnow(),
            )
        )
        db.flush()

    def handle_update(
        self,
        db: Session,
        update: dict[str, Any],
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        update_id = str(update.get("update_id", "")).strip()
        if not update_id:
            raise ValidationDomainError("Telegram update missing update_id.")

        if self._is_duplicate_update(db, update_id):
            log_event("telegram_update_deduped", channel="telegram", outcome="deduped")
            return {"status": "duplicate", "update_id": update_id}

        if "callback_query" in update and isinstance(update["callback_query"], dict):
            return self._handle_callback(db, update_id, update["callback_query"], now_utc=now_utc)

        message = update.get("message")
        if not isinstance(message, dict):
            self._mark_update_processed(db, update_id)
            return {"status": "ignored", "update_id": update_id}

        sender = message.get("from") or {}
        chat = message.get("chat") or {}
        tg_user_id = sender.get("id")
        chat_id = chat.get("id", tg_user_id)
        if not isinstance(tg_user_id, int) or not isinstance(chat_id, int):
            raise ValidationDomainError("Telegram message missing sender/chat ID.")

        if not self._is_authorized(tg_user_id):
            self._mark_update_processed(db, update_id)
            self.audit.record_audit(
                db,
                user_id=None,
                action="telegram.auth",
                outcome="rejected",
                error_code="unauthorized_telegram_user",
            )
            log_event("telegram_unauthorized", channel="telegram", outcome="rejected")
            raise UnauthorizedError("This private MITT AI bot is restricted to authorized users.")

        display_name = str(sender.get("first_name") or "User")
        user = self.profiles.get_or_create_user(
            db,
            external_id=f"tg:{tg_user_id}",
            telegram_user_id=tg_user_id,
            display_name=display_name,
            default_timezone=self.settings.default_timezone,
        )
        self._mark_update_processed(db, update_id, user_id=user.id)

        raw_text = str(message.get("text") or "").strip()
        if not raw_text:
            self.transport.send_message(chat_id, "Please send a text message or /help.")
            return {"status": "empty_text", "user_id": user.id}

        if raw_text.startswith("/"):
            reply = self._dispatch_command(db, user.id, raw_text, now_utc=now_utc)
            self.transport.send_message(chat_id, reply)
            return {"status": "command_handled", "user_id": user.id, "reply": reply}

        self.ux.send_typing(chat_id)
        result = self.orchestrator.handle_message(
            db,
            user_id=user.id,
            text=raw_text,
            channel="telegram",
            now_utc=now_utc,
        )
        buttons = tuple((b.label, b.callback_data) for b in result.buttons)
        self.transport.send_message(chat_id, result.reply_text, buttons=buttons)
        return {
            "status": "message_handled",
            "user_id": user.id,
            "intent": result.intent.value,
            "confirmation_id": result.confirmation_id,
            "reply": result.reply_text,
        }

    def _handle_callback(
        self,
        db: Session,
        update_id: str,
        callback: dict[str, Any],
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        callback_id = str(callback.get("id") or "")
        sender = callback.get("from") or {}
        tg_user_id = sender.get("id")
        message = callback.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id", tg_user_id)
        data = str(callback.get("data") or "").strip()

        if not isinstance(tg_user_id, int) or not isinstance(chat_id, int):
            raise ValidationDomainError("Callback query missing user/chat ID.")
        if not self._is_authorized(tg_user_id):
            self._mark_update_processed(db, update_id)
            self.audit.record_audit(
                db,
                user_id=None,
                action="telegram.callback_auth",
                outcome="rejected",
                error_code="unauthorized_telegram_user",
            )
            raise UnauthorizedError("Unauthorized Telegram callback.")

        user = self.profiles.get_or_create_user(
            db,
            external_id=f"tg:{tg_user_id}",
            telegram_user_id=tg_user_id,
            default_timezone=self.settings.default_timezone,
        )
        self._mark_update_processed(db, update_id, user_id=user.id)

        if data.startswith("confirm:"):
            conf_id = data.split(":", 1)[1]
            try:
                task = self.tasks.confirm_task_creation(
                    db,
                    user_id=user.id,
                    confirmation_id=conf_id,
                    idempotency_key=f"tg_confirm:{conf_id}",
                    now_utc=now_utc,
                )
                reply = f'Saved task [{task.id}]: "{task.title}"' + (
                    f" (due {task.due_date})" if task.due_date else ""
                )
            except (ConfirmationError, NotFoundError) as exc:
                reply = f"Could not confirm: {exc}"
            self.transport.answer_callback_query(callback_id, "Processed")
            self.transport.send_message(chat_id, reply)
            return {"status": "callback_confirmed", "user_id": user.id, "reply": reply}

        if data.startswith("cancel:"):
            conf_id = data.split(":", 1)[1]
            try:
                self.tasks.cancel_confirmation(db, user_id=user.id, confirmation_id=conf_id)
                reply = "Cancelled. No task was saved."
            except ConfirmationError as exc:
                reply = f"Could not cancel: {exc}"
            self.transport.answer_callback_query(callback_id, "Cancelled")
            self.transport.send_message(chat_id, reply)
            return {"status": "callback_cancelled", "user_id": user.id, "reply": reply}

        if data.startswith("snooze:"):
            parts = data.split(":")
            rem_id = parts[1] if len(parts) > 1 else ""
            mins = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 15
            try:
                rem = self.reminders.snooze_reminder(
                    db, user_id=user.id, reminder_id=rem_id, minutes=mins, now_utc=now_utc
                )
                reply = f'Snoozed reminder "{rem.title}" for {mins} minutes.'
            except (NotFoundError, ValidationDomainError) as exc:
                reply = f"Could not snooze: {exc}"
            self.transport.answer_callback_query(callback_id, "Snoozed")
            self.transport.send_message(chat_id, reply)
            return {"status": "callback_snoozed", "user_id": user.id, "reply": reply}

        self.transport.answer_callback_query(callback_id, "Unknown action")
        return {"status": "callback_unknown", "user_id": user.id}

    def _dispatch_command(
        self,
        db: Session,
        user_id: str,
        raw_text: str,
        *,
        now_utc: datetime | None = None,
    ) -> str:
        parts = raw_text.split(maxsplit=1)
        cmd = parts[0].lower().split("@")[0]
        arg = parts[1].strip() if len(parts) > 1 else ""
        profile = self.profiles.get_profile(db, user_id)
        tz = ZoneInfo(profile.timezone)
        local_today = (now_utc or utcnow()).astimezone(tz).date()

        if cmd == "/start":
            return (
                f"Welcome to MITT AI, {profile.display_name}! "
                f"Timezone: {profile.timezone}. Send /help to see commands."
            )
        if cmd == "/help":
            return HELP_TEXT
        if cmd == "/profile":
            return (
                f"Profile: {profile.display_name}\n"
                f"Language: {profile.preferred_language}\n"
                f"Timezone: {profile.timezone}\n"
                f"Quiet hours: {profile.quiet_hours_start}-{profile.quiet_hours_end}\n"
                f"Memory consent: {'enabled' if profile.memory_consent else 'disabled'}"
            )
        if cmd == "/tasks":
            tasks = self.tasks.list_tasks_projected(db, user_id=user_id, status="pending", limit=25)
            if not tasks:
                return "No pending tasks."
            return "Pending tasks:\n" + "\n".join(
                f"- [{t.id}] {t.title}" + (f" (due {t.due_date})" if t.due_date else "")
                for t in tasks
            )
        if cmd == "/today":
            today_str = local_today.isoformat()
            tasks = self.tasks.list_tasks_projected(
                db, user_id=user_id, status="pending", due_date=today_str, limit=25
            )
            if not tasks:
                return f"No tasks due today ({today_str})."
            return f"Tasks due today ({today_str}):\n" + "\n".join(
                f"- [{t.id}] {t.title}" for t in tasks
            )
        if cmd == "/tomorrow":
            tmrw_str = (local_today + timedelta(days=1)).isoformat()
            tasks = self.tasks.list_tasks_projected(
                db, user_id=user_id, status="pending", due_date=tmrw_str, limit=25
            )
            if not tasks:
                return f"No tasks due tomorrow ({tmrw_str})."
            return f"Tasks due tomorrow ({tmrw_str}):\n" + "\n".join(
                f"- [{t.id}] {t.title}" for t in tasks
            )
        if cmd == "/done":
            if not arg:
                return "Usage: /done <task_id>"
            try:
                task = self.tasks.complete_task(db, user_id=user_id, task_id=arg)
                return f'Completed task [{task.id}]: "{task.title}".'
            except NotFoundError:
                return f"Task '{arg}' not found."
        if cmd == "/reminders":
            rems = self.reminders.list_upcoming_projected(db, user_id=user_id, limit=20)
            if not rems:
                return "No active reminders."
            lines = []
            for r in rems:
                local_dt = r.remind_at_utc.replace(tzinfo=UTC).astimezone(tz)
                lines.append(f"- [{r.id}] {r.title} at {local_dt.strftime('%Y-%m-%d %H:%M')}")
            return "Active reminders:\n" + "\n".join(lines)
        if cmd == "/memory":
            mems = self.memory.list_memories(db, user_id=user_id)
            if not mems:
                return "No saved memories."
            return "Saved memories:\n" + "\n".join(
                f"- [{m.id}] ({m.category}) {m.content}" for m in mems
            )
        if cmd == "/forget":
            if not arg:
                return "Usage: /forget <query|all>"
            removed = self.memory.delete_memory(
                db, user_id=user_id, query=arg, delete_all=(arg.lower() == "all")
            )
            return f"Deleted {removed} memory item(s)."
        if cmd == "/settings":
            if not arg or "=" not in arg:
                return (
                    "Usage: /settings key=value "
                    "(language=en|km|mixed, timezone=Asia/Phnom_Penh, "
                    "quiet_hours=22:00-07:00, memory_consent=true|false)"
                )
            key, value = [p.strip() for p in arg.split("=", 1)]
            k = key.lower()
            if k == "language":
                self.profiles.update_profile(db, user_id, preferred_language=value)
                return f"Updated preferred language to {value}."
            if k == "timezone":
                self.profiles.update_profile(db, user_id, timezone_name=value)
                return f"Updated timezone to {value}."
            if k == "quiet_hours" and "-" in value:
                q_start, q_end = [p.strip() for p in value.split("-", 1)]
                self.profiles.update_profile(
                    db, user_id, quiet_hours_start=q_start, quiet_hours_end=q_end
                )
                return f"Updated quiet hours to {q_start}-{q_end}."
            if k == "memory_consent":
                consent = value.lower() in {"true", "1", "yes", "on"}
                self.profiles.update_profile(db, user_id, memory_consent=consent)
                return f"Updated memory consent to {'enabled' if consent else 'disabled'}."
            return f"Unknown setting '{key}'."

        return f"Unknown command '{cmd}'. Send /help for supported commands."

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from datetime import time as dt_time
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import or_, select
from sqlalchemy.orm import Session, sessionmaker

from mitt_ai.core.errors import NotFoundError, ValidationDomainError
from mitt_ai.core.logging import log_event
from mitt_ai.db.models import NotificationDelivery, Reminder, UserProfile, utcnow
from mitt_ai.db.session import transaction_scope

_ALLOWED_RECURRENCE = frozenset({"none", "daily", "weekly"})
NotificationSender = Callable[[str, str, str], bool]


@dataclass(frozen=True)
class ReminderProjection:
    id: str
    title: str
    remind_at_utc: datetime
    timezone: str
    recurrence: str
    status: str


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_hhmm(value: str) -> dt_time:
    hour_s, min_s = value.split(":")
    return dt_time(hour=int(hour_s), minute=int(min_s))


def is_in_quiet_hours(local_dt: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    t = local_dt.time()
    start = _parse_hhmm(start_hhmm)
    end = _parse_hhmm(end_hhmm)
    if start < end:
        return start <= t < end
    return t >= start or t < end


def next_quiet_hours_end_utc(local_dt: datetime, start_hhmm: str, end_hhmm: str) -> datetime:
    end = _parse_hhmm(end_hhmm)
    candidate = local_dt.replace(hour=end.hour, minute=end.minute, second=0, microsecond=0)
    if candidate <= local_dt:
        candidate = candidate + timedelta(days=1)
    return candidate.astimezone(UTC)


class ReminderService:
    """Persistent reminder scheduling, quiet hours, deduplication, retries, and restart recovery."""

    def create_reminder(
        self,
        db: Session,
        *,
        user_id: str,
        title: str,
        remind_at: datetime,
        timezone_name: str = "Asia/Phnom_Penh",
        recurrence: str = "none",
        task_id: str | None = None,
        max_retries: int = 3,
    ) -> Reminder:
        cleaned = title.strip()
        if not cleaned or len(cleaned) > 300:
            raise ValidationDomainError("Reminder title must be 1..300 characters.")
        rec = recurrence.strip().lower()
        if rec not in _ALLOWED_RECURRENCE:
            raise ValidationDomainError(f"Recurrence must be one of {sorted(_ALLOWED_RECURRENCE)}.")
        tz = ZoneInfo(timezone_name)
        dt_utc = (
            remind_at.replace(tzinfo=tz).astimezone(UTC)
            if remind_at.tzinfo is None
            else remind_at.astimezone(UTC)
        )
        reminder = Reminder(
            id=f"rem_{uuid.uuid4().hex[:12]}",
            user_id=user_id,
            task_id=task_id,
            title=cleaned,
            remind_at_utc=dt_utc,
            timezone=timezone_name,
            recurrence=rec,
            status="scheduled",
            retry_count=0,
            max_retries=max_retries,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        db.add(reminder)
        db.flush()
        return reminder

    def list_reminders(
        self,
        db: Session,
        *,
        user_id: str,
        include_inactive: bool = False,
        limit: int = 50,
    ) -> list[Reminder]:
        stmt = select(Reminder).where(Reminder.user_id == user_id)
        if not include_inactive:
            stmt = stmt.where(Reminder.status.in_(("scheduled", "snoozed")))
        return list(
            db.execute(stmt.order_by(Reminder.remind_at_utc.asc()).limit(limit)).scalars().all()
        )

    def list_upcoming_projected(
        self,
        db: Session,
        *,
        user_id: str,
        limit: int = 5,
    ) -> list[ReminderProjection]:
        """Projected, bounded upcoming reminders query (no SELECT *)."""
        rows = db.execute(
            select(
                Reminder.id,
                Reminder.title,
                Reminder.remind_at_utc,
                Reminder.timezone,
                Reminder.recurrence,
                Reminder.status,
            )
            .where(
                Reminder.user_id == user_id,
                Reminder.status.in_(("scheduled", "snoozed")),
            )
            .order_by(Reminder.remind_at_utc.asc())
            .limit(limit)
        ).all()
        return [
            ReminderProjection(
                id=r.id,
                title=r.title,
                remind_at_utc=r.remind_at_utc,
                timezone=r.timezone,
                recurrence=r.recurrence,
                status=r.status,
            )
            for r in rows
        ]

    def snooze_reminder(
        self,
        db: Session,
        *,
        user_id: str,
        reminder_id: str,
        minutes: int = 15,
        now_utc: datetime | None = None,
    ) -> Reminder:
        if minutes <= 0 or minutes > 1440:
            raise ValidationDomainError("Snooze minutes must be between 1 and 1440.")
        reminder = db.execute(
            select(Reminder).where(Reminder.id == reminder_id, Reminder.user_id == user_id)
        ).scalar_one_or_none()
        if reminder is None:
            raise NotFoundError(f"Reminder {reminder_id!r} not found.")
        current = _ensure_utc(now_utc or utcnow())
        reminder.remind_at_utc = current + timedelta(minutes=minutes)
        reminder.status = "snoozed"
        reminder.retry_count = 0
        reminder.next_retry_at_utc = None
        reminder.updated_at = current
        db.flush()
        return reminder

    def cancel_reminder(self, db: Session, *, user_id: str, reminder_id: str) -> Reminder:
        reminder = db.execute(
            select(Reminder).where(Reminder.id == reminder_id, Reminder.user_id == user_id)
        ).scalar_one_or_none()
        if reminder is None:
            raise NotFoundError(f"Reminder {reminder_id!r} not found.")
        reminder.status = "cancelled"
        reminder.updated_at = utcnow()
        db.flush()
        return reminder

    def dispatch_due_reminders(
        self,
        db: Session,
        *,
        sender: NotificationSender,
        now_utc: datetime | None = None,
        batch_limit: int = 200,
    ) -> dict[str, int]:
        """Batch-optimized reminder dispatch with zero N+1 queries, quiet hours, and retry backoff."""
        current = _ensure_utc(now_utc or utcnow())
        due_rows = (
            db.execute(
                select(Reminder)
                .where(
                    Reminder.status.in_(("scheduled", "snoozed")),
                    Reminder.remind_at_utc <= current,
                    or_(
                        Reminder.next_retry_at_utc.is_(None),
                        Reminder.next_retry_at_utc <= current,
                    ),
                )
                .order_by(Reminder.remind_at_utc.asc())
                .limit(batch_limit)
            )
            .scalars()
            .all()
        )
        stats = {"sent": 0, "deferred_quiet_hours": 0, "retried": 0, "failed": 0, "deduped": 0}
        if not due_rows:
            return stats

        # Batch-load profiles (1 projected query instead of N).
        user_ids = list({r.user_id for r in due_rows})
        profile_rows = db.execute(
            select(
                UserProfile.user_id,
                UserProfile.timezone,
                UserProfile.quiet_hours_start,
                UserProfile.quiet_hours_end,
            ).where(UserProfile.user_id.in_(user_ids))
        ).all()
        profiles_by_user = {p.user_id: p for p in profile_rows}

        # Batch-load existing sent deliveries (1 projected query instead of N).
        rem_ids = [r.id for r in due_rows]
        delivery_rows = db.execute(
            select(
                NotificationDelivery.reminder_id,
                NotificationDelivery.scheduled_for_utc,
            ).where(
                NotificationDelivery.reminder_id.in_(rem_ids),
                NotificationDelivery.status == "sent",
            )
        ).all()
        sent_keys = {(d.reminder_id, _ensure_utc(d.scheduled_for_utc)) for d in delivery_rows}

        new_deliveries: list[NotificationDelivery] = []

        for reminder in due_rows:
            scheduled_for = _ensure_utc(reminder.remind_at_utc)
            if (reminder.id, scheduled_for) in sent_keys:
                stats["deduped"] += 1
                continue

            prof = profiles_by_user.get(reminder.user_id)
            tz = ZoneInfo(prof.timezone if prof else reminder.timezone)
            local_now = current.astimezone(tz)
            q_start = prof.quiet_hours_start if prof else "22:00"
            q_end = prof.quiet_hours_end if prof else "07:00"

            if is_in_quiet_hours(local_now, q_start, q_end):
                reminder.remind_at_utc = next_quiet_hours_end_utc(local_now, q_start, q_end)
                reminder.updated_at = current
                stats["deferred_quiet_hours"] += 1
                log_event(
                    "reminder_deferred_quiet_hours",
                    reminder_id=reminder.id,
                    user_id=reminder.user_id,
                    outcome="deferred",
                )
                continue

            delivered = False
            try:
                delivered = bool(sender(reminder.user_id, reminder.id, reminder.title))
            except Exception:
                delivered = False

            if delivered:
                new_deliveries.append(
                    NotificationDelivery(
                        id=f"dlv_{uuid.uuid4().hex[:16]}",
                        reminder_id=reminder.id,
                        user_id=reminder.user_id,
                        scheduled_for_utc=scheduled_for,
                        status="sent",
                        delivered_at_utc=current,
                    )
                )
                sent_keys.add((reminder.id, scheduled_for))
                if reminder.recurrence == "daily":
                    reminder.remind_at_utc = scheduled_for + timedelta(days=1)
                    reminder.status = "scheduled"
                elif reminder.recurrence == "weekly":
                    reminder.remind_at_utc = scheduled_for + timedelta(days=7)
                    reminder.status = "scheduled"
                else:
                    reminder.status = "sent"
                reminder.retry_count = 0
                reminder.next_retry_at_utc = None
                reminder.updated_at = current
                stats["sent"] += 1
                log_event(
                    "reminder_sent",
                    reminder_id=reminder.id,
                    user_id=reminder.user_id,
                    outcome="sent",
                )
            else:
                reminder.retry_count += 1
                if reminder.retry_count >= reminder.max_retries:
                    reminder.status = "failed"
                    reminder.next_retry_at_utc = None
                    new_deliveries.append(
                        NotificationDelivery(
                            id=f"dlv_{uuid.uuid4().hex[:16]}",
                            reminder_id=reminder.id,
                            user_id=reminder.user_id,
                            scheduled_for_utc=scheduled_for,
                            status="failed",
                            delivered_at_utc=current,
                            error_code="delivery_retries_exhausted",
                        )
                    )
                    stats["failed"] += 1
                else:
                    backoff_minutes = 5 * (2 ** (reminder.retry_count - 1))
                    reminder.next_retry_at_utc = current + timedelta(minutes=backoff_minutes)
                    stats["retried"] += 1
                reminder.updated_at = current

        if new_deliveries:
            db.add_all(new_deliveries)
        db.flush()
        return stats


class ReminderScheduler:
    """APScheduler wrapper backed by persistent database reminder records."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        sender: NotificationSender,
        poll_interval_seconds: int = 30,
    ) -> None:
        self._session_factory = session_factory
        self._sender = sender
        self._service = ReminderService()
        self._poll_interval = poll_interval_seconds
        self._scheduler = BackgroundScheduler(timezone=UTC)

    def run_tick(self, now_utc: datetime | None = None) -> dict[str, int]:
        with transaction_scope(self._session_factory) as db:
            return self._service.dispatch_due_reminders(db, sender=self._sender, now_utc=now_utc)

    def start(self) -> None:
        if not self._scheduler.running:
            self._scheduler.add_job(
                self.run_tick,
                "interval",
                seconds=self._poll_interval,
                id="mitt_ai_reminder_recovery",
                replace_existing=True,
                coalesce=True,
                max_instances=1,
            )
            self._scheduler.start()

    def shutdown(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)

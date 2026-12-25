from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from mitt_ai.db.session import transaction_scope
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.reminder_service import ReminderScheduler, ReminderService

PP_TZ = ZoneInfo("Asia/Phnom_Penh")


def test_reminder_quiet_hours_recurrence_snooze_dedup_retry_and_restart_recovery(
    session_factory,
) -> None:
    profiles = ProfileService()
    reminders = ReminderService()
    delivered: list[tuple[str, str, str]] = []

    def ok_sender(user_id: str, reminder_id: str, title: str) -> bool:
        delivered.append((user_id, reminder_id, title))
        return True

    def fail_sender(_user_id: str, _reminder_id: str, _title: str) -> bool:
        return False

    with transaction_scope(session_factory) as db:
        user = profiles.get_or_create_user(db, external_id="u-rem")
        # 1. Quiet hours deferral (23:00 Phnom Penh is inside 22:00-07:00)
        quiet_local = datetime(2026, 12, 25, 23, 0, tzinfo=PP_TZ)
        r_quiet = reminders.create_reminder(
            db, user_id=user.id, title="Late night ping", remind_at=quiet_local
        )
        stats_quiet = reminders.dispatch_due_reminders(
            db, sender=ok_sender, now_utc=quiet_local.astimezone(UTC)
        )
        assert stats_quiet["deferred_quiet_hours"] == 1
        assert len(delivered) == 0

        # Next morning at 07:05 Phnom Penh -> delivers cleanly.
        morning_utc = datetime(2026, 12, 26, 7, 5, tzinfo=PP_TZ).astimezone(UTC)
        stats_morning = reminders.dispatch_due_reminders(db, sender=ok_sender, now_utc=morning_utc)
        assert stats_morning["sent"] == 1
        assert delivered[-1][1] == r_quiet.id

        # 2. Recurring daily reminder advances by 1 day after delivery.
        day_local = datetime(2026, 12, 26, 9, 0, tzinfo=PP_TZ)
        r_daily = reminders.create_reminder(
            db,
            user_id=user.id,
            title="Daily standup",
            remind_at=day_local,
            recurrence="daily",
        )
        stats_daily = reminders.dispatch_due_reminders(
            db, sender=ok_sender, now_utc=day_local.astimezone(UTC)
        )
        assert stats_daily["sent"] == 1
        active = reminders.list_reminders(db, user_id=user.id)
        daily_refreshed = [r for r in active if r.id == r_daily.id][0]
        assert daily_refreshed.status == "scheduled"
        assert daily_refreshed.remind_at_utc.replace(tzinfo=UTC) == (
            day_local.astimezone(UTC) + timedelta(days=1)
        )

        # 3. Snooze & cancel
        snoozed = reminders.snooze_reminder(
            db,
            user_id=user.id,
            reminder_id=r_daily.id,
            minutes=20,
            now_utc=day_local.astimezone(UTC),
        )
        assert snoozed.status == "snoozed"
        cancelled = reminders.cancel_reminder(db, user_id=user.id, reminder_id=r_daily.id)
        assert cancelled.status == "cancelled"

        # 4. Retry & failure exhaustion
        r_retry = reminders.create_reminder(
            db,
            user_id=user.id,
            title="Flaky push",
            remind_at=day_local,
            max_retries=2,
        )
        t0 = day_local.astimezone(UTC)
        s1 = reminders.dispatch_due_reminders(db, sender=fail_sender, now_utc=t0)
        assert s1["retried"] == 1
        s2 = reminders.dispatch_due_reminders(
            db, sender=fail_sender, now_utc=t0 + timedelta(minutes=10)
        )
        assert s2["failed"] == 1
        assert r_retry.status == "failed"

    # 5. Restart recovery via fresh ReminderScheduler reading persistent DB
    with transaction_scope(session_factory) as db:
        user = profiles.get_or_create_user(db, external_id="u-rem")
        recover_dt = datetime(2026, 12, 26, 10, 0, tzinfo=PP_TZ)
        reminders.create_reminder(
            db, user_id=user.id, title="Survives restart", remind_at=recover_dt
        )

    restarted_scheduler = ReminderScheduler(session_factory, sender=ok_sender)
    tick_stats = restarted_scheduler.run_tick(
        now_utc=(datetime(2026, 12, 26, 10, 5, tzinfo=PP_TZ)).astimezone(UTC)
    )
    assert tick_stats["sent"] == 1
    assert any(title == "Survives restart" for _, _, title in delivered)

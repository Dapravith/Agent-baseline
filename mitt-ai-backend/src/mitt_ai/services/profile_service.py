from __future__ import annotations

import re
import uuid
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from mitt_ai.core.cache import ProfileSnapshot, ScopedTTLCache
from mitt_ai.core.errors import NotFoundError, ValidationDomainError
from mitt_ai.db.models import User, UserProfile, utcnow

_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")
_ALLOWED_LANGUAGES = frozenset({"en", "km", "mixed"})


class ProfileService:
    """Manages users, profiles, timezone, language, quiet hours, and memory consent."""

    def __init__(self, cache: ScopedTTLCache[ProfileSnapshot] | None = None) -> None:
        self.cache = cache

    def get_or_create_user(
        self,
        db: Session,
        *,
        external_id: str,
        telegram_user_id: int | None = None,
        display_name: str = "User",
        default_timezone: str = "Asia/Phnom_Penh",
    ) -> User:
        user: User | None = None
        if telegram_user_id is not None:
            user = db.execute(
                select(User).where(User.telegram_user_id == telegram_user_id)
            ).scalar_one_or_none()
        if user is None:
            user = db.execute(
                select(User).where(User.external_id == external_id)
            ).scalar_one_or_none()

        if user is not None:
            if user.profile is None:
                self._create_default_profile(db, user.id, display_name, default_timezone)
            return user

        user = User(
            id=f"usr_{uuid.uuid4().hex[:12]}",
            telegram_user_id=telegram_user_id,
            external_id=external_id,
            is_active=True,
            created_at=utcnow(),
        )
        db.add(user)
        db.flush()
        self._create_default_profile(db, user.id, display_name, default_timezone)
        return user

    def _create_default_profile(
        self,
        db: Session,
        user_id: str,
        display_name: str,
        default_timezone: str,
    ) -> UserProfile:
        profile = UserProfile(
            id=f"prf_{uuid.uuid4().hex[:12]}",
            user_id=user_id,
            display_name=display_name.strip() or "User",
            preferred_language="en",
            timezone=default_timezone,
            quiet_hours_start="22:00",
            quiet_hours_end="07:00",
            memory_consent=True,
            updated_at=utcnow(),
        )
        db.add(profile)
        db.flush()
        return profile

    def get_profile(self, db: Session, user_id: str) -> UserProfile:
        profile = db.execute(
            select(UserProfile).where(UserProfile.user_id == user_id)
        ).scalar_one_or_none()
        if profile is None:
            raise NotFoundError(f"Profile not found for user {user_id!r}.")
        return profile

    def get_profile_snapshot(self, db: Session, user_id: str) -> ProfileSnapshot:
        """Projected 1-row profile lookup backed by user-scoped TTL cache (no SELECT *)."""
        if self.cache is not None:
            cached = self.cache.get(user_id, scope="profile")
            if cached is not None:
                return cached

        row = db.execute(
            select(
                UserProfile.user_id,
                UserProfile.display_name,
                UserProfile.preferred_language,
                UserProfile.timezone,
                UserProfile.quiet_hours_start,
                UserProfile.quiet_hours_end,
                UserProfile.memory_consent,
            )
            .where(UserProfile.user_id == user_id)
            .limit(1)
        ).one_or_none()
        if row is None:
            raise NotFoundError(f"Profile not found for user {user_id!r}.")

        snap = ProfileSnapshot(
            user_id=row.user_id,
            display_name=row.display_name,
            preferred_language=row.preferred_language,
            timezone=row.timezone,
            quiet_hours_start=row.quiet_hours_start,
            quiet_hours_end=row.quiet_hours_end,
            memory_consent=bool(row.memory_consent),
        )
        if self.cache is not None:
            self.cache.set(user_id, snap, scope="profile")
        return snap

    def update_profile(
        self,
        db: Session,
        user_id: str,
        *,
        display_name: str | None = None,
        preferred_language: str | None = None,
        timezone_name: str | None = None,
        quiet_hours_start: str | None = None,
        quiet_hours_end: str | None = None,
        memory_consent: bool | None = None,
    ) -> UserProfile:
        profile = self.get_profile(db, user_id)

        if display_name is not None:
            cleaned = display_name.strip()
            if not cleaned or len(cleaned) > 120:
                raise ValidationDomainError("display_name must be 1..120 characters.")
            profile.display_name = cleaned

        if preferred_language is not None:
            lang = preferred_language.strip().lower()
            if lang not in _ALLOWED_LANGUAGES:
                raise ValidationDomainError(
                    f"preferred_language must be one of {sorted(_ALLOWED_LANGUAGES)}."
                )
            profile.preferred_language = lang

        if timezone_name is not None:
            try:
                ZoneInfo(timezone_name)
            except Exception as exc:
                raise ValidationDomainError(f"Invalid timezone: {timezone_name!r}.") from exc
            profile.timezone = timezone_name

        if quiet_hours_start is not None:
            if not _HHMM_RE.match(quiet_hours_start):
                raise ValidationDomainError("quiet_hours_start must use HH:MM 24h format.")
            profile.quiet_hours_start = quiet_hours_start

        if quiet_hours_end is not None:
            if not _HHMM_RE.match(quiet_hours_end):
                raise ValidationDomainError("quiet_hours_end must use HH:MM 24h format.")
            profile.quiet_hours_end = quiet_hours_end

        if memory_consent is not None:
            profile.memory_consent = bool(memory_consent)

        profile.updated_at = utcnow()
        db.flush()
        if self.cache is not None:
            self.cache.invalidate_user(user_id)
        return profile

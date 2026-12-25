from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from mitt_ai.core.cache import ProfileSnapshot, ScopedTTLCache
from mitt_ai.core.errors import NotFoundError, ValidationDomainError
from mitt_ai.db.models import (
    ConversationMessage,
    ConversationSession,
    ConversationSummary,
    MemoryItem,
    UserProfile,
    utcnow,
)

ALLOWED_MEMORY_CATEGORIES = frozenset({"preference", "fact", "project", "routine"})
_EMOTION_WORDS_RE = re.compile(
    r"\b(?:tired|sad|angry|anxious|stressed|depressed|lonely|overwhelmed|exhausted|happy)\b|ហត់|តានតឹង|ពិបាកចិត្ត",
    re.IGNORECASE,
)
_EXPLICIT_REMEMBER_PATTERNS = (
    re.compile(r"^\s*remember\s+(?:that\s+)?(.+)$", re.IGNORECASE),
    re.compile(r"^\s*សូមចងចាំ(?:ថា)?\s*(.+)$"),
)
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u1780-\u17ff]+", re.IGNORECASE)


@dataclass(frozen=True)
class MessageProjection:
    role: str
    content: str
    created_at: datetime


@dataclass(frozen=True)
class RankedMemory:
    id: str
    category: str
    key: str
    content: str
    importance: int
    project: str | None
    score: float


def _normalize_content(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _content_hash(category: str, content: str) -> str:
    raw = f"{category}:{_normalize_content(content)}".encode()
    return hashlib.sha256(raw).hexdigest()


def _tokenize(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text) if len(tok) >= 2}


class MemoryService:
    """Manages conversation history, summaries, and ranked consent-gated long-term memory.

    Inferred user emotions are never persisted as long-term memory items.
    """

    def __init__(self, cache: ScopedTTLCache[ProfileSnapshot] | None = None) -> None:
        self.cache = cache

    def get_or_create_session(
        self,
        db: Session,
        *,
        user_id: str,
        channel: str = "api",
        session_id: str | None = None,
    ) -> ConversationSession:
        if session_id:
            existing = db.execute(
                select(ConversationSession).where(
                    ConversationSession.id == session_id,
                    ConversationSession.user_id == user_id,
                )
            ).scalar_one_or_none()
            if existing is not None:
                return existing

        latest = db.execute(
            select(ConversationSession)
            .where(
                ConversationSession.user_id == user_id,
                ConversationSession.channel == channel,
            )
            .order_by(ConversationSession.updated_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        if latest is not None and session_id is None:
            return latest

        session = ConversationSession(
            id=session_id or f"ses_{uuid.uuid4().hex[:12]}",
            user_id=user_id,
            channel=channel,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        db.add(session)
        db.flush()
        return session

    def append_message(
        self,
        db: Session,
        *,
        session_id: str,
        user_id: str,
        role: str,
        content: str,
        expires_at: datetime | None = None,
    ) -> ConversationMessage:
        if role not in {"user", "assistant"}:
            raise ValidationDomainError(f"Unsupported conversation role: {role!r}.")
        msg = ConversationMessage(
            id=f"msg_{uuid.uuid4().hex[:16]}",
            session_id=session_id,
            user_id=user_id,
            role=role,
            content=content.strip(),
            is_deleted=False,
            expires_at=expires_at,
            created_at=utcnow(),
        )
        db.add(msg)
        db.flush()
        return msg

    def get_recent_messages(
        self,
        db: Session,
        *,
        session_id: str,
        user_id: str,
        limit: int = 10,
        now_utc: datetime | None = None,
    ) -> list[ConversationMessage]:
        current = (now_utc or utcnow()).astimezone(UTC)
        rows = (
            db.execute(
                select(ConversationMessage)
                .where(
                    ConversationMessage.session_id == session_id,
                    ConversationMessage.user_id == user_id,
                    ConversationMessage.is_deleted.is_(False),
                    or_(
                        ConversationMessage.expires_at.is_(None),
                        ConversationMessage.expires_at > current,
                    ),
                )
                .order_by(ConversationMessage.created_at.desc())
                .limit(limit)
            )
            .scalars()
            .all()
        )
        return list(reversed(rows))

    def get_recent_messages_projected(
        self,
        db: Session,
        *,
        session_id: str,
        user_id: str,
        limit: int = 10,
        now_utc: datetime | None = None,
    ) -> list[MessageProjection]:
        """Projected, bounded chronological recent-message retrieval excluding deleted/expired rows."""
        current = (now_utc or utcnow()).astimezone(UTC)
        rows = db.execute(
            select(
                ConversationMessage.role,
                ConversationMessage.content,
                ConversationMessage.created_at,
            )
            .where(
                ConversationMessage.user_id == user_id,
                ConversationMessage.session_id == session_id,
                ConversationMessage.is_deleted.is_(False),
                or_(
                    ConversationMessage.expires_at.is_(None),
                    ConversationMessage.expires_at > current,
                ),
            )
            .order_by(ConversationMessage.created_at.desc())
            .limit(limit)
        ).all()
        chronological = [
            MessageProjection(role=r.role, content=r.content, created_at=r.created_at)
            for r in reversed(rows)
        ]
        deduped: list[MessageProjection] = []
        for item in chronological:
            if deduped and deduped[-1].role == item.role and deduped[-1].content == item.content:
                continue
            deduped.append(item)
        return deduped

    def save_summary(
        self,
        db: Session,
        *,
        session_id: str,
        user_id: str,
        summary_text: str,
        covered_until: datetime | None = None,
    ) -> ConversationSummary:
        summary = ConversationSummary(
            id=f"sum_{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            user_id=user_id,
            summary_text=summary_text.strip(),
            covered_until=(covered_until or utcnow()).astimezone(UTC),
            created_at=utcnow(),
        )
        db.add(summary)
        db.flush()
        return summary

    def get_latest_summary(
        self,
        db: Session,
        *,
        session_id: str,
        user_id: str,
    ) -> str | None:
        row = db.execute(
            select(ConversationSummary.summary_text)
            .where(
                ConversationSummary.user_id == user_id,
                ConversationSummary.session_id == session_id,
            )
            .order_by(ConversationSummary.created_at.desc())
            .limit(1)
        ).one_or_none()
        return row.summary_text if row is not None else None

    def save_memory(
        self,
        db: Session,
        *,
        user_id: str,
        category: str,
        key: str,
        content: str,
        importance: int = 1,
        project: str | None = None,
        is_confirmed: bool = True,
        is_sensitive: bool = False,
        expires_at: datetime | None = None,
    ) -> MemoryItem:
        consent = db.execute(
            select(UserProfile.memory_consent).where(UserProfile.user_id == user_id).limit(1)
        ).scalar_one_or_none()
        if consent is False:
            raise ValidationDomainError("Memory storage is disabled by user consent settings.")

        cat = category.strip().lower()
        if cat not in ALLOWED_MEMORY_CATEGORIES:
            raise ValidationDomainError(
                f"Memory category {category!r} is not allowed. "
                f"Allowed: {sorted(ALLOWED_MEMORY_CATEGORIES)}."
            )
        cleaned = content.strip()
        if not cleaned or len(cleaned) > 500:
            raise ValidationDomainError("Memory content must be 1..500 characters.")

        digest = _content_hash(cat, cleaned)
        existing = db.execute(
            select(MemoryItem).where(
                MemoryItem.user_id == user_id,
                MemoryItem.content_hash == digest,
            )
        ).scalar_one_or_none()
        if existing is not None:
            existing.is_deleted = False
            existing.key = key.strip() or existing.key
            existing.content = cleaned
            existing.importance = max(existing.importance, importance)
            existing.project = project if project is not None else existing.project
            existing.is_confirmed = is_confirmed
            existing.is_sensitive = is_sensitive
            existing.expires_at = expires_at
            existing.updated_at = utcnow()
            db.flush()
            return existing

        item = MemoryItem(
            id=f"mem_{uuid.uuid4().hex[:12]}",
            user_id=user_id,
            category=cat,
            key=key.strip()[:120] or cat,
            content=cleaned,
            content_hash=digest,
            importance=max(1, min(importance, 5)),
            project=project.strip() if project else None,
            is_confirmed=is_confirmed,
            is_sensitive=is_sensitive,
            expires_at=expires_at,
            is_deleted=False,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        db.add(item)
        db.flush()
        return item

    def retrieve_relevant_memories(
        self,
        db: Session,
        *,
        user_id: str,
        query_text: str,
        memory_consent: bool = True,
        project: str | None = None,
        limit: int = 5,
        allow_sensitive: bool = False,
        now_utc: datetime | None = None,
    ) -> list[RankedMemory]:
        """Rank authorized, confirmed, non-expired, non-deleted memories using projected columns."""
        if not memory_consent:
            return []
        current = (now_utc or utcnow()).astimezone(UTC)
        candidate_limit = max(limit * 6, 25)
        stmt = (
            select(
                MemoryItem.id,
                MemoryItem.category,
                MemoryItem.key,
                MemoryItem.content,
                MemoryItem.importance,
                MemoryItem.project,
                MemoryItem.updated_at,
            )
            .where(
                MemoryItem.user_id == user_id,
                MemoryItem.is_deleted.is_(False),
                MemoryItem.is_confirmed.is_(True),
                or_(MemoryItem.expires_at.is_(None), MemoryItem.expires_at > current),
            )
            .order_by(MemoryItem.importance.desc(), MemoryItem.updated_at.desc())
            .limit(candidate_limit)
        )
        if not allow_sensitive:
            stmt = stmt.where(MemoryItem.is_sensitive.is_(False))

        rows = db.execute(stmt).all()
        if not rows:
            return []

        q_tokens = _tokenize(query_text)
        proj_lower = project.strip().lower() if project else None
        ranked: list[RankedMemory] = []

        for r in rows:
            m_tokens = _tokenize(f"{r.key} {r.content} {r.project or ''}")
            overlap = len(q_tokens & m_tokens) if q_tokens else 0
            pref_boost = 1.5 if r.category == "preference" else 0.0
            proj_boost = 2.0 if proj_lower and (r.project or "").lower() == proj_lower else 0.0
            imp_score = float(r.importance) * 0.8
            updated = r.updated_at
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=UTC)
            age_days = max(0.0, (current - updated).total_seconds() / 86400.0)
            recency_score = 1.0 / (1.0 + age_days * 0.1)
            score = (overlap * 3.0) + pref_boost + proj_boost + imp_score + recency_score

            # Exclude completely unrelated non-preference memories when query has specific tokens.
            if q_tokens and overlap == 0 and r.category != "preference" and proj_boost == 0.0 and r.importance < 3:
                continue

            ranked.append(
                RankedMemory(
                    id=r.id,
                    category=r.category,
                    key=r.key,
                    content=r.content,
                    importance=r.importance,
                    project=r.project,
                    score=round(score, 4),
                )
            )

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:limit]

    def extract_explicit_memory(self, text: str) -> tuple[str, str, str] | None:
        """Extract explicit user-requested memory; never extracts inferred emotional states."""
        for pattern in _EXPLICIT_REMEMBER_PATTERNS:
            match = pattern.match(text.strip())
            if not match:
                continue
            fact = match.group(1).strip().rstrip(".")
            if not fact:
                return None
            if _EMOTION_WORDS_RE.search(fact) and len(fact.split()) <= 6:
                return None
            lower = fact.lower()
            if "prefer" in lower or "like" in lower or "language" in lower:
                category = "preference"
            elif "project" in lower or "bpc" in lower or "work" in lower:
                category = "project"
            else:
                category = "fact"
            key = "_".join(re.findall(r"[a-z0-9]+", lower)[:4]) or "note"
            return category, key, fact
        return None

    def list_memories(
        self,
        db: Session,
        *,
        user_id: str,
        category: str | None = None,
        query: str | None = None,
        limit: int = 50,
        now_utc: datetime | None = None,
    ) -> list[MemoryItem]:
        current = (now_utc or utcnow()).astimezone(UTC)
        stmt = select(MemoryItem).where(
            MemoryItem.user_id == user_id,
            MemoryItem.is_deleted.is_(False),
            or_(MemoryItem.expires_at.is_(None), MemoryItem.expires_at > current),
        )
        if category:
            stmt = stmt.where(MemoryItem.category == category.strip().lower())
        items = list(
            db.execute(stmt.order_by(MemoryItem.updated_at.desc()).limit(limit)).scalars().all()
        )
        if query:
            q = query.strip().lower()
            items = [
                m for m in items if q in m.content.lower() or q in m.key.lower() or q in m.category
            ]
        return items

    def correct_memory(
        self,
        db: Session,
        *,
        user_id: str,
        memory_id: str,
        new_content: str,
    ) -> MemoryItem:
        item = db.execute(
            select(MemoryItem).where(
                MemoryItem.id == memory_id,
                MemoryItem.user_id == user_id,
                MemoryItem.is_deleted.is_(False),
            )
        ).scalar_one_or_none()
        if item is None:
            raise NotFoundError(f"Memory {memory_id!r} not found.")
        cleaned = new_content.strip()
        if not cleaned or len(cleaned) > 500:
            raise ValidationDomainError("Memory content must be 1..500 characters.")
        item.content = cleaned
        item.content_hash = _content_hash(item.category, cleaned)
        item.updated_at = utcnow()
        db.flush()
        if self.cache is not None:
            self.cache.invalidate_user(user_id)
        return item

    def delete_memory(
        self,
        db: Session,
        *,
        user_id: str,
        memory_id: str | None = None,
        query: str | None = None,
        delete_all: bool = False,
    ) -> int:
        stmt = select(MemoryItem).where(
            MemoryItem.user_id == user_id,
            MemoryItem.is_deleted.is_(False),
        )
        if memory_id:
            stmt = stmt.where(MemoryItem.id == memory_id)
        items = list(db.execute(stmt).scalars().all())
        if query and not delete_all and not memory_id:
            q = query.strip().lower()
            items = [m for m in items if q in m.content.lower() or q in m.key.lower()]

        for item in items:
            db.delete(item)
        db.flush()
        if self.cache is not None:
            self.cache.invalidate_user(user_id)
        return len(items)

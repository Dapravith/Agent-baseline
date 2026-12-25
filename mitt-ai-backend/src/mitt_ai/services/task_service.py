from __future__ import annotations

import base64
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from mitt_ai.core.errors import (
    ConfirmationError,
    ConflictError,
    NotFoundError,
    UnauthorizedError,
    ValidationDomainError,
)
from mitt_ai.db.models import PendingConfirmation, Task, utcnow
from mitt_ai.services.audit_service import AuditService

_ACTION_PATTERNS = (
    re.compile(
        r"\b(?:need to|have to|must|i should|remind me to|plan to|add task(?:\s+to)?)\s+([^.?!]+)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:ខ្ញុំត្រូវ|ត្រូវតែ|បន្ថែមការងារ)\s*([^.?!។]+)"),
)
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_TIME_RE = re.compile(r"\bat\s+([01]?\d|2[0-3]):([0-5]\d)\b", re.IGNORECASE)
_PRIORITY_RE = re.compile(r"\b(high|medium|low)\s+priority\b|\bpriority\s*[:=]\s*(high|medium|low)\b", re.IGNORECASE)
_PROJECT_RE = re.compile(r"#([A-Za-z0-9_-]{2,40})|\bproject\s+([A-Za-z0-9_-]{2,40})\b", re.IGNORECASE)
_ALLOWED_PRIORITIES = frozenset({"low", "medium", "high"})


def normalize_title(title: str) -> str:
    return " ".join(title.strip().lower().split())


def canonical_action_hash(action_type: str, payload: dict) -> str:
    encoded = json.dumps(
        {"action_type": action_type, "payload": payload},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class TaskSummary:
    id: str
    title: str
    due_date: str | None
    due_time: str | None
    priority: str | None
    project: str | None
    status: str


@dataclass(frozen=True)
class PaginatedTasks:
    items: list[TaskSummary]
    next_cursor: str | None
    has_more: bool


def _encode_cursor(created_at: datetime, task_id: str) -> str:
    payload = json.dumps({"ts": created_at.isoformat(), "id": task_id}).encode()
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, str]:
    try:
        raw = json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")).decode())
        return datetime.fromisoformat(raw["ts"]), str(raw["id"])
    except Exception as exc:
        raise ValidationDomainError("Invalid pagination cursor.") from exc


@dataclass(frozen=True)
class ExtractedTaskDraft:
    title: str
    due_date: str | None = None
    due_time: str | None = None
    priority: str | None = None
    project: str | None = None

    def to_payload(self) -> dict[str, str | None]:
        return {
            "title": self.title,
            "due_date": self.due_date,
            "due_time": self.due_time,
            "priority": self.priority,
            "project": self.project,
        }


def extract_task_from_text(
    text: str,
    *,
    now_utc: datetime | None = None,
    timezone_name: str = "Asia/Phnom_Penh",
) -> ExtractedTaskDraft | None:
    """Extract a task draft from English or Khmer natural language without inventing fields."""
    match = None
    for pattern in _ACTION_PATTERNS:
        match = pattern.search(text)
        if match:
            break
    if not match:
        return None

    raw_title = match.group(1).strip().rstrip(".?!។")
    # Remove explicit metadata tags from title cleanly.
    raw_title = _TIME_RE.sub("", raw_title)
    raw_title = _PRIORITY_RE.sub("", raw_title)
    raw_title = re.sub(r"#([A-Za-z0-9_-]{2,40})", "", raw_title)
    raw_title = re.sub(r"\b(?:tomorrow|today)\b", "", raw_title, flags=re.IGNORECASE)
    raw_title = " ".join(raw_title.split()).strip(" ,.-")
    if not raw_title:
        return None
    title = raw_title[0].upper() + raw_title[1:] if raw_title[0].isascii() else raw_title

    tz = ZoneInfo(timezone_name)
    local_today = (now_utc or utcnow()).astimezone(tz).date()

    due_date: str | None = None
    iso_match = _ISO_DATE_RE.search(text)
    if iso_match:
        due_date = iso_match.group(1)
    elif re.search(r"\btomorrow\b|ថ្ងៃស្អែក", text, re.IGNORECASE):
        due_date = (local_today + timedelta(days=1)).isoformat()
    elif re.search(r"\btoday\b|ថ្ងៃនេះ", text, re.IGNORECASE):
        due_date = local_today.isoformat()

    due_time: str | None = None
    time_match = _TIME_RE.search(text)
    if time_match:
        due_time = f"{int(time_match.group(1)):02d}:{time_match.group(2)}"

    priority: str | None = None
    prio_match = _PRIORITY_RE.search(text)
    if prio_match:
        priority = (prio_match.group(1) or prio_match.group(2) or "").lower() or None

    project: str | None = None
    proj_match = _PROJECT_RE.search(text)
    if proj_match:
        project = proj_match.group(1) or proj_match.group(2)

    return ExtractedTaskDraft(
        title=title,
        due_date=due_date,
        due_time=due_time,
        priority=priority,
        project=project,
    )


class TaskService:
    """Manages tasks, duplicate prevention, optimistic locking, and two-phase confirmations."""

    def __init__(self, audit_service: AuditService | None = None) -> None:
        self.audit = audit_service or AuditService()

    def create_confirmation(
        self,
        db: Session,
        *,
        user_id: str,
        action_type: str,
        payload: dict,
        ttl_seconds: int = 300,
        now_utc: datetime | None = None,
    ) -> PendingConfirmation:
        current = (now_utc or utcnow()).astimezone(UTC)
        action_hash = canonical_action_hash(action_type, payload)
        conf = PendingConfirmation(
            id=f"cnf_{uuid.uuid4().hex[:16]}",
            user_id=user_id,
            action_type=action_type,
            payload_json=json.dumps(payload, sort_keys=True, ensure_ascii=False),
            action_hash=action_hash,
            status="pending",
            expires_at=current + timedelta(seconds=ttl_seconds),
            created_at=current,
        )
        db.add(conf)
        db.flush()
        self.audit.record_audit(
            db,
            user_id=user_id,
            action=f"confirmation.created:{action_type}",
            action_hash=action_hash,
            outcome="pending",
        )
        return conf

    def confirm_task_creation(
        self,
        db: Session,
        *,
        user_id: str,
        confirmation_id: str,
        idempotency_key: str,
        now_utc: datetime | None = None,
    ) -> Task:
        if not idempotency_key or not idempotency_key.strip():
            raise ValidationDomainError("idempotency_key is required.")

        # Idempotent replay check before consuming token.
        existing_idem = db.execute(
            select(Task).where(
                Task.user_id == user_id,
                Task.idempotency_key == idempotency_key.strip(),
            )
        ).scalar_one_or_none()
        if existing_idem is not None:
            self.audit.record_audit(
                db,
                user_id=user_id,
                action="task.confirm",
                idempotency_key=idempotency_key,
                outcome="idempotent_replay",
            )
            return existing_idem

        conf = db.execute(
            select(PendingConfirmation).where(PendingConfirmation.id == confirmation_id)
        ).scalar_one_or_none()
        if conf is None:
            raise ConfirmationError("Confirmation token not found.", code="confirmation_not_found")
        if conf.user_id != user_id:
            self.audit.record_audit(
                db,
                user_id=user_id,
                action="task.confirm",
                action_hash=conf.action_hash,
                idempotency_key=idempotency_key,
                outcome="rejected",
                error_code="principal_mismatch",
            )
            raise UnauthorizedError("Confirmation token does not belong to this user.")
        if conf.action_type != "create_task":
            raise ConfirmationError(
                f"Unexpected confirmation action_type: {conf.action_type!r}.",
                code="invalid_action_type",
            )
        if conf.status != "pending":
            raise ConfirmationError(
                f"Confirmation token is already {conf.status}.", code="confirmation_not_pending"
            )

        current = (now_utc or utcnow()).astimezone(UTC)
        exp = conf.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=UTC)
        if current > exp:
            conf.status = "expired"
            db.flush()
            self.audit.record_audit(
                db,
                user_id=user_id,
                action="task.confirm",
                action_hash=conf.action_hash,
                idempotency_key=idempotency_key,
                outcome="rejected",
                error_code="confirmation_expired",
            )
            raise ConfirmationError("Confirmation token has expired.", code="confirmation_expired")

        payload = json.loads(conf.payload_json)
        expected_hash = canonical_action_hash(conf.action_type, payload)
        if expected_hash != conf.action_hash:
            raise ConfirmationError("Confirmation payload integrity check failed.", code="hash_mismatch")

        conf.status = "confirmed"
        task = self.create_task(
            db,
            user_id=user_id,
            title=payload["title"],
            due_date=payload.get("due_date"),
            due_time=payload.get("due_time"),
            priority=payload.get("priority"),
            project=payload.get("project"),
            idempotency_key=idempotency_key.strip(),
        )
        self.audit.record_audit(
            db,
            user_id=user_id,
            action="task.confirm",
            action_hash=conf.action_hash,
            idempotency_key=idempotency_key,
            outcome="committed",
        )
        return task

    def cancel_confirmation(
        self,
        db: Session,
        *,
        user_id: str,
        confirmation_id: str,
    ) -> PendingConfirmation:
        conf = db.execute(
            select(PendingConfirmation).where(PendingConfirmation.id == confirmation_id)
        ).scalar_one_or_none()
        if conf is None:
            raise ConfirmationError("Confirmation token not found.", code="confirmation_not_found")
        if conf.user_id != user_id:
            raise UnauthorizedError("Confirmation token does not belong to this user.")
        if conf.status != "pending":
            raise ConfirmationError(
                f"Confirmation token is already {conf.status}.", code="confirmation_not_pending"
            )
        conf.status = "cancelled"
        db.flush()
        self.audit.record_audit(
            db,
            user_id=user_id,
            action="confirmation.cancelled",
            action_hash=conf.action_hash,
            outcome="cancelled",
        )
        return conf

    def create_task(
        self,
        db: Session,
        *,
        user_id: str,
        title: str,
        due_date: str | None = None,
        due_time: str | None = None,
        priority: str | None = None,
        project: str | None = None,
        idempotency_key: str | None = None,
    ) -> Task:
        cleaned = title.strip()
        if not cleaned or len(cleaned) > 300:
            raise ValidationDomainError("Task title must be 1..300 characters.")
        if priority is not None:
            priority = priority.strip().lower()
            if priority not in _ALLOWED_PRIORITIES:
                raise ValidationDomainError(f"Priority must be one of {sorted(_ALLOWED_PRIORITIES)}.")

        if idempotency_key:
            existing_idem = db.execute(
                select(Task).where(
                    Task.user_id == user_id,
                    Task.idempotency_key == idempotency_key,
                )
            ).scalar_one_or_none()
            if existing_idem is not None:
                return existing_idem

        norm = normalize_title(cleaned)
        duplicate = db.execute(
            select(Task).where(
                Task.user_id == user_id,
                Task.normalized_title == norm,
                Task.due_date == due_date,
                Task.status == "pending",
            )
        ).scalar_one_or_none()
        if duplicate is not None:
            raise ConflictError("An identical pending task already exists for this date.")

        task = Task(
            id=f"tsk_{uuid.uuid4().hex[:12]}",
            user_id=user_id,
            title=cleaned,
            normalized_title=norm,
            due_date=due_date,
            due_time=due_time,
            priority=priority,
            project=project.strip() if project else None,
            status="pending",
            idempotency_key=idempotency_key,
            version=1,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        db.add(task)
        db.flush()
        return task

    def get_task(self, db: Session, *, user_id: str, task_id: str) -> Task:
        task = db.execute(
            select(Task).where(Task.id == task_id, Task.user_id == user_id)
        ).scalar_one_or_none()
        if task is None:
            raise NotFoundError(f"Task {task_id!r} not found.")
        return task

    def list_tasks(
        self,
        db: Session,
        *,
        user_id: str,
        status: str | None = None,
        due_date: str | None = None,
        project: str | None = None,
        priority: str | None = None,
        overdue_before: str | None = None,
        limit: int = 100,
    ) -> list[Task]:
        stmt = select(Task).where(Task.user_id == user_id)
        if status:
            stmt = stmt.where(Task.status == status)
        if due_date:
            stmt = stmt.where(Task.due_date == due_date)
        if project:
            stmt = stmt.where(Task.project == project)
        if priority:
            stmt = stmt.where(Task.priority == priority.lower())
        if overdue_before:
            stmt = stmt.where(
                Task.status == "pending",
                Task.due_date.is_not(None),
                Task.due_date < overdue_before,
            )
        return list(
            db.execute(
                stmt.order_by(Task.due_date.asc(), Task.created_at.desc()).limit(limit)
            )
            .scalars()
            .all()
        )

    def list_tasks_projected(
        self,
        db: Session,
        *,
        user_id: str,
        status: str | None = "pending",
        due_date: str | None = None,
        due_from: str | None = None,
        due_to: str | None = None,
        overdue_before: str | None = None,
        project: str | None = None,
        priority: str | None = None,
        limit: int = 10,
    ) -> list[TaskSummary]:
        """Column-projected, bounded task query using composite indexes (no SELECT *)."""
        stmt = select(
            Task.id,
            Task.title,
            Task.due_date,
            Task.due_time,
            Task.priority,
            Task.project,
            Task.status,
        ).where(Task.user_id == user_id)
        if status:
            stmt = stmt.where(Task.status == status)
        if due_date:
            stmt = stmt.where(Task.due_date == due_date)
        if due_from:
            stmt = stmt.where(Task.due_date.is_not(None), Task.due_date >= due_from)
        if due_to:
            stmt = stmt.where(Task.due_date.is_not(None), Task.due_date <= due_to)
        if overdue_before:
            stmt = stmt.where(
                Task.status == "pending",
                Task.due_date.is_not(None),
                Task.due_date < overdue_before,
            )
        if project:
            stmt = stmt.where(Task.project == project)
        if priority:
            stmt = stmt.where(Task.priority == priority.lower())

        rows = db.execute(
            stmt.order_by(Task.due_date.asc(), Task.created_at.desc()).limit(limit)
        ).all()
        return [
            TaskSummary(
                id=r.id,
                title=r.title,
                due_date=r.due_date,
                due_time=r.due_time,
                priority=r.priority,
                project=r.project,
                status=r.status,
            )
            for r in rows
        ]

    def list_tasks_paginated(
        self,
        db: Session,
        *,
        user_id: str,
        limit: int = 20,
        cursor: str | None = None,
        status: str | None = None,
        project: str | None = None,
        priority: str | None = None,
    ) -> PaginatedTasks:
        """Keyset/cursor-paginated task retrieval for complete user task browsing."""
        page_size = max(1, min(limit, 100))
        stmt = select(
            Task.id,
            Task.title,
            Task.due_date,
            Task.due_time,
            Task.priority,
            Task.project,
            Task.status,
            Task.created_at,
        ).where(Task.user_id == user_id)
        if status:
            stmt = stmt.where(Task.status == status)
        if project:
            stmt = stmt.where(Task.project == project)
        if priority:
            stmt = stmt.where(Task.priority == priority.lower())
        if cursor:
            c_ts, c_id = _decode_cursor(cursor)
            stmt = stmt.where(
                or_(
                    Task.created_at < c_ts,
                    and_(Task.created_at == c_ts, Task.id < c_id),
                )
            )
        rows = db.execute(
            stmt.order_by(Task.created_at.desc(), Task.id.desc()).limit(page_size + 1)
        ).all()
        has_more = len(rows) > page_size
        page_rows = rows[:page_size]
        next_cursor = (
            _encode_cursor(page_rows[-1].created_at, page_rows[-1].id)
            if has_more and page_rows
            else None
        )
        return PaginatedTasks(
            items=[
                TaskSummary(
                    id=r.id,
                    title=r.title,
                    due_date=r.due_date,
                    due_time=r.due_time,
                    priority=r.priority,
                    project=r.project,
                    status=r.status,
                )
                for r in page_rows
            ],
            next_cursor=next_cursor,
            has_more=has_more,
        )

    def list_active_projects(self, db: Session, *, user_id: str, limit: int = 10) -> list[str]:
        rows = db.execute(
            select(Task.project)
            .where(
                Task.user_id == user_id,
                Task.status == "pending",
                Task.project.is_not(None),
            )
            .distinct()
            .limit(limit)
        ).scalars()
        return [p for p in rows if p]

    def update_task(
        self,
        db: Session,
        *,
        user_id: str,
        task_id: str,
        expected_version: int | None = None,
        title: str | None = None,
        due_date: str | None = None,
        due_time: str | None = None,
        priority: str | None = None,
        project: str | None = None,
    ) -> Task:
        task = self.get_task(db, user_id=user_id, task_id=task_id)
        if expected_version is not None and task.version != expected_version:
            raise ConflictError(
                f"Concurrent modification detected: expected version {expected_version}, got {task.version}."
            )
        if title is not None:
            cleaned = title.strip()
            if not cleaned:
                raise ValidationDomainError("Task title must not be empty.")
            task.title = cleaned
            task.normalized_title = normalize_title(cleaned)
        if due_date is not None:
            task.due_date = due_date
        if due_time is not None:
            task.due_time = due_time
        if priority is not None:
            prio = priority.strip().lower()
            if prio not in _ALLOWED_PRIORITIES:
                raise ValidationDomainError(f"Priority must be one of {sorted(_ALLOWED_PRIORITIES)}.")
            task.priority = prio
        if project is not None:
            task.project = project.strip() or None
        task.version += 1
        task.updated_at = utcnow()
        db.flush()
        return task

    def complete_task(self, db: Session, *, user_id: str, task_id: str) -> Task:
        task = self.get_task(db, user_id=user_id, task_id=task_id)
        if task.status != "completed":
            task.status = "completed"
            task.completed_at = utcnow()
            task.version += 1
            task.updated_at = utcnow()
            db.flush()
        return task

    def delete_task(self, db: Session, *, user_id: str, task_id: str) -> None:
        task = self.get_task(db, user_id=user_id, task_id=task_id)
        db.delete(task)
        db.flush()

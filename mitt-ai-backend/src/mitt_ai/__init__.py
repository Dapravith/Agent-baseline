from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from threading import RLock
from typing import Callable
from zoneinfo import ZoneInfo

import json


PHNOM_PENH_TZ = ZoneInfo("Asia/Phnom_Penh")


@dataclass(frozen=True)
class TaskDraft:
    title: str
    due_date: str | None = None
    due_time: str | None = None
    priority: str | None = None
    draft_only: bool = True


@dataclass(frozen=True)
class DraftResponse:
    reply_text: str
    proposed_task: TaskDraft | None
    requires_confirmation: bool
    saved: bool = False


@dataclass(frozen=True)
class ApprovalToken:
    token_id: str
    task_digest: str
    user_id: str
    expires_at: float


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    task: TaskDraft
    user_id: str


class ApprovalError(Exception):
    pass


def _canonical_draft(draft: TaskDraft) -> str:
    payload = json.dumps(
        {
            "title": draft.title,
            "due_date": draft.due_date,
            "due_time": draft.due_time,
            "priority": draft.priority,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()


class TaskApprovalService:
    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl_seconds = float(ttl_seconds)
        self._now_fn = now_fn or (lambda: datetime.now().astimezone())
        self._tokens: dict[str, ApprovalToken] = {}
        self._tasks: dict[str, dict[str, TaskRecord]] = {}
        self._idempotency: dict[tuple[str, str, str], TaskRecord] = {}
        self._lock = RLock()

    def _now(self) -> datetime:
        now = self._now_fn()
        if not isinstance(now, datetime):
            raise TypeError("now_fn must return a datetime")
        return now

    def _timestamp(self) -> float:
        now = self._now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=PHNOM_PENH_TZ)
        return now.timestamp()

    def request_approval(self, draft: TaskDraft, *, user_id: str) -> ApprovalToken:
        if not user_id:
            raise ApprovalError("A user_id is required")
        if not draft.title.strip():
            raise ApprovalError("A task title is required")
        if not draft.draft_only:
            raise ApprovalError("Only draft-only tasks can request approval")

        token_id = sha256(
            f"{user_id}:{_canonical_draft(draft)}:{self._timestamp()}".encode("utf-8")
        ).hexdigest()
        token = ApprovalToken(
            token_id=token_id,
            task_digest=_canonical_draft(draft),
            user_id=user_id,
            expires_at=self._timestamp() + self._ttl_seconds,
        )
        with self._lock:
            self._tokens[token_id] = token
        return token

    def commit_approved_task(
        self,
        draft: TaskDraft,
        *,
        token_id: str,
        user_id: str,
        idempotency_key: str,
    ) -> TaskRecord:
        if not idempotency_key:
            raise ApprovalError("An idempotency_key is required")

        with self._lock:
            replay_key = (user_id, idempotency_key, token_id)
            replay = self._idempotency.get(replay_key)
            if replay is not None:
                if _canonical_draft(replay.task) != _canonical_draft(draft):
                    raise ApprovalError("Idempotency key is bound to a different task")
                return replay

            token = self._tokens.get(token_id)
            if token is None:
                raise ApprovalError("Unknown or consumed approval token")
            if token.user_id != user_id:
                raise ApprovalError("Approval token belongs to another user")
            if self._timestamp() > token.expires_at:
                raise ApprovalError("Approval token has expired")
            if token.task_digest != _canonical_draft(draft):
                raise ApprovalError("Draft has changed after approval")

            digest = sha256(
                f"{user_id}:{token_id}:{idempotency_key}".encode("utf-8")
            ).hexdigest()
            task_id = digest[:24]
            record = TaskRecord(task_id=task_id, task=draft, user_id=user_id)
            self._tasks.setdefault(user_id, {})[task_id] = record
            self._idempotency[replay_key] = record
            del self._tokens[token_id]
            return record

    def list_tasks(self, *, user_id: str) -> list[TaskRecord]:
        with self._lock:
            return list(self._tasks.get(user_id, {}).values())


def draft_task(
    user_text: str,
    *,
    now_fn: Callable[[], datetime] | None = None,
) -> DraftResponse:
    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError("Input message must not be empty.")

    now = (now_fn() if now_fn is not None else datetime.now(PHNOM_PENH_TZ)).astimezone(
        PHNOM_PENH_TZ
    )
    vent_only = any(
        phrase in user_text.lower()
        for phrase in ("just want to talk", "just venting", "no task", "no tasks")
    )
    if vent_only:
        return DraftResponse(
            reply_text="I'm here to listen.",
            proposed_task=None,
            requires_confirmation=False,
            saved=False,
        )

    action = None
    lowered = user_text.lower()
    for marker in ("need to ", "have to ", "must ", "should ", "remind me to ", "plan to "):
        if marker in lowered:
            start = lowered.index(marker) + len(marker)
            action = user_text[start:].strip().rstrip(".?!")
            break
    if not action:
        return DraftResponse(
            reply_text="I'm here to listen.",
            proposed_task=None,
            requires_confirmation=False,
            saved=False,
        )

    due_date = None
    if "tomorrow" in lowered:
        due_date = (now.date() + timedelta(days=1)).isoformat()
    elif "today" in lowered:
        due_date = now.date().isoformat()

    draft = TaskDraft(
        title=action[0].upper() + action[1:] if action else action,
        due_date=due_date,
        due_time=None,
        priority=None,
        draft_only=True,
    )
    if "emotion" in asdict(draft) or "mood" in asdict(draft):
        raise AssertionError("Emotion fields must never be stored")

    due_text = f" on {due_date}" if due_date else ""
    return DraftResponse(
        reply_text=(
            f"I drafted a task: \"{draft.title}\"{due_text} "
            "(no time or priority set). Would you like me to save this task?"
        ),
        proposed_task=draft,
        requires_confirmation=True,
        saved=False,
    )


__all__ = [
    "ApprovalError",
    "ApprovalToken",
    "DraftResponse",
    "PHNOM_PENH_TZ",
    "TaskApprovalService",
    "TaskDraft",
    "TaskRecord",
    "draft_task",
]

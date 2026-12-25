from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskDraft:
    """Draft-only task payload. Structurally excludes inferred emotions."""

    title: str
    due_date: str | None = None
    due_time: str | None = None
    priority: str | None = None
    draft_only: bool = True

    def canonical_payload(self) -> dict[str, str | None]:
        return {
            "title": self.title.strip(),
            "due_date": self.due_date,
            "due_time": self.due_time,
            "priority": self.priority,
        }

    def action_hash(self) -> str:
        encoded = json.dumps(
            self.canonical_payload(), sort_keys=True, ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class DraftOutcome:
    reply_text: str
    proposed_task: TaskDraft | None
    requires_confirmation: bool
    saved: bool = False


@dataclass(frozen=True)
class ApprovalToken:
    token_id: str
    user_id: str
    tenant_id: str
    action_hash: str
    expires_at_epoch: float


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    user_id: str
    tenant_id: str
    title: str
    due_date: str | None
    due_time: str | None
    priority: str | None
    created_at_utc: str


@dataclass(frozen=True)
class AuditEvent:
    timestamp_utc: str
    user_id: str
    tenant_id: str
    action: str
    action_hash: str
    idempotency_key: str | None
    outcome: str
    reason: str | None = None

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from mitt_ai.models import ApprovalToken, AuditEvent, TaskDraft, TaskRecord


class ApprovalError(Exception):
    pass


class TaskApprovalService:
    """Two-phase write barrier for MITT AI task creation.

    Requires:
    - User-scoped approval token
    - Exact-action binding (SHA-256 of canonical TaskDraft payload)
    - Short TTL expiry
    - Idempotency key to prevent duplicate writes on retry
    - Redacted audit trail for both approvals and rejections
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 300.0,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self.ttl_seconds = ttl_seconds
        self._now_fn = now_fn or (lambda: datetime.now(UTC))
        self._lock = threading.Lock()
        self._pending: dict[str, ApprovalToken] = {}
        self._consumed_tokens: set[str] = set()
        self._idempotency: dict[tuple[str, str, str], TaskRecord] = {}
        self._tasks: dict[tuple[str, str], list[TaskRecord]] = {}
        self._audit: list[AuditEvent] = []

    def _utc_now(self) -> datetime:
        return self._now_fn().astimezone(UTC)

    def _record_audit(
        self,
        *,
        user_id: str,
        tenant_id: str,
        action: str,
        action_hash: str,
        idempotency_key: str | None,
        outcome: str,
        reason: str | None = None,
    ) -> None:
        self._audit.append(
            AuditEvent(
                timestamp_utc=self._utc_now().isoformat(),
                user_id=user_id,
                tenant_id=tenant_id,
                action=action,
                action_hash=action_hash,
                idempotency_key=idempotency_key,
                outcome=outcome,
                reason=reason,
            )
        )

    def request_approval(
        self,
        draft: TaskDraft,
        *,
        user_id: str,
        tenant_id: str = "default",
    ) -> ApprovalToken:
        now = self._utc_now()
        token = ApprovalToken(
            token_id=f"apr_{uuid.uuid4().hex[:16]}",
            user_id=user_id,
            tenant_id=tenant_id,
            action_hash=draft.action_hash(),
            expires_at_epoch=now.timestamp() + self.ttl_seconds,
        )
        with self._lock:
            self._pending[token.token_id] = token
            self._record_audit(
                user_id=user_id,
                tenant_id=tenant_id,
                action="task.approval_requested",
                action_hash=token.action_hash,
                idempotency_key=None,
                outcome="pending",
            )
        return token

    def commit_approved_task(
        self,
        draft: TaskDraft,
        *,
        token_id: str,
        user_id: str,
        idempotency_key: str,
        tenant_id: str = "default",
    ) -> TaskRecord:
        if not idempotency_key or not idempotency_key.strip():
            raise ApprovalError("A non-empty idempotency_key is required.")

        draft_hash = draft.action_hash()
        idem_scope = (tenant_id, user_id, idempotency_key.strip())

        with self._lock:
            if idem_scope in self._idempotency:
                existing = self._idempotency[idem_scope]
                self._record_audit(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    action="task.commit",
                    action_hash=draft_hash,
                    idempotency_key=idempotency_key,
                    outcome="idempotent_replay",
                )
                return existing

            token = self._pending.get(token_id)
            if token is None:
                self._record_audit(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    action="task.commit",
                    action_hash=draft_hash,
                    idempotency_key=idempotency_key,
                    outcome="rejected",
                    reason="unknown_or_consumed_token",
                )
                raise ApprovalError("Approval token is invalid or already used.")

            if token.user_id != user_id or token.tenant_id != tenant_id:
                self._record_audit(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    action="task.commit",
                    action_hash=draft_hash,
                    idempotency_key=idempotency_key,
                    outcome="rejected",
                    reason="principal_mismatch",
                )
                raise ApprovalError("Approval token does not belong to this user.")

            now = self._utc_now()
            if now.timestamp() > token.expires_at_epoch:
                self._pending.pop(token_id, None)
                self._record_audit(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    action="task.commit",
                    action_hash=draft_hash,
                    idempotency_key=idempotency_key,
                    outcome="rejected",
                    reason="token_expired",
                )
                raise ApprovalError("Approval token has expired.")

            if token.action_hash != draft_hash:
                self._record_audit(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    action="task.commit",
                    action_hash=draft_hash,
                    idempotency_key=idempotency_key,
                    outcome="rejected",
                    reason="action_hash_mismatch",
                )
                raise ApprovalError("Task payload changed after approval was requested.")

            self._pending.pop(token_id, None)
            self._consumed_tokens.add(token_id)
            record = TaskRecord(
                task_id=f"tsk_{uuid.uuid4().hex[:12]}",
                user_id=user_id,
                tenant_id=tenant_id,
                title=draft.title,
                due_date=draft.due_date,
                due_time=draft.due_time,
                priority=draft.priority,
                created_at_utc=now.isoformat(),
            )
            self._idempotency[idem_scope] = record
            self._tasks.setdefault((tenant_id, user_id), []).append(record)
            self._record_audit(
                user_id=user_id,
                tenant_id=tenant_id,
                action="task.commit",
                action_hash=draft_hash,
                idempotency_key=idempotency_key,
                outcome="committed",
            )
            return record

    def list_tasks(self, *, user_id: str, tenant_id: str = "default") -> tuple[TaskRecord, ...]:
        with self._lock:
            return tuple(self._tasks.get((tenant_id, user_id), ()))

    def audit_log(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._audit)

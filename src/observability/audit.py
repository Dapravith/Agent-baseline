from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import threading
from typing import Callable

from unified_llm import redact_secrets


@dataclass(frozen=True)
class AuditRecord:
    timestamp_utc: str
    actor_id: str
    tenant_id: str
    action: str
    outcome: str
    run_id: str
    action_hash: str | None = None
    idempotency_key: str | None = None
    error_code: str | None = None


class AuditLogger:
    """Thread-safe, in-memory redacted audit log (never stores prompts or secrets)."""

    def __init__(
        self,
        *,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._records: list[AuditRecord] = []

    def record(
        self,
        *,
        actor_id: str,
        tenant_id: str,
        action: str,
        outcome: str,
        run_id: str,
        action_hash: str | None = None,
        idempotency_key: str | None = None,
        error_code: str | None = None,
    ) -> AuditRecord:
        entry = AuditRecord(
            timestamp_utc=self._now_fn().astimezone(timezone.utc).isoformat(),
            actor_id=redact_secrets(actor_id),
            tenant_id=redact_secrets(tenant_id),
            action=redact_secrets(action),
            outcome=redact_secrets(outcome),
            run_id=redact_secrets(run_id),
            action_hash=action_hash,
            idempotency_key=idempotency_key,
            error_code=redact_secrets(error_code) if error_code else None,
        )
        with self._lock:
            self._records.append(entry)
        return entry

    def entries(self) -> tuple[AuditRecord, ...]:
        with self._lock:
            return tuple(self._records)

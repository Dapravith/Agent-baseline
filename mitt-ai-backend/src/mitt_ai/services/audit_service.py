from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session
from unified_llm import Usage, redact_secrets

from mitt_ai.core.errors import BudgetExceededError
from mitt_ai.db.models import AuditEventRow, SpendLedgerRow, utcnow


class AuditService:
    """Persists redacted audit records and tracks per-user LLM spend."""

    def record_audit(
        self,
        db: Session,
        *,
        user_id: str | None,
        action: str,
        outcome: str,
        action_hash: str | None = None,
        idempotency_key: str | None = None,
        error_code: str | None = None,
    ) -> AuditEventRow:
        row = AuditEventRow(
            id=f"aud_{uuid.uuid4().hex[:16]}",
            user_id=user_id,
            action=redact_secrets(action),
            action_hash=action_hash,
            idempotency_key=idempotency_key,
            outcome=redact_secrets(outcome),
            error_code=redact_secrets(error_code) if error_code else None,
            created_at=utcnow(),
        )
        db.add(row)
        db.flush()
        return row

    def daily_spend_usd(
        self,
        db: Session,
        *,
        user_id: str | None,
        now_utc: datetime | None = None,
    ) -> float:
        current = (now_utc or utcnow()).astimezone(UTC)
        window_start = current - timedelta(hours=24)
        stmt = select(func.coalesce(func.sum(SpendLedgerRow.estimated_cost_usd), 0.0)).where(
            SpendLedgerRow.created_at >= window_start
        )
        if user_id is not None:
            stmt = stmt.where(SpendLedgerRow.user_id == user_id)
        return float(db.execute(stmt).scalar_one() or 0.0)

    def check_spend_budget(
        self,
        db: Session,
        *,
        user_id: str | None,
        max_daily_spend_usd: float,
        estimated_next_cost_usd: float = 0.0,
        now_utc: datetime | None = None,
    ) -> None:
        spent = self.daily_spend_usd(db, user_id=user_id, now_utc=now_utc)
        if (spent + estimated_next_cost_usd) > max_daily_spend_usd:
            raise BudgetExceededError("Daily LLM spend budget exceeded.")

    def record_usage(
        self,
        db: Session,
        *,
        user_id: str | None,
        provider: str,
        model: str,
        request_id: str | None,
        usage: Usage,
        estimated_cost_usd: float,
    ) -> SpendLedgerRow:
        row = SpendLedgerRow(
            id=f"spd_{uuid.uuid4().hex[:16]}",
            user_id=user_id,
            provider=provider,
            model=model,
            request_id=request_id,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
            estimated_cost_usd=max(0.0, float(estimated_cost_usd)),
            created_at=utcnow(),
        )
        db.add(row)
        db.flush()
        return row

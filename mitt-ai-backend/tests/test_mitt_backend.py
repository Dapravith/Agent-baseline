from __future__ import annotations

import unittest
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

from mitt_ai import (
    PHNOM_PENH_TZ,
    ApprovalError,
    TaskApprovalService,
    TaskDraft,
    draft_task,
)


class MittBackendTests(unittest.TestCase):
    def test_draft_with_phnom_penh_clock_and_no_emotion_persistence(self) -> None:
        def clock() -> datetime:
            return datetime(2026, 12, 25, 9, 0, tzinfo=PHNOM_PENH_TZ)

        outcome = draft_task(
            "I'm tired. Tomorrow I need to review BPC payment integration.",
            now_fn=clock,
        )
        self.assertIsNotNone(outcome.proposed_task)
        assert outcome.proposed_task is not None
        self.assertEqual("Review BPC payment integration", outcome.proposed_task.title)
        self.assertEqual("2026-12-26", outcome.proposed_task.due_date)
        self.assertIsNone(outcome.proposed_task.due_time)
        self.assertIsNone(outcome.proposed_task.priority)
        self.assertFalse(outcome.saved)
        self.assertTrue(outcome.requires_confirmation)
        self.assertNotIn("emotion", asdict(outcome.proposed_task))

    def test_vent_only_proposes_no_task(self) -> None:
        def clock() -> datetime:
            return datetime(2026, 12, 25, 9, 0, tzinfo=PHNOM_PENH_TZ)

        outcome = draft_task("I'm tired and just want to talk.", now_fn=clock)
        self.assertIsNone(outcome.proposed_task)
        self.assertFalse(outcome.requires_confirmation)

    def test_two_phase_approval_binding_idempotency_expiry_and_isolation(self) -> None:
        now = [datetime(2026, 12, 25, 2, 0, tzinfo=UTC)]
        service = TaskApprovalService(ttl_seconds=60.0, now_fn=lambda: now[0])
        draft = TaskDraft(title="Review BPC payment integration", due_date="2026-12-26")

        token = service.request_approval(draft, user_id="u1", tenant_id="t1")

        with self.assertRaises(ApprovalError):
            service.commit_approved_task(
                draft,
                token_id=token.token_id,
                user_id="u2",
                idempotency_key="idem-1",
                tenant_id="t1",
            )

        tampered = TaskDraft(title="Transfer funds", due_date="2026-12-26")
        with self.assertRaises(ApprovalError):
            service.commit_approved_task(
                tampered,
                token_id=token.token_id,
                user_id="u1",
                idempotency_key="idem-1",
                tenant_id="t1",
            )

        rec1 = service.commit_approved_task(
            draft,
            token_id=token.token_id,
            user_id="u1",
            idempotency_key="idem-1",
            tenant_id="t1",
        )
        rec2 = service.commit_approved_task(
            draft,
            token_id=token.token_id,
            user_id="u1",
            idempotency_key="idem-1",
            tenant_id="t1",
        )
        self.assertEqual(rec1.task_id, rec2.task_id)
        self.assertEqual(1, len(service.list_tasks(user_id="u1", tenant_id="t1")))
        self.assertEqual(0, len(service.list_tasks(user_id="u2", tenant_id="t1")))

        token2 = service.request_approval(draft, user_id="u1", tenant_id="t1")
        now[0] = now[0] + timedelta(seconds=120)
        with self.assertRaises(ApprovalError):
            service.commit_approved_task(
                draft,
                token_id=token2.token_id,
                user_id="u1",
                idempotency_key="idem-2",
                tenant_id="t1",
            )

        outcomes = [e.outcome for e in service.audit_log()]
        self.assertIn("committed", outcomes)
        self.assertIn("idempotent_replay", outcomes)
        self.assertIn("rejected", outcomes)

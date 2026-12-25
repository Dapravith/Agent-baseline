from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parent.parent
MITT_SRC = ROOT / "mitt-ai-backend" / "src"
for p in (ROOT, MITT_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent.orchestrator import run_agent
from agent.state import Outcome
from examples.news_reviewer.review import review_headline
from guardrails.permissions import Principal
from guardrails.rate_limit import RateLimiter
from memory.store import MemoryStore
from mitt_ai import (
    ApprovalError,
    PHNOM_PENH_TZ,
    TaskApprovalService,
    TaskDraft,
    draft_task,
)
from observability.audit import AuditLogger
from unified_llm import HTTPResponse, OpenRouterProvider

SETTINGS = {
    "max_steps": 3,
    "run_budget_seconds": 5.0,
    "per_call_timeout_seconds": 2.0,
    "allowed_tools": ["search_docs"],
}


class EndToEndSwarmIntegrationTests(unittest.TestCase):
    def test_concurrent_multi_tenant_notes_swarm_isolation_and_audit(self) -> None:
        memory = MemoryStore(max_messages=10)
        limiter = RateLimiter(capacity=50, refill_per_second=10.0)
        audit = AuditLogger()
        traces: list[dict] = []
        trace_lock = threading.Lock()

        def safe_sink(record: dict) -> None:
            with trace_lock:
                traces.append(record)

        workloads = [
            ("tenant_a", "user_1", "s1", "What is an agent?", Outcome.SUCCESS, "notes/agent"),
            ("tenant_a", "user_2", "s1", "Explain memory", Outcome.SUCCESS, "notes/memory"),
            ("tenant_b", "user_1", "s1", "តើភ្នាក់ងារ AI ជាអ្វី?", Outcome.SUCCESS, "notes/agent"),
            ("tenant_b", "user_2", "s1", "Explain មេម៉ូរី", Outcome.SUCCESS, "notes/memory"),
            ("tenant_c", "user_1", "s1", "What is tomorrow's weather?", Outcome.MISSING_EVIDENCE, None),
            ("tenant_c", "user_2", "s1", "What are evals?", Outcome.SUCCESS, "notes/evals"),
        ]

        def run_one(item):
            tenant_id, user_id, session_id, question, expected_outcome, expected_src = item
            res = run_agent(
                question,
                SETTINGS,
                memory=memory,
                session_id=session_id,
                principal=Principal(user_id=user_id, tenant_id=tenant_id),
                rate_limiter=limiter,
                audit_logger=audit,
                trace_sink=safe_sink,
            )
            return item, res

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(run_one, workloads))

        for (_, _, _, _, expected_outcome, expected_src), res in results:
            self.assertEqual(expected_outcome, res.outcome)
            if expected_src is not None:
                self.assertIn(expected_src, res.citations)

        # Verify tenant isolation in memory.
        a_u1 = memory.load("s1", tenant_id="tenant_a", user_id="user_1")
        b_u1 = memory.load("s1", tenant_id="tenant_b", user_id="user_1")
        self.assertEqual("What is an agent?", a_u1[0]["content"])
        self.assertEqual("តើភ្នាក់ងារ AI ជាអ្វី?", b_u1[0]["content"])

        # Delete tenant_a/user_1 and verify tenant_b/user_1 is untouched.
        memory.delete_user_data(tenant_id="tenant_a", user_id="user_1")
        self.assertEqual([], memory.load("s1", tenant_id="tenant_a", user_id="user_1"))
        self.assertEqual(2, len(memory.load("s1", tenant_id="tenant_b", user_id="user_1")))

        # Audit log captured all 6 runs without leaking user prompts.
        self.assertEqual(6, len(audit.entries()))
        serialized_traces = json.dumps(traces)
        self.assertNotIn("What is an agent?", serialized_traces)
        self.assertNotIn("តើភ្នាក់ងារ", serialized_traces)

    def test_e2e_openrouter_fake_transport_through_agent_loop(self) -> None:
        calls = {"n": 0}

        def fake_transport(_url, _headers, payload, _timeout):
            calls["n"] += 1
            if calls["n"] == 1:
                return HTTPResponse(
                    status_code=200,
                    headers={"x-request-id": "e2e-req-1"},
                    body=json.dumps(
                        {
                            "id": "gen-e2e-1",
                            "model": payload["model"],
                            "choices": [
                                {
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_e2e_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "search_docs",
                                                    "arguments": json.dumps({"query": "memory"}),
                                                },
                                            }
                                        ],
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                        }
                    ),
                )
            return HTTPResponse(
                status_code=200,
                headers={"x-request-id": "e2e-req-2"},
                body=json.dumps(
                    {
                        "id": "gen-e2e-2",
                        "model": payload["model"],
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "[notes/memory] Memory stores selected conversation context.",
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 70, "completion_tokens": 18, "total_tokens": 88},
                    }
                ),
            )

        provider = OpenRouterProvider(
            api_key="sk-or-e2e-fake-key",
            model="openai/gpt-4o-mini",
            transport=fake_transport,
        )
        res = run_agent("Explain memory", SETTINGS, provider=provider)
        self.assertEqual(Outcome.SUCCESS, res.outcome)
        self.assertEqual(("notes/memory",), res.citations)
        self.assertEqual(150, res.usage.total_tokens)
        self.assertEqual("gen-e2e-2", res.request_id)

    def test_concurrent_mitt_ai_and_news_reviewer_swarm(self) -> None:
        clock_pp = lambda: datetime(2026, 12, 25, 10, 0, tzinfo=PHNOM_PENH_TZ)
        clock_utc = lambda: datetime(2026, 12, 25, 3, 0, tzinfo=timezone.utc)
        approval_service = TaskApprovalService(ttl_seconds=300.0, now_fn=clock_utc)

        def run_mitt_user(uid: str) -> str:
            draft_res = draft_task(
                "I'm tired. Tomorrow I need to review BPC payment integration.",
                now_fn=clock_pp,
            )
            assert draft_res.proposed_task is not None
            token = approval_service.request_approval(draft_res.proposed_task, user_id=uid)
            # Tampered draft must fail.
            with self.assertRaises(ApprovalError):
                approval_service.commit_approved_task(
                    TaskDraft(title="Tampered", due_date="2026-12-26"),
                    token_id=token.token_id,
                    user_id=uid,
                    idempotency_key=f"idem-{uid}-bad",
                )
            # Valid commit + idempotent replay.
            rec1 = approval_service.commit_approved_task(
                draft_res.proposed_task,
                token_id=token.token_id,
                user_id=uid,
                idempotency_key=f"idem-{uid}",
            )
            rec2 = approval_service.commit_approved_task(
                draft_res.proposed_task,
                token_id=token.token_id,
                user_id=uid,
                idempotency_key=f"idem-{uid}",
            )
            self.assertEqual(rec1.task_id, rec2.task_id)
            return rec1.task_id

        with ThreadPoolExecutor(max_workers=6) as pool:
            mitt_futures = [pool.submit(run_mitt_user, f"u{i}") for i in range(4)]
            news_futures = [
                pool.submit(review_headline, f"Headline {i}: Payment gateway update")
                for i in range(4)
            ]
            task_ids = [f.result() for f in mitt_futures]
            reviews = [f.result() for f in news_futures]

        self.assertEqual(4, len(set(task_ids)))
        for idx in range(4):
            self.assertEqual(1, len(approval_service.list_tasks(user_id=f"u{idx}")))
        self.assertEqual(4, len(reviews))
        self.assertTrue(all("Needs verification" in r.summary for r in reviews))

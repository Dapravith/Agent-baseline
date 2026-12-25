from __future__ import annotations

import asyncio
import unittest

from agent.orchestrator import run_agent
from agent.state import Outcome
from guardrails.permissions import PermissionGate, Principal
from guardrails.rate_limit import RateLimiter
from guardrails.validation import ToolAuthorizationError, TrustedContext
from memory.context import ContextBuilder
from memory.store import MemoryStore
from observability.audit import AuditLogger
from tools.registry import ToolSpec
from unified_llm import (
    AsyncLLMClient,
    Message,
    OfflineTestDoubleProvider,
    ProviderConfigError,
    ProviderRequest,
    default_registry,
)

SETTINGS = {
    "max_steps": 3,
    "run_budget_seconds": 5,
    "allowed_tools": ["search_docs"],
}


class ProductionControlsTests(unittest.TestCase):
    def test_memory_tenant_isolation_ttl_and_user_deletion(self) -> None:
        now = [100.0]
        store = MemoryStore(max_messages=6, ttl_seconds=10.0, clock=lambda: now[0])
        store.record_exchange("q1", "a1", session_id="s1", tenant_id="t1", user_id="u1")
        store.record_exchange("q2", "a2", session_id="s1", tenant_id="t2", user_id="u1")

        self.assertEqual("q1", store.load("s1", tenant_id="t1", user_id="u1")[0]["content"])
        self.assertEqual("q2", store.load("s1", tenant_id="t2", user_id="u1")[0]["content"])

        # Delete t1/u1 without touching t2/u1.
        deleted = store.delete_user_data(tenant_id="t1", user_id="u1")
        self.assertEqual(1, deleted)
        self.assertEqual([], store.load("s1", tenant_id="t1", user_id="u1"))
        self.assertEqual(2, len(store.load("s1", tenant_id="t2", user_id="u1")))

        # Advance clock past TTL -> t2/u1 expires cleanly.
        now[0] = 115.0
        self.assertEqual([], store.load("s1", tenant_id="t2", user_id="u1"))

    def test_context_builder_enforces_single_system_prompt(self) -> None:
        store = MemoryStore(max_messages=4)
        store.record_exchange("hello", "hi", session_id="s1")
        builder = ContextBuilder(system_prompt="SYS", max_history_messages=4)
        msgs = builder.build("next question", memory=store, session_id="s1")
        self.assertEqual(1, sum(1 for m in msgs if m.role == "system"))
        self.assertEqual("next question", msgs[-1].content)

    def test_permission_gate_blocks_write_and_approval_tools(self) -> None:
        write_spec = ToolSpec(
            name="search_docs",
            description="mutating",
            parameters={"type": "object"},
            handler=lambda **_: "ok",
            read_only=False,
            requires_approval=True,
        )
        gate = PermissionGate(
            allowed_tools=("search_docs",),
            tool_specs={"search_docs": write_spec},
            context=TrustedContext(allowed_tools=frozenset({"search_docs"})),
            principal=Principal(user_id="u1", tenant_id="t1", allow_writes=False),
        )
        with self.assertRaises(ToolAuthorizationError):
            gate.authorize("search_docs", {"query": "agent"})

    def test_rate_limiter_and_audit_logger_integration(self) -> None:
        now = [0.0]
        limiter = RateLimiter(capacity=1, refill_per_second=0.5, clock=lambda: now[0])
        audit = AuditLogger()
        principal = Principal(user_id="alice", tenant_id="acme")

        r1 = run_agent(
            "What is an agent?",
            SETTINGS,
            principal=principal,
            rate_limiter=limiter,
            audit_logger=audit,
        )
        self.assertEqual(Outcome.SUCCESS, r1.outcome)

        # Second immediate call hits inbound rate limit.
        r2 = run_agent(
            "What is an agent?",
            SETTINGS,
            principal=principal,
            rate_limiter=limiter,
            audit_logger=audit,
        )
        self.assertEqual(Outcome.LIMIT_EXHAUSTED, r2.outcome)
        self.assertEqual("inbound_rate_limited", r2.error_code)

        # After refill window, succeeds again.
        now[0] = 3.0
        r3 = run_agent(
            "What is an agent?",
            SETTINGS,
            principal=principal,
            rate_limiter=limiter,
            audit_logger=audit,
        )
        self.assertEqual(Outcome.SUCCESS, r3.outcome)
        self.assertEqual(3, len(audit.entries()))
        self.assertEqual("inbound_rate_limited", audit.entries()[1].error_code)

    def test_unified_llm_async_client_and_registry(self) -> None:
        registry = default_registry()
        self.assertIn("offline", registry.names())
        self.assertIn("openrouter", registry.names())
        with self.assertRaises(ProviderConfigError):
            registry.create("unknown-provider")

        provider = registry.create("offline")
        async_client = AsyncLLMClient(provider)
        req = ProviderRequest(
            model="offline-test-double-v1",
            messages=(Message(role="user", content="What is an agent?"),),
        )
        resp = asyncio.run(async_client.acomplete(req))
        self.assertEqual("search_docs", resp.tool_calls[0].name)

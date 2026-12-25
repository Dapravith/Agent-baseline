from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import event, select
from unified_llm import (
    Message,
    OfflineTestDoubleProvider,
    ProviderRequest,
    ProviderResponse,
    Usage,
)

from mitt_ai.agent.context_retrieval import estimate_tokens
from mitt_ai.agent.harness import AgentHarness
from mitt_ai.agent.prompts import SYSTEM_PROMPT
from mitt_ai.agent.router import ExecutionPath
from mitt_ai.core.cache import ProfileSnapshot, ScopedTTLCache
from mitt_ai.core.config import Settings
from mitt_ai.core.logging import get_logger
from mitt_ai.core.resilience import BoundedConcurrencyGuard, CircuitBreaker
from mitt_ai.db.models import ConversationMessage, MemoryItem, Reminder, Task, UserProfile
from mitt_ai.db.session import build_engine, build_session_factory, init_db, transaction_scope
from mitt_ai.services.memory_service import MemoryService
from mitt_ai.services.profile_service import ProfileService
from mitt_ai.services.reminder_service import ReminderService
from mitt_ai.services.task_service import TaskService


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 3)
    weight = rank - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * weight, 3)


def summarize_latencies(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    return {
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "mean_ms": round(sum(values) / len(values), 3),
    }


class SimulatedLatencyProvider(OfflineTestDoubleProvider):
    """Deterministic provider double that injects a fixed external RTT without network calls."""

    name = "simulated-external"

    def __init__(self, delay_ms: float = 40.0) -> None:
        super().__init__()
        self._delay_s = delay_ms / 1000.0

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        time.sleep(self._delay_s)
        resp = super().complete(request)
        input_tokens = sum(estimate_tokens(m.content) for m in request.messages)
        output_tokens = max(24, estimate_tokens(resp.text))
        return ProviderResponse(
            provider=self.name,
            model=request.model,
            text=resp.text,
            request_id=resp.request_id,
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
            reported_cost_usd=None,
        )


@dataclass(frozen=True)
class SeedDataset:
    user_ids: tuple[str, ...]
    session_ids: dict[str, str]
    now_utc: datetime


def seed_synthetic_dataset(session_factory: Any, *, num_users: int = 5) -> SeedDataset:
    now = datetime(2026, 12, 25, 3, 0, tzinfo=UTC)
    profiles = ProfileService(cache=None)
    memory = MemoryService(cache=None)
    tasks = TaskService()
    reminders = ReminderService()

    user_ids: list[str] = []
    session_ids: dict[str, str] = {}

    with transaction_scope(session_factory) as db:
        for u_idx in range(num_users):
            user = profiles.get_or_create_user(db, external_id=f"bench-user-{u_idx}")
            user_ids.append(user.id)
            sess = memory.get_or_create_session(db, user_id=user.id, channel="api")
            session_ids[user.id] = sess.id

            for m_idx in range(60):
                memory.append_message(
                    db,
                    session_id=sess.id,
                    user_id=user.id,
                    role="user" if m_idx % 2 == 0 else "assistant",
                    content=(
                        f"Synthetic history turn {m_idx} for user {u_idx}: "
                        "discussing project milestones, BPC integration checkpoints, and daily priorities."
                    ),
                )

            memory.save_summary(
                db,
                session_id=sess.id,
                user_id=user.id,
                summary_text=(
                    f"User {u_idx} is focused on Q4 backend hardening, BPC payment integration, "
                    "and keeping daily task lists concise."
                ),
            )

            for k_idx in range(15):
                memory.save_memory(
                    db,
                    user_id=user.id,
                    category="project" if k_idx % 2 == 0 else "preference",
                    key=f"mem_{k_idx}",
                    content=(
                        f"Memory item {k_idx}: BPC architecture note and workflow preference "
                        "for structured bullet outputs and low-latency task updates."
                    ),
                    importance=(k_idx % 5) + 1,
                    project="BPC" if k_idx % 2 == 0 else "OPS",
                )

            for t_idx in range(30):
                if t_idx < 5:
                    due = "2026-12-25"
                elif t_idx < 10:
                    due = "2026-12-20"
                else:
                    due = "2026-12-30"
                tasks.create_task(
                    db,
                    user_id=user.id,
                    title=f"Synthetic task {t_idx} for project {'BPC' if t_idx % 2 == 0 else 'OPS'}",
                    due_date=due,
                    project="BPC" if t_idx % 2 == 0 else "OPS",
                    priority="high" if t_idx < 8 else "medium",
                )

            for r_idx in range(8):
                reminders.create_reminder(
                    db,
                    user_id=user.id,
                    title=f"Upcoming reminder {r_idx}",
                    remind_at=now + timedelta(hours=r_idx + 1),
                )

    return SeedDataset(user_ids=tuple(user_ids), session_ids=session_ids, now_utc=now)


def run_legacy_baseline(
    engine: Any,
    session_factory: Any,
    dataset: SeedDataset,
    settings: Settings,
    iterations: int,
) -> dict[str, Any]:
    """Measure unoptimized pre-harness behavior: uncached full-table loads + extra classifier call."""
    provider = OfflineTestDoubleProvider()
    latencies_ms: list[float] = []
    context_latencies_ms: list[float] = []
    db_query_counts: list[int] = []
    token_counts: list[int] = []
    llm_calls = 0

    prompts = [
        "Show my tasks",
        "Can you help me organize my afternoon work?",
        "Please plan my week step by step, prioritize my BPC tasks, and compare trade-offs.",
    ]

    counter = {"n": 0}

    @event.listens_for(engine, "before_cursor_execute")
    def _count(*_args: Any, **_kwargs: Any) -> None:
        counter["n"] += 1

    try:
        for i in range(iterations):
            user_id = dataset.user_ids[i % len(dataset.user_ids)]
            session_id = dataset.session_ids[user_id]
            prompt = prompts[i % len(prompts)]

            counter["n"] = 0
            t0 = time.monotonic()

            with transaction_scope(session_factory) as db:
                _profile = db.scalar(select(UserProfile).where(UserProfile.user_id == user_id))
                all_msgs = list(
                    db.scalars(
                        select(ConversationMessage).where(
                            ConversationMessage.session_id == session_id
                        )
                    ).all()
                )
                all_memories = list(
                    db.scalars(select(MemoryItem).where(MemoryItem.user_id == user_id)).all()
                )
                all_tasks = list(
                    db.scalars(select(Task).where(Task.user_id == user_id)).all()
                )
                all_reminders = list(
                    db.scalars(select(Reminder).where(Reminder.user_id == user_id)).all()
                )
            t_ctx = (time.monotonic() - t0) * 1000.0

            # Unoptimized baseline: full unbounded dump + extra LLM intent classification call
            full_dump = "\n".join(
                [SYSTEM_PROMPT, prompt]
                + [m.content for m in all_msgs]
                + [mem.content for mem in all_memories]
                + [t.title for t in all_tasks]
                + [r.title for r in all_reminders]
            )
            est_tokens = estimate_tokens(full_dump)

            # Classifier LLM call + main LLM call (2 LLM calls per turn)
            _ = provider.complete(
                ProviderRequest(
                    messages=(
                        Message(role="system", content="Classify user intent."),
                        Message(role="user", content=prompt),
                    ),
                    model="offline-test-double-v1",
                    timeout_seconds=settings.per_call_timeout_seconds,
                    max_output_tokens=64,
                )
            )
            _ = provider.complete(
                ProviderRequest(
                    messages=(
                        Message(role="system", content=full_dump),
                        Message(role="user", content=prompt),
                    ),
                    model="offline-test-double-v1",
                    timeout_seconds=settings.per_call_timeout_seconds,
                    max_output_tokens=settings.max_output_tokens,
                )
            )
            llm_calls += 2

            total_ms = (time.monotonic() - t0) * 1000.0
            latencies_ms.append(total_ms)
            context_latencies_ms.append(t_ctx)
            db_query_counts.append(counter["n"])
            token_counts.append(est_tokens)
    finally:
        event.remove(engine, "before_cursor_execute", _count)

    avg_tokens = sum(token_counts) / len(token_counts)
    est_cost_per_1k_turns = (
        (avg_tokens * 1000.0) / 1000.0
    ) * settings.estimated_cost_per_1k_tokens_usd

    return {
        "iterations": iterations,
        "latency": summarize_latencies(latencies_ms),
        "context_prep": summarize_latencies(context_latencies_ms),
        "avg_db_queries": round(sum(db_query_counts) / len(db_query_counts), 2),
        "max_db_queries": max(db_query_counts),
        "cache_hit_rate": 0.0,
        "avg_est_tokens": round(avg_tokens, 1),
        "max_est_tokens": max(token_counts),
        "llm_calls_per_turn": round(llm_calls / iterations, 2),
        "est_cost_per_1k_turns_usd": round(est_cost_per_1k_turns, 4),
    }


def run_benchmark(iterations_per_path: int = 40, simulated_rtt_ms: float = 40.0) -> dict[str, Any]:
    get_logger("mitt_ai").setLevel(logging.WARNING)
    with tempfile.TemporaryDirectory(prefix="mitt-bench-") as tmp_dir:
        db_path = Path(tmp_dir) / "bench.db"
        settings = Settings(
            database_url=f"sqlite:///{db_path}",
            default_timezone="Asia/Phnom_Penh",
            live_llm_enabled=False,
            profile_cache_ttl_seconds=120.0,
            context_token_budget=2000,
        )
        engine = build_engine(settings.database_url)
        init_db(engine)
        session_factory = build_session_factory(engine)

        try:
            dataset = seed_synthetic_dataset(session_factory, num_users=5)

            baseline = run_legacy_baseline(
                engine,
                session_factory,
                dataset,
                settings,
                iterations=iterations_per_path,
            )

            profile_cache = ScopedTTLCache[ProfileSnapshot](
                ttl_seconds=settings.profile_cache_ttl_seconds
            )
            harness = AgentHarness(
                settings,
                session_factory=session_factory,
                provider=OfflineTestDoubleProvider(),
                profile_cache=profile_cache,
                context_token_budget=2000,
                circuit_breaker=CircuitBreaker(name="bench-llm", failure_threshold=5),
                concurrency_guard=BoundedConcurrencyGuard(
                    max_global_concurrency=16, max_queue_size=64
                ),
            )

            fast_prompts = [
                ("/help", True),
                ("Hello", False),
                ("Show my tasks", False),
                ("Show my memories", False),
            ]
            standard_prompts = [
                ("Plan my day", False),
                ("Can you help me organize my afternoon work?", False),
                ("What should I focus on next?", False),
                ("I feel a bit overwhelmed today, can you suggest one small next step?", False),
            ]
            complex_prompts = [
                (
                    "Please plan my week step by step, prioritize my BPC tasks, "
                    "and compare trade-offs between urgent deadlines.",
                    False,
                ),
                (
                    "Break down my roadmap for Q4 hardening, analyze risks, "
                    "and also remind me what to tackle first.",
                    False,
                ),
            ]

            # Warmup (excluded from tracemalloc steady-state delta)
            for uid in dataset.user_ids:
                harness.run(
                    user_id=uid,
                    text="Show my tasks",
                    session_id=dataset.session_ids[uid],
                    now_utc=dataset.now_utc,
                )

            gc.collect()
            tracemalloc.start()
            mem_start_current, _ = tracemalloc.get_traced_memory()

            path_buckets: dict[str, dict[str, list[float]]] = {
                ExecutionPath.FAST_PATH.value: {
                    "total_ms": [],
                    "routing_ms": [],
                    "context_ms": [],
                    "model_ms": [],
                    "db_queries": [],
                    "est_tokens": [],
                },
                ExecutionPath.STANDARD_PATH.value: {
                    "total_ms": [],
                    "routing_ms": [],
                    "context_ms": [],
                    "model_ms": [],
                    "db_queries": [],
                    "est_tokens": [],
                },
                ExecutionPath.COMPLEX_PATH.value: {
                    "total_ms": [],
                    "routing_ms": [],
                    "context_ms": [],
                    "model_ms": [],
                    "db_queries": [],
                    "est_tokens": [],
                },
            }

            workloads: list[tuple[ExecutionPath, list[tuple[str, bool]]]] = [
                (ExecutionPath.FAST_PATH, fast_prompts),
                (ExecutionPath.STANDARD_PATH, standard_prompts),
                (ExecutionPath.COMPLEX_PATH, complex_prompts),
            ]

            for expected_path, prompts in workloads:
                bucket = path_buckets[expected_path.value]
                for i in range(iterations_per_path):
                    uid = dataset.user_ids[i % len(dataset.user_ids)]
                    text, is_cmd = prompts[i % len(prompts)]
                    res = harness.run(
                        user_id=uid,
                        text=text,
                        session_id=dataset.session_ids[uid],
                        is_command=is_cmd,
                        now_utc=dataset.now_utc,
                    )
                    assert res.path == expected_path, (
                        f"Expected {expected_path}, got {res.path} for {text!r}"
                    )
                    bucket["total_ms"].append(res.metrics.total_ms)
                    bucket["routing_ms"].append(res.metrics.routing_ms)
                    bucket["context_ms"].append(res.metrics.context_ms)
                    bucket["model_ms"].append(res.metrics.model_ms)
                    bucket["db_queries"].append(float(res.metrics.db_queries))
                    bucket["est_tokens"].append(float(res.metrics.est_tokens))

            gc.collect()
            mem_end_current, mem_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # External provider latency separation check (simulated fixed RTT)
            sim_harness = AgentHarness(
                settings,
                session_factory=session_factory,
                provider=SimulatedLatencyProvider(delay_ms=simulated_rtt_ms),
                profile_cache=profile_cache,
                context_token_budget=2000,
            )
            sim_total_ms: list[float] = []
            sim_model_ms: list[float] = []
            sim_overhead_ms: list[float] = []
            for i in range(10):
                uid = dataset.user_ids[i % len(dataset.user_ids)]
                res = sim_harness.run(
                    user_id=uid,
                    text="Please plan my week step by step and prioritize my BPC tasks.",
                    session_id=dataset.session_ids[uid],
                    now_utc=dataset.now_utc,
                )
                sim_total_ms.append(res.metrics.total_ms)
                sim_model_ms.append(res.metrics.model_ms)
                sim_overhead_ms.append(max(0.0, res.metrics.total_ms - res.metrics.model_ms))
            sim_harness.close()
            harness.close()

            total_lookups = profile_cache.hits + profile_cache.misses
            cache_hit_rate = round(
                (profile_cache.hits / total_lookups) * 100.0 if total_lookups else 0.0, 2
            )

            path_summary: dict[str, Any] = {}
            all_tokens: list[float] = []
            all_queries: list[float] = []
            all_context: list[float] = []
            for pname, b in path_buckets.items():
                avg_tok = sum(b["est_tokens"]) / len(b["est_tokens"])
                est_cost_1k = (
                    (avg_tok * 1000.0) / 1000.0
                ) * settings.estimated_cost_per_1k_tokens_usd
                path_summary[pname] = {
                    "iterations": len(b["total_ms"]),
                    "total_latency": summarize_latencies(b["total_ms"]),
                    "routing_latency": summarize_latencies(b["routing_ms"]),
                    "context_latency": summarize_latencies(b["context_ms"]),
                    "model_latency": summarize_latencies(b["model_ms"]),
                    "avg_db_queries": round(sum(b["db_queries"]) / len(b["db_queries"]), 2),
                    "max_db_queries": int(max(b["db_queries"])),
                    "avg_est_tokens": round(avg_tok, 1),
                    "max_est_tokens": int(max(b["est_tokens"])),
                    "est_cost_per_1k_turns_usd": round(est_cost_1k, 4),
                }
                all_tokens.extend(b["est_tokens"])
                all_queries.extend(b["db_queries"])
                all_context.extend(b["context_ms"])

            overall_avg_tokens = sum(all_tokens) / len(all_tokens)
            overall_cost_1k = (
                (overall_avg_tokens * 1000.0) / 1000.0
            ) * settings.estimated_cost_per_1k_tokens_usd

            return {
                "config": {
                    "iterations_per_path": iterations_per_path,
                    "synthetic_users": len(dataset.user_ids),
                    "context_token_budget": 2000,
                    "cost_per_1k_tokens_usd": settings.estimated_cost_per_1k_tokens_usd,
                    "provider": "OfflineTestDoubleProvider (in-process deterministic)",
                },
                "before_legacy_baseline": baseline,
                "after_agent_harness": {
                    "paths": path_summary,
                    "overall_context_prep": summarize_latencies(all_context),
                    "overall_avg_db_queries": round(sum(all_queries) / len(all_queries), 2),
                    "profile_cache": {
                        "hits": profile_cache.hits,
                        "misses": profile_cache.misses,
                        "hit_rate_pct": cache_hit_rate,
                    },
                    "overall_avg_est_tokens": round(overall_avg_tokens, 1),
                    "overall_est_cost_per_1k_turns_usd": round(overall_cost_1k, 4),
                    "token_reduction_vs_baseline_pct": round(
                        (1.0 - (overall_avg_tokens / baseline["avg_est_tokens"])) * 100.0, 2
                    ),
                },
                "external_latency_separation": {
                    "simulated_provider_rtt_ms": simulated_rtt_ms,
                    "total_latency": summarize_latencies(sim_total_ms),
                    "provider_model_latency": summarize_latencies(sim_model_ms),
                    "internal_harness_overhead": summarize_latencies(sim_overhead_ms),
                },
                "memory_tracemalloc": {
                    "start_current_kib": round(mem_start_current / 1024.0, 2),
                    "end_current_kib": round(mem_end_current / 1024.0, 2),
                    "delta_current_kib": round((mem_end_current - mem_start_current) / 1024.0, 2),
                    "peak_kib": round(mem_peak / 1024.0, 2),
                },
            }
        finally:
            engine.dispose()


def format_report(results: dict[str, Any]) -> str:
    b = results["before_legacy_baseline"]
    a = results["after_agent_harness"]
    ext = results["external_latency_separation"]
    mem = results["memory_tracemalloc"]

    lines = [
        "=== MITT AI Agent Harness Benchmark Report ===",
        f"Iterations/path: {results['config']['iterations_per_path']} | "
        f"Users: {results['config']['synthetic_users']} | "
        f"Token budget: {results['config']['context_token_budget']}",
        "",
        "[Before: Unoptimized Legacy Baseline (uncached full load + 2 LLM calls/turn)]",
        f"  Total Latency:   P50={b['latency']['p50_ms']}ms  P95={b['latency']['p95_ms']}ms  P99={b['latency']['p99_ms']}ms",
        f"  Context Prep:    P50={b['context_prep']['p50_ms']}ms  P95={b['context_prep']['p95_ms']}ms  P99={b['context_prep']['p99_ms']}ms",
        f"  DB Queries/turn: avg={b['avg_db_queries']} (max={b['max_db_queries']}) | Cache hit=0.0%",
        f"  Tokens/turn:     avg={b['avg_est_tokens']} (max={b['max_est_tokens']}) | Est cost/1k turns=${b['est_cost_per_1k_turns_usd']}",
        "",
        "[After: Centralized AgentHarness (3-path router + ScopedTTLCache + 2k token budget)]",
    ]
    for pname in ("fast_path", "standard_path", "complex_path"):
        p = a["paths"][pname]
        tl = p["total_latency"]
        cl = p["context_latency"]
        lines.append(
            f"  {pname.upper():13s}: "
            f"P50={tl['p50_ms']}ms  P95={tl['p95_ms']}ms  P99={tl['p99_ms']}ms | "
            f"ctx P95={cl['p95_ms']}ms | "
            f"DB avg={p['avg_db_queries']} | "
            f"tokens avg={p['avg_est_tokens']} (max={p['max_est_tokens']}) | "
            f"cost/1k=${p['est_cost_per_1k_turns_usd']}"
        )

    lines.extend(
        [
            "",
            f"  Overall Context Prep: P50={a['overall_context_prep']['p50_ms']}ms  "
            f"P95={a['overall_context_prep']['p95_ms']}ms  P99={a['overall_context_prep']['p99_ms']}ms",
            f"  Profile Cache:        hits={a['profile_cache']['hits']}  misses={a['profile_cache']['misses']}  "
            f"hit_rate={a['profile_cache']['hit_rate_pct']}%",
            f"  Token Reduction:      {a['token_reduction_vs_baseline_pct']}% "
            f"(avg {b['avg_est_tokens']} -> {a['overall_avg_est_tokens']} tokens/turn)",
            f"  Est Cost/1k Turns:    ${b['est_cost_per_1k_turns_usd']} -> ${a['overall_est_cost_per_1k_turns_usd']}",
            "",
            f"[External Provider Latency Separation (simulated RTT={ext['simulated_provider_rtt_ms']}ms)]",
            f"  Total P50={ext['total_latency']['p50_ms']}ms  "
            f"Provider model_ms P50={ext['provider_model_latency']['p50_ms']}ms  "
            f"Internal overhead P50={ext['internal_harness_overhead']['p50_ms']}ms",
            "",
            "[Memory (tracemalloc steady-state delta)]",
            f"  Start={mem['start_current_kib']} KiB | End={mem['end_current_kib']} KiB | "
            f"Delta={mem['delta_current_kib']} KiB | Peak={mem['peak_kib']} KiB",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MITT AI Agent Harness benchmarks.")
    parser.add_argument("--iterations", type=int, default=40, help="Iterations per execution path.")
    parser.add_argument(
        "--simulated-rtt-ms",
        type=float,
        default=40.0,
        help="Simulated external LLM latency in ms for latency separation check.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output instead of text.")
    args = parser.parse_args()

    results = run_benchmark(
        iterations_per_path=args.iterations,
        simulated_rtt_ms=args.simulated_rtt_ms,
    )
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_report(results))


if __name__ == "__main__":
    main()

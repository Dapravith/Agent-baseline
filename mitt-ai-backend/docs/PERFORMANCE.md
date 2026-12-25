# MITT AI Performance Architecture & Measurements

This document compares MITT AI's provisional performance targets against actual measured in-process benchmark results from `scripts/benchmark_harness.py`, breaks down latency by execution phase, and separates internal harness overhead from external LLM provider latency.

## 1. Provisional Targets vs Actual Measured Results

> **Measurement Scope**: All measured values below come from running `.venv/bin/python scripts/benchmark_harness.py` (40 iterations per path, 5 synthetic users, 60 historical messages + 30 tasks + 15 memories + 8 reminders per user, local SQLite, deterministic `OfflineTestDoubleProvider`). Live PostgreSQL + live LLM provider latency has not yet been measured in production and is tracked under Pending Live Verification.

| Metric | Provisional Target | Actual Measured (In-Process Harness) | Status |
| :--- | :--- | :--- | :--- |
| `FAST_PATH` P50 / P95 / P99 (in-process) | `< 15 ms` / `< 30 ms` / `< 50 ms` | `5.623 ms` / `11.602 ms` / `23.392 ms` | Met (in-process) |
| `STANDARD_PATH` internal overhead P50 / P95 | `< 20 ms` / `< 40 ms` | `8.118 ms` / `12.490 ms` (P99 `15.148 ms`) | Met (in-process) |
| `COMPLEX_PATH` internal overhead P50 / P95 | `< 25 ms` / `< 50 ms` | `7.515 ms` / `10.054 ms` (P99 `10.492 ms`) | Met (in-process) |
| Context Preparation P50 / P95 / P99 | `< 10 ms` / `< 20 ms` / `< 30 ms` | `3.326 ms` / `6.724 ms` / `9.288 ms` | Met (in-process) |
| Deterministic Routing P50 / P95 | `< 1 ms` / `< 2 ms` | `0.021–0.056 ms` / `0.027–0.062 ms` | Met |
| Profile Cache Hit Rate (steady state) | `>= 90%` | `96.3%` (`260` hits / `10` misses) | Met |
| Context Token Budget Cap | `<= 2,000` tokens/turn | Max `1,019` tokens/turn (avg `387.5`) | Met |
| Steady-State Memory Growth (`tracemalloc`) | `< 4 MiB` / 60–120 runs | `+351.29 KiB` (peak `445.17 KiB`) over 120 runs | Met |
| End-to-End Live LLM `STANDARD_PATH` P95 | `< 2,500 ms` (incl. provider RTT) | Not measured live (see §3 simulated RTT) | Pending live check |

## 2. Phase-by-Phase Latency Breakdown

Measured by `AgentHarness` `PhaseMetrics` (`routing_ms`, `context_ms`, `model_ms`, `tool_ms`, `total_ms`):

| Path | Routing P50 / P95 | Context Prep P50 / P95 | Model (Offline Double) P50 / P95 | Total P50 / P95 / P99 | Avg DB Queries |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FAST_PATH` | `0.021 / 0.027 ms` | `1.720 / 4.870 ms` | `0.000 / 0.000 ms` | `5.623 / 11.602 / 23.392 ms` | `4.50` |
| `STANDARD_PATH` | `0.047 / 0.055 ms` | `4.406 / 9.402 ms` | `0.060 / 0.073 ms` | `8.118 / 12.490 / 15.148 ms` | `7.75` |
| `COMPLEX_PATH` | `0.056 / 0.062 ms` | `3.367 / 3.750 ms` | `0.061 / 0.072 ms` | `7.515 / 10.054 / 10.492 ms` | `8.00` |

### Why DB Query Counts Include Writes

Each `AgentHarness.run()` executes two short transactions:
1. **Read phase**: session lookup + intent-scoped context slices (profile lookup is skipped on cache hit — 0 `user_profiles` SQL queries) + daily spend-budget check (for LLM paths).
2. **Write phase**: `INSERT` user message, `INSERT` assistant message, `INSERT` spend ledger usage (LLM paths), and `INSERT` audit event.

By contrast, `ContextRetriever` enforces:
- Projected column queries (zero `SELECT *`).
- Bounded limits (`retrieval_max_messages=10`, `retrieval_max_tasks`, `retrieval_max_memories`, `retrieval_max_reminders`).
- Intent-scoped slice selection (e.g., `GENERAL_CHAT` never queries `tasks` or `reminders`; `DAILY_PLANNING` never queries `memories`).
- Reminder batch dispatch (`ReminderService.dispatch_due_reminders`) uses 3 constant `SELECT` queries regardless of batch size (eliminating N+1 queries, verified by `test_reminder_dispatch_eliminates_n_plus_1`).

## 3. External Provider Latency Separation

External LLM API calls dominate wall-clock latency in production (`300 ms` to `3,000+ ms`) and are outside application control. To prevent external latency from starving database pools or masking internal regressions:

1. **DB sessions are strictly closed before model inference**: `AgentHarness` exits `transaction_scope` before transitioning to `MODEL_RUNNING`.
2. **Phase metrics isolate `model_ms`**: `PhaseMetrics` records `routing_ms`, `context_ms`, `model_ms`, `tool_ms`, and `total_ms` independently.
3. **Simulated external RTT verification (`40.0 ms` fixed provider delay, 10 runs)**:
   - `Total P50`: `52.907 ms`
   - `Provider model_ms P50`: `45.747 ms`
   - `Internal harness overhead P50` (`total_ms - model_ms`): `6.001 ms`

## 4. Connection Pooling & Caching

- **Database Pooling**:
  - Sync (`src/mitt_ai/db/session.py`) and Async (`src/mitt_ai/db/async_session.py`) engines use SQLAlchemy `QueuePool` / `AsyncAdaptedQueuePool` for PostgreSQL with configurable `pool_size` and `max_overflow` and `sync_pool_metrics` / `pool_metrics` instrumentation.
- **HTTP Connection Pooling**:
  - `HttpxTelegramTransport` (`src/mitt_ai/telegram/transport.py`) reuses a single persistent `httpx.Client` configured with `httpx.Limits`, avoiding per-request TCP/TLS handshake overhead.
- **Scoped Profile Caching**:
  - `ScopedTTLCache[ProfileSnapshot]` (`src/mitt_ai/core/cache.py`) is thread-safe, bounded (`max_entries=1024`), scoped by `(user_id, scope)`, and invalidated immediately on profile mutation. Mutable task and reminder lists are never cached across requests.

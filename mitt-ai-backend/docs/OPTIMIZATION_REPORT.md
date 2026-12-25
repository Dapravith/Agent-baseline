# MITT AI Optimization Report

## 1. Executive Summary

MITT AI has been upgraded from a direct orchestrator flow to a centralized, production-hardened **Agent Harness** (`src/mitt_ai/agent/harness.py`) backed by an explicit 14-state FSM, deterministic 3-path routing, risk-classified tool execution, bounded token-budgeted context retrieval, profile TTL caching, and resilience/UX controls (`CircuitBreaker`, `RetryWithJitter`, `BoundedConcurrencyGuard`, `GracefulShutdownManager`, persistent pooled `HttpxTelegramTransport`, and `TelegramUXController`).

On the reproducible synthetic benchmark (`scripts/benchmark_harness.py`, 120 measured harness runs across 5 users):
- **Token consumption dropped by 85.44%** (`2,660.8` -> `387.5` avg tokens/turn).
- **Estimated LLM cost per 1,000 turns dropped by 85.44%** (`$5.3216` -> `$0.7750` at `$0.002 / 1k tokens`).
- **Profile cache hit rate reached 96.3%** (`260` hits / `10` misses).
- **In-process harness overhead stayed under `13 ms` P95** (`FAST_PATH` P95 `11.602 ms`, `STANDARD_PATH` P95 `12.490 ms`, `COMPLEX_PATH` P95 `10.054 ms`), with steady-state memory growth of only `+351.29 KiB` (`tracemalloc`).

## 2. Token & Cost Comparison

| Workload | Avg Tokens / Turn | Max Tokens / Turn | Est. Cost / 1,000 Turns (`$0.002/1k`) | Reduction vs Legacy |
| :--- | :---: | :---: | :---: | :---: |
| Legacy Unoptimized Baseline | `2,660.8` | `2,670` | `$5.3216` | — |
| `AgentHarness` — `FAST_PATH` | `121.8` | `338` | `$0.2435` | `-95.42%` |
| `AgentHarness` — `STANDARD_PATH` | `573.6` | `1,019` | `$1.1472` | `-78.44%` |
| `AgentHarness` — `COMPLEX_PATH` | `467.2` | `737` | `$0.9344` | `-82.44%` |
| **`AgentHarness` — Combined Avg** | **`387.5`** | **`1,019`** | **`$0.7750`** | **`-85.44%`** |

## 3. Classification of Evidence

To avoid overstating claims, every optimization result is explicitly categorized below:

### A. Measured Improvements (Reproducible Local Benchmarks)
- **85.44% token & estimated cost reduction** via deterministic routing + intent-driven `ContextRetriever` with a `2,000`-token cap (`scripts/benchmark_harness.py`).
- **96.3% profile cache hit rate** via `ScopedTTLCache[ProfileSnapshot]` (`0` `user_profiles` SQL queries on warm turns).
- **Sub-10 ms context preparation P99** (`P50=3.326 ms`, `P95=6.724 ms`, `P99=9.288 ms`).
- **Bounded memory growth** (`+351.29 KiB` delta, `445.17 KiB` peak over 120 runs via `tracemalloc`).
- **N+1 query elimination** in reminder dispatch (constant 3 `SELECT`s for 30 due reminders, verified in `tests/test_query_and_context_optimization.py`).

### B. Mock-Tested Behavior (Deterministic Unit & Integration Tests)
- **External LLM latency separation** (`45.747 ms` simulated provider RTT vs `6.001 ms` internal harness overhead using `SimulatedLatencyProvider`).
- **Circuit breaker & retry semantics** (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`, non-idempotent retry skip) tested with injectable clocks in `tests/test_resilience_and_ux.py`.
- **Telegram UX controls** (typing indicators, edit rate-limiting, duplicate/obsolete reply suppression, secret redaction) tested with `FakeTelegramTransport`.
- **Prompt-injection isolation, tool risk enforcement, timeouts, cancellation, loop guard, and checkpoint recovery** tested in `tests/test_agent_harness.py`.
- **High-concurrency stress & cache invalidation** (48 concurrent requests across 12 threads) tested in `tests/test_stress_and_memory.py`.

### C. Proposed Targets (Provisional SLOs)
- `FAST_PATH` P95 `< 30 ms` (in-process), `STANDARD_PATH` internal overhead P95 `< 40 ms`, `COMPLEX_PATH` internal overhead P95 `< 50 ms`.
- Context preparation P95 `< 20 ms`, profile cache hit rate `>= 90%`, context tokens `<= 2,000`.
- Live end-to-end `STANDARD_PATH` P95 `< 2,500 ms` (including external LLM RTT).

### D. Pending Live Verification
- **PostgreSQL 16 under production concurrency**: current benchmarks ran on local SQLite; PG16 connection pool saturation, lock contention, and `EXPLAIN ANALYZE` index plans should be verified against a live PG16 instance with production-scale row counts (`> 100k` messages/tasks).
- **Live LLM provider latency & real token billing**: actual provider tokenization and streaming/non-streaming RTT (OpenAI / Anthropic / Gemini / OpenRouter) must be measured in staging with `MITT_LIVE_LLM_ENABLED=true`.
- **Live Telegram Bot API rate limits**: `HttpxTelegramTransport` connection reuse and `TelegramUXController` `min_edit_interval_seconds` should be validated under real Telegram 429 retry-after conditions.

### E. Remaining Risks
- **In-process cache coherence across multiple replicas**: `ScopedTTLCache` is process-local. Deploying `> 1` backend replica requires either sticky sessions, short TTLs, or a shared Redis cache with pub/sub invalidation to avoid cross-replica profile staleness.
- **Regex-based deterministic routing edge cases**: unusual phrasing or mixed Khmer/English queries could occasionally misclassify between `FAST_PATH` and `STANDARD_PATH`; monitor `intent` / `route_reason` telemetry and expand regression evals as real traffic is observed.
- **Uncommitted-read cache race on profile update**: `ProfileService.update_profile` invalidates the cache inside the transaction before commit; under extreme concurrent read/write contention on the same user, a reader could briefly repopulate the pre-commit snapshot until TTL expiry. Moving cache invalidation to a post-commit hook is recommended for future hardening.
- **In-memory `GracefulShutdownManager` & `ExecutionCheckpoint`**: checkpoints are serializable (`to_dict`/`from_dict`) but not yet persisted to a dedicated database table across full process crashes; persisting checkpoints to Postgres is the next step for cross-restart resumability.

# MITT AI Benchmarks

All numbers in this document are reproducible outputs from `scripts/benchmark_harness.py` and `tests/test_stress_and_memory.py` executed in `/Users/rothadapravith/Desktop/agent-baseline/mitt-ai-backend`.

## 1. Reproducible Commands

```bash
cd /Users/rothadapravith/Desktop/agent-baseline/mitt-ai-backend

# Run full Before vs After harness benchmark (human-readable)
.venv/bin/python scripts/benchmark_harness.py

# Emit machine-readable JSON output
.venv/bin/python scripts/benchmark_harness.py --json

# Customize iteration count or simulated external LLM RTT
.venv/bin/python scripts/benchmark_harness.py --iterations 100 --simulated-rtt-ms 100

# Run high-concurrency stress, cache invalidation, duplicate prevention, and tracemalloc tests
.venv/bin/pytest tests/test_stress_and_memory.py
```

## 2. Benchmark Environment & Synthetic Dataset

- **Dataset**: 5 synthetic users in an isolated temporary SQLite database. Per user:
  - 60 historical conversation messages + 1 conversation summary
  - 15 memories across `project` (`BPC`, `OPS`) and `preference` categories
  - 30 tasks (5 due today, 5 overdue, 20 upcoming)
  - 8 upcoming reminders
- **Workload**: 40 iterations per path (`FAST_PATH`, `STANDARD_PATH`, `COMPLEX_PATH`) = 120 measured harness runs after warmup, plus 40 legacy baseline runs and 10 simulated-RTT runs.
- **LLM Provider**: `OfflineTestDoubleProvider` (deterministic in-process double; zero network variance) + `SimulatedLatencyProvider(delay_ms=40.0)` for latency separation.
- **Cost Model**: `estimated_cost_per_1k_tokens_usd = $0.002` (default `Settings`).

## 3. Measured Before vs After Results

### Summary Comparison

| Metric | Before (Legacy Unoptimized Baseline) | After (`AgentHarness` 3-Path + Cache + 2k Budget) | Delta |
| :--- | :---: | :---: | :---: |
| Profile Cache Hit Rate | `0.0%` | `96.3%` (`260` hits / `10` misses) | `+96.3 pp` |
| LLM Calls per Turn | `2.00` (classifier + main) | `0.0` (`FAST_PATH`) / `<= 1.0` (`STANDARD`/`COMPLEX`) | `-50%` to `-100%` |
| Avg Estimated Tokens / Turn | `2,660.8` (max `2,670`) | `387.5` (max `1,019`) | `-85.44%` |
| Est. Cost per 1,000 Turns | `$5.3216` | `$0.7750` | `-85.44%` |
| Steady-State Memory Delta (`tracemalloc`) | N/A | `+351.29 KiB` (peak `445.17 KiB`) | Bounded |

> **Note on Latency Comparison**: The legacy baseline only performs read queries + in-process mock LLM calls without persisting conversation messages, spend-ledger rows, or audit events (`P50=1.179 ms`). The `AgentHarness` runs perform full end-to-end execution including message persistence, spend-ledger writes, audit logging, FSM transitions, and prompt-injection checks (`P50=5.623–8.118 ms`). In live production where each LLM call adds `300–2,000+ ms`, eliminating the classifier LLM call and routing `FAST_PATH` requests without an LLM yields the primary user-perceived latency reduction.

### Per-Path `AgentHarness` Measurements (40 Iterations Each)

| Path | Total P50 | Total P95 | Total P99 | Context Prep P95 | Avg DB Queries | Avg Tokens (Max) | Est. Cost / 1k Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FAST_PATH` | `5.623 ms` | `11.602 ms` | `23.392 ms` | `5.146 ms` | `4.50` | `121.8` (`338`) | `$0.2435` |
| `STANDARD_PATH` | `8.118 ms` | `12.490 ms` | `15.148 ms` | `7.956 ms` | `7.75` | `573.6` (`1,019`) | `$1.1472` |
| `COMPLEX_PATH` | `7.515 ms` | `10.054 ms` | `10.492 ms` | `3.735 ms` | `8.00` | `467.2` (`737`) | `$0.9344` |
| **Overall Context Prep** | `3.326 ms` | `6.724 ms` | `9.288 ms` | — | — | — | — |

### External Provider Latency Separation (`simulated_rtt_ms = 40.0`)

| Metric | P50 |
| :--- | :---: |
| Total Turn Latency | `52.907 ms` |
| External Provider `model_ms` | `45.747 ms` |
| Internal Harness Overhead (`total_ms - model_ms`) | `6.001 ms` |

## 4. Stress & Memory Test Results (`tests/test_stress_and_memory.py`)

Executed via `.venv/bin/pytest tests/test_stress_and_memory.py` (`4 passed in 1.60s`):

1. `test_high_concurrency_stress_with_bounded_guard_and_fifo_ordering`: 48 concurrent requests across 6 users and 12 worker threads through `AgentHarness` + `BoundedConcurrencyGuard` + `CircuitBreaker` — 100% `COMPLETED`, zero leaked active/queued slots (`active=0, queued=0, tracked_conversations=0`).
2. `test_cache_invalidation_under_concurrent_mutation`: concurrent profile readers + writers verifying immediate post-mutation cache invalidation with zero stale reads.
3. `test_duplicate_execution_prevention_across_confirmation_ux_and_loop_guard`: verifies idempotent single-use task confirmation replay (1 task created), `TelegramUXController` duplicate and superseded-turn reply suppression (1 message sent), and `ExecutionStateMachine` loop guard (`error_code == "loop_detected"`, handler called once).
4. `test_tracemalloc_bounded_memory_growth`: 60 steady-state `AgentHarness` runs after warmup stay well below the `4 MiB` growth threshold.

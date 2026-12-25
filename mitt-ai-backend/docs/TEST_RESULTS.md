# Automated Test, Benchmark & Quality Gate Results

## Verified Commands & Actual Results

| Check | Command | Exit Code | Result |
|---|---|---|---|
| Lint | `.venv/bin/ruff check src tests scripts` | `0` | `All checks passed!` |
| Type Check | `.venv/bin/mypy src` | `0` | `Success: no issues found in 43 source files` |
| Live PostgreSQL 16 Integration (`postgres:16-alpine`) | `MITT_TEST_POSTGRES_URL="postgresql+psycopg://mitt:mitt@127.0.0.1:55433/mitt_ai" .venv/bin/pytest -v tests/test_postgres_integration.py` | `0` | `4 passed, 4 warnings in 1.22s` |
| Pytest + Coverage (Harness & Core Suite) | `.venv/bin/pytest --cov=mitt_ai --cov-report=term-missing --cov-fail-under=80` | `0` | `62 passed, 4 skipped` (PG16 tests skipped when `MITT_TEST_POSTGRES_URL` unset), **88.25% total statement coverage** (3,942 stmts, 463 miss) |
| Sibling `agent-baseline` Suite | `.venv/bin/python run.py --test && .venv/bin/python run.py --eval` | `0` | `48/48` tests passed, `7/7` evals passed |

## Live PostgreSQL 16 Integration Verification

Executed against an ephemeral `postgres:16-alpine` Docker container (`mitt-pg-verify`, removed after completion):

- `test_alembic_upgrade_downgrade_upgrade_cycle`: **PASSED** — verified `upgrade head -> downgrade base -> upgrade head` (`0002_query_context_opt`), health check, and all 14 tables.
- `test_composite_indexes_used_in_explain`: **PASSED** — verified PostgreSQL `EXPLAIN` plans use all 5 composite indexes (`ix_tasks_user_status_project_due`, `ix_tasks_user_cursor`, `ix_memories_user_active_confirmed_imp`, `ix_reminders_status_due_retry`, `ix_conv_msg_user_session_active_created`).
- `test_async_engine_health_pool_and_rollback`: **PASSED** — verified async engine health, `AsyncAdaptedQueuePool` metrics, commit, and rollback isolation.
- `test_full_crud_and_transaction_rollback`: **PASSED** — verified profile/task/memory/reminder CRUD, optimistic locking (`ConflictError`), and transaction rollback on error.

## Latest Agent Harness Benchmark Summary

Measured via `.venv/bin/python scripts/benchmark_harness.py` (40 iterations/path, 5 synthetic users, 2,000-token budget; see `docs/BENCHMARKS.md` for full breakdown):

| Metric | Measured Result |
|---|---|
| `FAST_PATH` Latency (P50 / P95 / P99) | `5.391 ms` / `10.976 ms` / `11.341 ms` (avg `4.5` DB queries, `121.8` tokens) |
| `STANDARD_PATH` Latency (P50 / P95 / P99) | `8.274 ms` / `13.357 ms` / `14.792 ms` (avg `7.75` DB queries, `573.6` tokens) |
| `COMPLEX_PATH` Latency (P50 / P95 / P99) | `7.881 ms` / `13.280 ms` / `13.694 ms` (avg `8.0` DB queries, `467.2` tokens) |
| Context Prep Latency (P50 / P95 / P99) | `3.411 ms` / `6.685 ms` / `8.927 ms` (`96.3%` profile cache hit rate, `260/270`) |
| Token & Cost Reduction vs. Legacy Baseline | **-85.44%** (`2,660.8 -> 387.5` avg tokens/turn; `$5.3216 -> $0.7750` / 1k turns) |
| Steady-State Memory Delta (`tracemalloc`) | `+351.48 KiB` (peak `445.41 KiB`) |

## Before vs. After Performance Comparison (Measured)

Synthetic dataset: 200 messages, 80 memories, 150 tasks, 50 due reminders.

| Operation | Before (Baseline) | After (Optimized) | Improvement |
|---|---|---|---|
| Reminder dispatch (50 due) — SQL count | `201` queries (N+1) | **`5` statements (`3` SELECTs)** | **-97.5% queries** |
| Reminder dispatch (50 due) — Execution time | `20.11 ms` | **`8.56 ms`** | **2.35x faster** |
| Context prep (`general_chat`) — Rows returned | `431` rows (`SELECT *`) | **`11` rows** (projected) | **-97.4% rows** |
| Context prep (`general_chat`) — Latency p50 / p95 / p99 | `2.55 / 3.66 / 4.78 ms` | **`0.33 / 0.57 / 1.82 ms`** | **7.7x faster p50** |
| Context prep (`daily_planning`) — Queries / Rows / p50 | `5` / `431` / `2.55 ms` | **`3` / `11` / `0.55 ms`** | **4.6x faster p50** |
| Context prep (`list_memory`) — Queries / Rows / p50 | `5` / `431` / `2.55 ms` | **`1` / `6` / `0.51 ms`** | **5.0x faster p50** |
| `ProfileCache` hit rate (90 requests) | No cache | **89 hits / 1 miss (98.9%)** | Eliminates repeated profile reads |

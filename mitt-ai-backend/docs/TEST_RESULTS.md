# Automated Test, Benchmark & Quality Gate Results

## Verified Commands & Actual Results

| Check | Command | Exit Code | Result |
|---|---|---|---|
| Lint | `.venv/bin/ruff check src tests` | `0` | `All checks passed!` |
| Type Check | `.venv/bin/mypy src` | `0` | `Success: no issues found in 33 source files` |
| Alembic Migrations (SQLite & PG16) | `alembic upgrade head && downgrade base && upgrade head` | `0` | Verified on SQLite and live PostgreSQL 16 (`0001` + `0002`) |
| Pytest + Coverage | `.venv/bin/pytest --cov=mitt_ai --cov-fail-under=80` | `0` | `18 passed`, **89.24% total statement coverage** |
| Sibling `agent-baseline` Suite | `python run.py --test && python run.py --eval` | `0` | `45/45` tests passed, `7/7` evals passed |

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

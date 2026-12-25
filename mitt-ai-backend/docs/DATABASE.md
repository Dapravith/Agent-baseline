# Database Design, Migrations & Query Optimization

## Migrations
- `0001_initial_schema`: 12 core relational tables (`users`, `user_profiles`, `conversation_sessions`, `conversation_messages`, `memories`, `tasks`, `pending_confirmations`, `reminders`, `notification_deliveries`, `processed_updates`, `audit_events`, `spend_ledger`).
- `0002_query_context_opt`: Adds `conversation_summaries`, retention/ranking columns (`is_deleted`, `expires_at`, `importance`, `project`, `is_confirmed`, `is_sensitive`), and 8 composite indexes:
  - `ix_conv_msg_user_session_active_created(user_id, session_id, is_deleted, created_at)`
  - `ix_conv_sum_user_session_created(user_id, session_id, created_at)`
  - `ix_memories_user_active_confirmed_imp(user_id, is_deleted, is_confirmed, importance, updated_at)`
  - `ix_memories_user_project(user_id, project, is_deleted)`
  - `ix_tasks_user_status_project_due(user_id, status, project, due_date)`
  - `ix_tasks_user_status_priority_due(user_id, status, priority, due_date)`
  - `ix_tasks_user_cursor(user_id, created_at, id)`
  - `ix_reminders_status_due_retry(status, remind_at_utc, next_retry_at_utc)`
  - `ix_reminders_user_status_due_id(user_id, status, remind_at_utc, id)`

## Connection Pooling & Async Access
- Sync engine (`src/mitt_ai/db/session.py`): `QueuePool` with `pool_pre_ping=True`, `pool_size=10`, `max_overflow=20`, `pool_timeout=30`, `pool_recycle=1800`.
- Async engine (`src/mitt_ai/db/async_session.py`): `AsyncAdaptedQueuePool` via `sqlalchemy[asyncio]` + `psycopg` v3 async driver (`postgresql+psycopg://`), verified live against PostgreSQL 16 (`ASYNC HEALTH: True`).

## PostgreSQL 16 `EXPLAIN ANALYZE` Evidence
Verified against live `postgres:16-alpine` (400 messages, 150 memories, 300 tasks, 100 reminders):
- `recent_messages`: `Index Scan Backward using ix_conv_msg_user_session_active_created` — **0.050 ms** (`rows=10`, zero sort).
- `ranked_memories`: `Index Scan Backward using ix_memories_user_active_confirmed_imp` — **0.043 ms** (`rows=25`, zero sort).
- `project_tasks`: `Index Scan using ix_tasks_user_status_project_due` — **0.035 ms** (`rows=10`, zero sort).
- `due_reminders`: **0.087 ms** (batched with 2 `IN` queries for profiles & deliveries — eliminates N+1).

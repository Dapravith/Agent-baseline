# MITT AI Architecture

## Modular Monolith Design

MITT AI runs as a single deployable Python 3.12 FastAPI service organized into explicit domain modules:

- **Core** (`src/mitt_ai/core/`): `Settings` (`pydantic-settings`, default `Asia/Phnom_Penh`), redacted structured JSON logging (`logging.py`), typed domain errors (`errors.py`).
- **Database** (`src/mitt_ai/db/`, `alembic/`): SQLAlchemy 2.0 ORM models, transactional session scope (`transaction_scope`), PostgreSQL & SQLite compatible Alembic migrations.
- **Reusable SDK** (`../packages/unified_llm`): Independent `unified-llm==0.2.0` package with `OfflineTestDoubleProvider`, `OpenRouterProvider`, sync/async clients, and strict error/usage typing.
- **Agent Core** (`src/mitt_ai/agent/`): `MittOrchestrator`, `emotion.py` (English + Khmer emotional cues & listening-vs-advice mode), `tools.py` (allowlisted tool registry), `prompts.py`, `state.py`.
- **Application Services** (`src/mitt_ai/services/`): `ProfileService`, `MemoryService`, `TaskService`, `ReminderService` + `ReminderScheduler` (APScheduler), `AuditService` (audit log + spend ledger).
- **Interfaces** (`src/mitt_ai/telegram/`, `src/mitt_ai/api/`): Private Telegram bot (11 commands + inline callbacks + update deduplication) and FastAPI REST/webhook endpoints.

## Mandatory Data Flow

```text
Telegram Update / API Request
  -> Authentication (authorized_telegram_user_ids / X-User-Id / webhook secret)
  -> Update Deduplication (processed_updates) & Input Validation (1..1000 chars)
  -> Agent Intent & Emotional Assessment (Khmer/English, listening vs advice vs task)
  -> Tool/Action Authorization & Confirmation Token Creation (SHA-256 hash + TTL)
  -> Explicit User Confirmation (Inline Button Callback or /confirm API + idempotency_key)
  -> Application Service (TaskService / ReminderService / MemoryService)
  -> Database Transaction (SQLAlchemy commit / rollback + AuditEventRow)
  -> Notification Delivery (TelegramTransport + NotificationDelivery dedup)
  -> Updated Persistent State
```

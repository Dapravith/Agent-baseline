# Architecture Decision Records (ADRs)

## ADR-001: Modular Monolith with FastAPI + SQLAlchemy 2.0
Single deployable service with explicit internal boundaries (`core`, `db`, `agent`, `services`, `telegram`, `api`). Avoids premature microservices and distributed transaction overhead while preserving clean extraction paths.

## ADR-002: Independent `unified_llm` SDK (OpenRouter First; T11–T13 Deferred)
`unified-llm==0.2.0` lives in `../packages/unified_llm` with zero required runtime dependencies and zero imports from MITT AI. Only `OfflineTestDoubleProvider` and `OpenRouterProvider` are implemented; native OpenAI, Anthropic, and Gemini adapters remain deferred until required.

## ADR-003: Two-Phase SHA-256 Confirmation for Conversational Writes
Natural-language task extraction only creates a `PendingConfirmation` row with a SHA-256 `action_hash` and short TTL (`300s`). Committing a task requires user-scoped confirmation + `idempotency_key`, preventing duplicate or unintended writes.

## ADR-004: Persistent Database as Reminder Source of Truth
APScheduler (`BackgroundScheduler`) polls and reconciles due reminders from PostgreSQL/SQLite (`reminders` + `notification_deliveries` unique constraint), ensuring clean restart recovery, quiet-hours deferral, retry backoff, and zero duplicate deliveries.

## ADR-005: Structural Non-Persistence of Inferred Emotions
Emotional assessments (`src/mitt_ai/agent/emotion.py`) are strictly ephemeral per turn. `MemoryService` rejects `"emotion"` categories and `TaskDraft` schemas exclude mood/emotion fields.

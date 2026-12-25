# Implementation Plan (Phases 1–9)

1. **Phase 1 — Foundation (T01–T07)**: FastAPI modular monolith scaffold, `pyproject.toml`, `pydantic-settings` config (`Asia/Phnom_Penh`), redacted JSON logging, typed domain errors, SQLAlchemy 2.0 models, Alembic initial migration, CI baseline.
2. **Phase 2 — Unified LLM SDK (T08–T18; T11–T13 Deferred)**: Reusable `unified-llm==0.2.0` package with `OfflineTestDoubleProvider`, `OpenRouterProvider`, sync/async clients, capability checks, timeouts, retries, usage/cost tracking, isolated install tests. Native OpenAI/Anthropic/Gemini adapters deferred.
3. **Phase 3 — Agent Core (T19–T27)**: `MittOrchestrator`, versioned prompts, `IntentType`, `AgentToolRegistry`, bilingual Khmer/English intent routing, input/step/spend guardrails.
4. **Phase 4 — Profile & Memory (T28–T36)**: `ProfileService` & `MemoryService` with consent enforcement, deduplication, retrieval, correction, `/forget` deletion, and structural exclusion of inferred emotions.
5. **Phase 5 — Emotional Awareness (T37–T41)**: `emotion.py` detecting English & Khmer cues, separating listening-only from advice requests, avoiding unsupported assumptions and dependency.
6. **Phase 6 — Task Management (T42–T52)**: `TaskService` with English/Khmer task extraction, timezone-aware deadlines, two-phase SHA-256 confirmation, CRUD, completion, prioritization, projects, overdue detection, optimistic locking, and duplicate prevention.
7. **Phase 7 — Smart Reminders (T53–T60)**: `ReminderService` + `ReminderScheduler` (APScheduler) with persistent storage, `Asia/Phnom_Penh` timezone, one-time/daily/weekly recurrence, quiet hours, snooze, cancel, retries, delivery deduplication, and restart recovery.
8. **Phase 8 — Telegram Integration (T61–T68)**: Private `TelegramBotService` with allowlisted user auth, update deduplication, inline confirmation/snooze buttons, all 11 commands, FastAPI webhook/REST endpoints, and fake/HTTPX transports.
9. **Phase 9 — Quality & Release (T69–T80)**: Comprehensive pytest suite (`>=80%` overall, `>=90%` critical logic), `ruff`, `mypy`, non-root `Dockerfile`, `docker-compose.yml`, GitHub Actions CI, independent review, and complete documentation.

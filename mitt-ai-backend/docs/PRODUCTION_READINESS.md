# Production Readiness Assessment

> **Recommendation**: **Ready for Local / Controlled Private Staging Demo**. **BLOCKED for Public Production Release** until external live controls below are verified.

| Control | Scope | Evidence | Status | Remaining Risk | Next Action |
|---|---|---|---|---|---|
| Modular monolith API, DB schema & Alembic migrations | Local / Staging | `alembic upgrade/downgrade/upgrade`, `14/14` pytest | **Verified** | SQLite tested locally; live Postgres container tested via Compose | Run full pytest against live PostgreSQL 16 in CI service container |
| Reusable `unified_llm` SDK (`v0.2.0`) | SDK / Local | Isolated venv install + fake-transport contract tests | **Verified** | T11–T13 native adapters deferred | Implement only if multi-provider routing is required |
| Coverage, Lint & Type Gates | Local / CI | `90.96%` coverage, `ruff` 0 errors, `mypy` 0 errors | **Verified** | Starlette `httpx` deprecation warning in TestClient | Monitor FastAPI/Starlette minor upgrade |
| Two-phase Confirmation, Idempotency, Rollback & Concurrency | Local / Staging | `test_services_and_db.py`, `test_telegram_and_e2e.py` | **Verified** | Multi-worker DB row locking (`SELECT ... FOR UPDATE`) needed under high concurrency | Add row-level locks when scaling past 1 worker |
| Reminder Quiet Hours, Dedup, Retries & Restart Recovery | Local / Staging | `test_reminders_and_recovery.py` | **Verified** | APScheduler runs in-process | Use leader election or dedicated worker when running >1 replica |
| Live OpenRouter Integration & Khmer Human Rubric | Live Integration | Fake-transport verified; live API not called | **Untested** | Live model latency & Khmer nuance unmeasured | Run opt-in live evaluation with authorized API key |
| Live Telegram Bot Delivery | Live Integration | `FakeTelegramTransport` verified; live token absent | **Untested** | Webhook TLS & Telegram rate limits unverified live | Configure HTTPS webhook & test with private bot token |
| Production Auth (JWT/OAuth2), KMS Secrets, Hard Provider Spend Caps, Load Tests, Monitoring & Rollback Drill | Public Release | Local header/allowlist auth & env vars only | **Untested (Blocks Public Release)** | Unauthorized API access, secret leakage, unmonitored failures | Implement IdP auth, KMS rotation, provider spend cap, load tests, and rollback drill before public release |

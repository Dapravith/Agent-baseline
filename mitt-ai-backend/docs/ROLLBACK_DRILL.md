# Staging Rollback Drill Checklist & Recovery Verification

This runbook defines the repeatable staging rollback drill for `mitt-ai-backend`. Execute this drill before every production release candidate and record results in the sign-off log.

## Recovery Targets

- **RTO (Recovery Time Objective)**: <= 10 minutes from rollback decision to verified healthy service.
- **RPO (Recovery Point Objective)**: 0 committed task/reminder/audit rows lost during application-only rollback; <= 5 minutes when restoring from a PostgreSQL PITR/snapshot.

## 1. Pre-Drill Preparation

- [ ] Confirm staging is running the known-good baseline image digest (`BASELINE_DIGEST`) and record it.
- [ ] Capture a pre-drill PostgreSQL backup snapshot:
  ```bash
  pg_dump --format=custom --file="backup_pre_drill_$(date -u +%Y%m%dT%H%M%SZ).dump" "$MITT_DATABASE_URL"
  ```
- [ ] Record the current Alembic schema revision:
  ```bash
  .venv/bin/alembic current
  ```
- [ ] Verify baseline endpoints return HTTP `200`:
  ```bash
  curl -sf http://localhost:8000/health
  curl -sf http://localhost:8000/ready
  curl -sf http://localhost:8000/metrics | head -n 20
  ```
- [ ] Confirm alert rules in `docs/alerts.yml` are loaded in Prometheus and no critical alerts are firing.

## 2. Controlled Fault / Candidate Deployment

- [ ] Deploy the release candidate image (`CANDIDATE_DIGEST`) to staging.
- [ ] If the candidate includes a schema migration, run `.venv/bin/alembic upgrade head` and verify `.venv/bin/alembic current`.
- [ ] Inject or simulate a rollback trigger (e.g., elevated 5xx error rate, elevated p95 latency, or failed readiness check) and verify the corresponding alert in `docs/alerts.yml` transitions to `FIRING`.
- [ ] Record the drill start timestamp (`T0`).

## 3. Rollback Execution

### 3.1 Optional Live-Integration Kill Switch (If External Spend or Webhook Loop Triggered Rollback)

- [ ] Set `MITT_LIVE_LLM_ENABLED=false` and `MITT_LLM_PROVIDER=offline`.
- [ ] Unset `MITT_OPENROUTER_API_KEY` and `MITT_TELEGRAM_BOT_TOKEN` if isolating external providers.

### 3.2 Application Rollback

- [ ] Redeploy the previous immutable image digest (`BASELINE_DIGEST`):
  ```bash
  docker compose pull mitt-ai
  MITT_IMAGE_DIGEST="$BASELINE_DIGEST" docker compose up -d --no-build mitt-ai
  ```
- [ ] Confirm container startup logs show zero uncaught tracebacks and zero secret/PII leakage.

### 3.3 Database Rollback (Only If Schema Changed)

- [ ] Prefer backward-compatible (expand/contract) migrations so code rollback does not require immediate schema downgrade.
- [ ] If a destructive schema rollback is strictly required:
  1. Confirm the pre-drill backup dump from Section 1 is readable (`pg_restore --list <dump>`).
  2. Downgrade exactly one revision:
     ```bash
     .venv/bin/alembic downgrade -1
     ```
  3. Verify `.venv/bin/alembic current` matches the baseline revision recorded in Section 1.

## 4. Recovery Verification Criteria

All criteria below must pass before declaring recovery complete (`T1`):

- [ ] **Liveness**: `GET /health` returns HTTP `200` with `{"status": "ok", ...}`.
- [ ] **Readiness**: `GET /ready` returns HTTP `200` with `{"status": "ready", "database": true}`.
- [ ] **Metrics**: `GET /metrics` returns HTTP `200` with `text/plain` Prometheus output containing `mitt_db_ready 1` and `mitt_http_requests_total`.
- [ ] **Auth & Rate Limiting**: Unauthenticated requests to `/api/v1/tasks` are rejected (`403`); valid JWT requests succeed (`200`).
- [ ] **Data Integrity**: Pre-drill tasks, user profiles, pending confirmations, and audit records are intact with zero cross-user leakage.
- [ ] **Reminder Recovery**: Pending reminders scheduled during the outage window are picked up without duplicate delivery.
- [ ] **Automated Verification**:
  ```bash
  .venv/bin/pytest tests/test_api_and_security.py tests/test_reminders_and_recovery.py tests/test_load_and_metrics.py
  ```
- [ ] **Alerts Cleared**: All triggered alerts from `docs/alerts.yml` return to `INACTIVE` / `RESOLVED`.
- [ ] **Elapsed Time**: Confirm `T1 - T0 <= 10 minutes`.

## 5. Drill Sign-Off Log

| Date (UTC) | Operator | Baseline Digest | Candidate Digest | Schema Downgraded? | Elapsed (min) | Result | Notes |
|---|---|---|---|---|---|---|---|
| YYYY-MM-DD | | | | No / Yes | | PASS / FAIL | |

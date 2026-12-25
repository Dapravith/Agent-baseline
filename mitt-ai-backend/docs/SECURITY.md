# Security & Privacy Controls

1. **Private Bot & API Authorization**:
   - Telegram updates are restricted to `MITT_AUTHORIZED_TELEGRAM_USER_IDS`; unauthorized users are rejected (`403`) and logged to `audit_events`.
   - Telegram webhook validates `X-Telegram-Bot-Api-Secret-Token` when `MITT_TELEGRAM_WEBHOOK_SECRET` is configured.
   - REST API requires `X-User-Id` (for local MVP; production requires JWT/OAuth2 IdP integration before public exposure).
2. **Confirmation & Action Integrity**:
   - Conversational task creation uses `PendingConfirmation` bound to `(user_id, action_hash=SHA-256(canonical_payload), expires_at)` plus `idempotency_key`. Cross-user confirmations, tampered payloads, and expired tokens are rejected and audited.
3. **Zero-PII / Zero-Secret Logging**:
   - `core/logging.py` enforces an explicit metadata allowlist and scrubs secret patterns (`sk-...`, `Bearer ...`, `api_key=...`). Raw user messages, assistant replies, and credentials are never emitted to logs or `audit_events`.
4. **Emotion Non-Persistence & Consent**:
   - `MemoryService` enforces `UserProfile.memory_consent`, rejects `"emotion"` categories, and supports immediate user deletion via `/forget`.
5. **Budget & Execution Guardrails**:
   - Enforces `max_input_chars`, `per_call_timeout_seconds`, `max_output_tokens`, and 24-hour `spend_ledger` limits (`BudgetExceededError`).
6. **Container Hardening**:
   - `Dockerfile` runs as non-root `app` user on `python:3.12-slim` with no secrets baked into layers.

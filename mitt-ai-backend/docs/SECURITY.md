# Security & Privacy Controls

## 1. Private Bot & API Authorization

- Telegram updates are restricted to `MITT_AUTHORIZED_TELEGRAM_USER_IDS`; unauthorized users are rejected (`403`) and logged to `audit_events`.
- Telegram webhook validates `X-Telegram-Bot-Api-Secret-Token` when `MITT_TELEGRAM_WEBHOOK_SECRET` is configured.
- REST API supports JWT authentication (`HS256` with issuer validation) and per-principal token-bucket rate limiting (`src/mitt_ai/core/security.py`).

## 2. Agent Harness Defense-in-Depth

The centralized `AgentHarness` (`src/mitt_ai/agent/harness.py`) enforces layered security controls before any model inference or tool execution:

1. **Identity & Input Gate**: verifies `authenticated=True`, non-empty `user_id`, and `len(text) <= max_input_chars` before transitioning from `RECEIVED` to `AUTHENTICATED`.
2. **Finite State Machine Bounds**: `ExecutionStateMachine` (`src/mitt_ai/agent/state_machine.py`) rejects illegal transitions (`InvalidStateTransitionError`), enforces `max_steps` (default `6`), and halts repeated identical tool calls (`LoopDetectedError`).
3. **Resilience & Backpressure**: `BoundedConcurrencyGuard` prevents per-chat or global resource exhaustion; `CircuitBreaker` isolates upstream provider failures; `GracefulShutdownManager` cancels superseded turns cleanly.

## 3. Tool Risk Tiers & Execution Guardrails

`ToolExecutionHarness` (`src/mitt_ai/agent/tool_harness.py`) requires every callable tool to be registered in an explicit allowlist with a `ToolSpec` and `ToolRisk` classification:

| Risk Tier | Policy |
| :--- | :--- |
| `READ_ONLY` | Requires matching `required_permissions`; validated against strict Pydantic input/output schemas; bounded by `timeout_seconds`. |
| `REVERSIBLE_WRITE` | Requires matching permissions and strict schema validation; retryable only when explicitly marked `idempotent=True`. |
| `SENSITIVE_WRITE` | Requires explicit user confirmation (`requires_confirmation=True`), `audit_required=True`, and `idempotent=False` (never blindly retried). |
| `EXTERNAL_SIDE_EFFECT` | Requires explicit user confirmation, mandatory audit logging, per-tool timeout, and zero blind retries (`idempotent=False`). |

Unregistered tools, missing permissions, unconfirmed sensitive tools, and schema violations are rejected immediately before handler invocation.

## 4. Untrusted Content Isolation & Prompt-Injection Resistance

- **Structural Delimiters**: `AgentHarness._build_isolated_messages` wraps user input in `<untrusted_user_input>...</untrusted_user_input>` and retrieved database context (summaries, memories, tasks, reminders) in `<untrusted_context_data>...</untrusted_context_data>`.
- **Delimiter Escaping**: `sanitize_untrusted_text()` escapes closing delimiter tags so untrusted text cannot break out of data blocks into system instructions.
- **Explicit Policy Instruction**: system prompts include `_ISOLATION_GUARD_INSTRUCTION`, instructing the model to treat delimited content strictly as data and never bypass confirmation gates or reveal secrets.
- **Deterministic Injection Detection**: `detect_prompt_injection()` flags override attempts (e.g., ignoring prior instructions, bypassing confirmations, requesting system prompts/secrets), suppresses automatic task-drafting, and returns a safe refusal without executing privileged actions.

## 5. Single-Use Expiring Confirmations & Action Integrity

- Conversational task creation and sensitive writes use `PendingConfirmation` (`src/mitt_ai/services/task_service.py`) bound to `(user_id, action_hash=SHA-256(canonical_payload), expires_at)` plus `idempotency_key`.
- Confirmation tokens are single-use (`status: pending -> confirmed/cancelled`), expire automatically after `confirmation_ttl_seconds` (default `300s`), and reject cross-user principal mismatches, tampered payloads, and expired tokens with audit records.
- Replaying the same `idempotency_key` returns the already-created task idempotently instead of creating duplicates.

## 6. Zero-PII / Zero-Secret Telemetry & Redacted Recovery

- `src/mitt_ai/core/logging.py` enforces an explicit `APPROVED_LOG_FIELDS` metadata allowlist (`event`, `run_id`, `user_id`, `channel`, `intent`, `action`, `outcome`, `elapsed_ms`, `step`, `attempt`, `provider`, `model`, `request_id`, `usage`, `error_code`, `status_code`, `reminder_id`, `task_id`) and scrubs secret patterns via `unified_llm.redact_secrets`.
- Raw user messages, assistant replies, memory contents, and credentials are never emitted to application logs or `audit_events`.
- `TelegramUXController.format_recovery_message()` (`src/mitt_ai/telegram/ux.py`) strips Telegram bot tokens, database connection URIs, Bearer tokens, and internal Python file paths before sending concise user-facing error recovery messages.

## 7. Emotion Non-Persistence, Consent & Budget Guardrails

- `MemoryService` enforces `UserProfile.memory_consent`, rejects `"emotion"` categories, excludes expired/unconfirmed/sensitive memories from context retrieval, and supports immediate user deletion via `/forget`.
- Enforces `max_input_chars`, `per_call_timeout_seconds`, `run_budget_seconds`, `max_output_tokens`, `context_token_budget` (`2,000` tokens), and 24-hour `spend_ledger` limits (`BudgetExceededError`).
- `Dockerfile` runs as non-root `app` user on `python:3.12-slim` with no secrets baked into image layers.

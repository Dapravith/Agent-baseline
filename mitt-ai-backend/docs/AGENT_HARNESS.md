# MITT AI Centralized Agent Harness

The MITT AI Agent Harness (`src/mitt_ai/agent/harness.py`) is the single execution entrypoint that coordinates deterministic routing, bounded context preparation, risk-classified tool execution, model inference, checkpointing, cancellation, and resilience controls.

## 1. Execution State Machine

Implemented in `src/mitt_ai/agent/state_machine.py` (`ExecutionStateMachine`, `ExecutionState`, `ALLOWED_TRANSITIONS`).

### States (14 Total)

| Category | States |
| :--- | :--- |
| Entry & Routing | `RECEIVED`, `AUTHENTICATED`, `ROUTED`, `CONTEXT_READY` |
| Execution | `MODEL_RUNNING`, `TOOL_PENDING`, `TOOL_RUNNING`, `VALIDATING` |
| Suspended / Recovery | `WAITING_FOR_CONFIRMATION`, `RECOVERING` |
| Terminal | `COMPLETED`, `CANCELLED`, `TIMEOUT`, `FAILED` |

### Allowed Transitions

```mermaid
stateDiagram-v2
    [*] --> RECEIVED
    RECEIVED --> AUTHENTICATED
    AUTHENTICATED --> ROUTED
    ROUTED --> CONTEXT_READY
    ROUTED --> TOOL_PENDING
    ROUTED --> VALIDATING
    ROUTED --> WAITING_FOR_CONFIRMATION
    CONTEXT_READY --> MODEL_RUNNING
    CONTEXT_READY --> TOOL_PENDING
    CONTEXT_READY --> VALIDATING
    CONTEXT_READY --> WAITING_FOR_CONFIRMATION
    MODEL_RUNNING --> TOOL_PENDING
    MODEL_RUNNING --> VALIDATING
    MODEL_RUNNING --> WAITING_FOR_CONFIRMATION
    MODEL_RUNNING --> RECOVERING
    TOOL_PENDING --> TOOL_RUNNING
    TOOL_PENDING --> WAITING_FOR_CONFIRMATION
    TOOL_PENDING --> RECOVERING
    TOOL_RUNNING --> MODEL_RUNNING
    TOOL_RUNNING --> TOOL_PENDING
    TOOL_RUNNING --> VALIDATING
    TOOL_RUNNING --> RECOVERING
    VALIDATING --> COMPLETED
    VALIDATING --> WAITING_FOR_CONFIRMATION
    VALIDATING --> RECOVERING
    WAITING_FOR_CONFIRMATION --> TOOL_PENDING
    RECOVERING --> ROUTED
    RECOVERING --> CONTEXT_READY
    RECOVERING --> MODEL_RUNNING
    RECOVERING --> TOOL_PENDING
    RECOVERING --> VALIDATING
    RECOVERING --> COMPLETED
```

Every non-terminal state may also transition to `CANCELLED`, `TIMEOUT`, or `FAILED`. Any transition not in `ALLOWED_TRANSITIONS` raises `InvalidStateTransitionError` (`409`).

### Step Caps & Loop Prevention

- `max_steps` (default `6`): `record_step()` raises `StepLimitExceededError` (`429`) when exceeded.
- `max_repeated_calls` (default `2`): tool calls are fingerprinted with `tool_name:sha256(canonical_args)[:12]`. Repeating an identical tool signature raises `LoopDetectedError` (`409`), preventing infinite tool-call loops.

## 2. Deterministic 3-Path Router

Implemented in `src/mitt_ai/agent/router.py` (`ExecutionPath`, `RouteDecision`, `route_execution`).

The router classifies requests deterministically using regex rules and explicit flags (`is_command`, `is_confirmed_action`) without making an extra LLM intent-classification call:

| Path | Typical Inputs | `requires_llm` | `requires_context` | Max Steps |
| :--- | :--- | :---: | :---: | :---: |
| `FAST_PATH` | Slash commands (`/help`, `/start`), confirmed actions, simple greetings, `LIST_TASKS`, `COMPLETE_TASK`, `CREATE_REMINDER`, `SAVE_MEMORY`, `LIST_MEMORY`, `FORGET_MEMORY`, `PROFILE_UPDATE` | `False` | Only for `LIST_TASKS` / `LIST_MEMORY` | 1–2 |
| `STANDARD_PATH` | `DAILY_PLANNING` (short), `GENERAL_CHAT`, `EMOTIONAL_LISTENING`, `ADVICE_REQUEST`, `CREATE_TASK` | `True` (except `DAILY_PLANNING`) | `True` | 4 |
| `COMPLEX_PATH` | Multi-step cues (`plan my week`, `prioritize`, `compare`, `trade-offs`, `break down`, `step by step`, `roadmap`), prompts `>= 240` chars, or `>= 3` clauses | `True` | `True` | 6 |

## 3. Risk-Classified Tool Execution Harness

Implemented in `src/mitt_ai/agent/tool_harness.py` (`ToolRisk`, `ToolSpec`, `ToolExecutionHarness`).

### Risk Tiers

| Tier | Examples | Confirmation Required | Retry Policy |
| :--- | :--- | :---: | :--- |
| `READ_ONLY` | List tasks, inspect schedule, read memory | No | Retryable if `idempotent=True` |
| `REVERSIBLE_WRITE` | Draft/update local note or preference | Policy-dependent | Retryable only if `idempotent=True` |
| `SENSITIVE_WRITE` | Task creation/mutation, memory deletion | Yes (`requires_confirmation=True`) | Never blindly retried (`idempotent=False`) |
| `EXTERNAL_SIDE_EFFECT` | Outbound notifications, webhooks, third-party APIs | Yes (`requires_confirmation=True`) | Never blindly retried (`idempotent=False`) |

### Pre-Execution Guardrails

1. **Allowlist enforcement**: unregistered tools raise `UnauthorizedError`.
2. **Permission check**: `spec.required_permissions - permissions` must be empty immediately before execution.
3. **Confirmation gate**: if `spec.requires_confirmation` is `True` and `confirmed=False`, execution is rejected.
4. **Strict Pydantic I/O validation**: input arguments are validated against `spec.input_schema` before invocation, and outputs are validated against `spec.output_schema` if configured.
5. **Per-tool timeout**: executed in a bounded `ThreadPoolExecutor` with `future.result(timeout=spec.timeout_seconds)`; timeouts raise `ToolTimeoutError` (`504`).
6. **Non-idempotent safety**: `effective_retries = spec.max_retries if spec.idempotent else 0` — non-idempotent tools are never blindly retried.
7. **Structured auditing**: every execution emits zero-PII `tool_execution` telemetry and invokes `audit_callback` when `audit_required=True`.

## 4. Short-Lived DB Transactions & Context Budget

In `AgentHarness._execute_run`:

1. **Phase 2 (Context Prep)**: opens a short `transaction_scope`, reads cached `ProfileSnapshot` (via `ScopedTTLCache`), retrieves only intent-required DB slices via `ContextRetriever` within a `2,000`-token budget, checks daily spend budget, and **closes the DB session immediately**.
2. **Phase 3 & 4 (Tool / Model Inference)**: executes completely outside any open DB transaction so slow external LLM or tool calls never hold database connections or locks.
3. **Phase 5 (Persist & Audit)**: opens a second short `transaction_scope` to append user/assistant messages, record token usage in `spend_ledger`, and write the `audit_events` row.

## 5. Checkpoints, Cancellation & Deadlines

- **Checkpoints (`ExecutionCheckpoint`)**: serializable snapshot (`to_dict` / `from_dict`) of `run_id`, `user_id`, `state`, `step`, `path`, `intent`, `tool_history`, and `metadata`. Interrupted or `WAITING_FOR_CONFIRMATION` runs can be resumed via `AgentHarness.resume_from_checkpoint(checkpoint, ...)`, which initializes the FSM in `RECOVERING` state.
- **Cancellation**: cooperative `threading.Event` checked before routing, context prep, tool execution, model invocation, and persistence. Also integrated with `GracefulShutdownManager` (`src/mitt_ai/core/resilience.py`) to cancel superseded in-flight turns per chat and drain active runs during shutdown.
- **Deadline Enforcement**: per-run `deadline_seconds` (defaults to `settings.run_budget_seconds`) bounds total runtime and caps the remaining per-call LLM timeout.

## 6. Resilience & Conversational UX Controls

Implemented in `src/mitt_ai/core/resilience.py`, `src/mitt_ai/telegram/transport.py`, and `src/mitt_ai/telegram/ux.py`:

- **`CircuitBreaker`**: thread-safe `CLOSED` / `OPEN` / `HALF_OPEN` breaker wrapping external LLM calls (`AgentHarness._invoke_with_breaker`), transitioning to graceful `RECOVERING` fallback replies when open.
- **`RetryWithJitter`**: bounded exponential backoff with jitter; skips non-retryable exceptions and `idempotent=False` operations.
- **`BoundedConcurrencyGuard`**: FIFO per-conversation ordering lock + global `BoundedSemaphore` + per-conversation and global queue backpressure (`ConcurrencyBackpressureError`, `503`).
- **`GracefulShutdownManager`**: tracks `ActiveRun` instances per chat, cancels obsolete runs when a newer message arrives, rejects new runs during shutdown (`ShutdownInProgressError`), and drains in-flight runs up to timeout.
- **`HttpxTelegramTransport`**: reuses a persistent pooled `httpx.Client` (`httpx.Limits`) with explicit `close()` and context-manager cleanup, plus `send_chat_action` and `edit_message_text`.
- **`TelegramUXController`**: rate-limited typing indicators (`typing_indicator()`), rate-limited deduplicated message edits (`min_edit_interval_seconds`), duplicate/out-of-order reply suppression per chat, and secret/PII-redacted recovery messages.

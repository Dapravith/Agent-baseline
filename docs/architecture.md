# Architecture & Decision Records

## Modular Monolith Structure
- `packages/unified_llm`: Independent provider SDK (sync + async contracts, `OfflineTestDoubleProvider`, `OpenRouterProvider`, provider registry).
- `src/agent`: `config.py`, `budget.py`, `retry.py`, `prompts.py`, `state.py`, `orchestrator.py`.
- `src/guardrails`: `validation.py`, `permissions.py`, `rate_limit.py`.
- `src/tools`: `registry.py`, `search.py` (`NotesRepository` abstraction).
- `src/memory`: `store.py` (tenant/user/session-scoped with TTL & deletion), `context.py` (`ContextBuilder`).
- `src/observability`: `tracing.py` (redacted metadata traces), `audit.py` (redacted audit log).
- `mitt-ai-backend`: Separate Git repository consuming `unified_llm` for MITT AI draft + two-phase approval workflow.

## ADR-001: Modular Monolith Over Microservices
Keep a single deployable Python monolith with explicit internal module boundaries until traffic, team ownership, or scaling bottlenecks justify service extraction.

## ADR-002: Zero-Dependency Core SDK with Optional Async Extra
`unified_llm` ships with stdlib `urllib.request` so offline CLI and air-gapped environments work with zero third-party packages. Production services can opt into `httpx` via `unified-llm[async]` for true async cancellation and connection pooling.

## ADR-003: Two-Phase Write Approval for Personal Assistants
LLM output may only create a `TaskDraft`. Committing a task requires an explicit user-scoped `ApprovalToken` bound to the SHA-256 digest of the canonical task payload, with short TTL expiry, an idempotency key, and a redacted audit record.

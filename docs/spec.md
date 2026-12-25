# System Specification

## Scope
A modular-monolith grounded Q&A AI agent, a reusable `unified_llm` provider SDK, and domain consumers (News Reviewer and MITT AI).

## Functional Requirements
- **FR-1 (CLI & Offline Baseline)**: `run.py` supports Q&A, `--test`, `--eval`, and opt-in `--live-eval`. Blank or >500-char input exits with code `2` before provider access. `--test` and `--eval` fail on any failed check or zero discovered cases.
- **FR-2 (Grounded Citations & Abstention)**: Answers cite exact retrieved source IDs (`[notes/agent]`, `[notes/memory]`, `[notes/evals]`). Missing evidence returns `"I don't know from the approved notes."`. Fabricated citations are rejected.
- **FR-3 (Khmer & Mixed-Language Lookup)**: Support real Khmer fixtures and curated Khmer aliases (`ភ្នាក់ងារ`, `មេម៉ូរី`, `អង្គចងចាំ`, `ការវាយតម្លៃ`).
- **FR-4 (Single-Call Tool Authorization)**: Allow at most one tool call per turn in v1. Authorize against trusted context, registry, allowlist, and exact schema (`search_docs` with single non-empty string `query`). Reject batches before executing any call.
- **FR-5 (Reusable SDK)**: Independently installable `unified_llm` package with typed messages, tool definitions, tool calls with IDs, results, unambiguous responses, usage (`unknown` when absent), typed errors, `OfflineTestDoubleProvider`, `OpenRouterProvider` (fake-transport tested), and `AsyncProvider` contract. Cross-provider fallback disabled by default.
- **FR-6 (MITT AI Personal Assistant)**: Draft tasks with injected `Asia/Phnom_Penh` clock, never invent time/priority, abstain when user only wants to talk, never persist inferred emotions, and enforce two-phase user-scoped approval (payload hash + TTL + idempotency + audit) for any write path.

## Non-Functional Requirements
- **NFR-1 (Bounded Execution)**: Monotonic run deadline, per-call timeouts capped by remaining time, cooperative cancellation, bounded step/tool/repeat/output/token/spend limits, and no late memory writes after timeout or cancellation.
- **NFR-2 (Retry Policy)**: Retry only eligible transient errors (`429`, `5xx`, network reset) within `max_retries` and remaining deadline. Never retry authorization, schema, auth, config, or malformed-response errors.
- **NFR-3 (Tenant & Session Isolation)**: Memory and rate limits are scoped by `(tenant_id, user_id, session_id)` with TTL expiration and explicit user data deletion.
- **NFR-4 (Distinct Outcomes)**: Normalized outcomes: `success`, `missing_evidence`, `denial`, `timeout`, `limit_exhausted`, `provider_failure`, `invalid_input`, `cancelled`.

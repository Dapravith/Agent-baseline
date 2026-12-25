# Engineering, Security & Privacy Rules

1. **Offline by default**: Never make network calls, spend API credits, transmit personal data, or publish artifacts without explicit opt-in configuration and credentials.
2. **Deterministic control plane**: Input bounds, tool allowlists, argument schemas, deadlines, retries, spend caps, citation verification, and memory commits are always enforced in deterministic Python code—never delegated to an LLM.
3. **Zero third-party runtime dependencies in core**: `run.py`, `src/`, and `packages/unified_llm` core must run on Python 3.11+ stdlib alone. Optional production extras (e.g., `httpx`) must be explicitly declared and isolated.
4. **SDK isolation**: `packages/unified_llm` must never import application policies, memory stores, Telegram, or MITT AI task logic.
5. **Privacy & redacted observability**: Never log prompts, answers, tool arguments, retrieved note text, credentials, or raw exception strings. Emit allowlisted metadata only and scrub secret-shaped patterns.
6. **Emotion non-persistence**: Personal assistant flows (MITT AI) may acknowledge user tone ephemerally in reply text, but must never persist inferred emotions in drafts, databases, or logs.
7. **Two-phase write barrier**: State-mutating actions require explicit user-scoped approval bound to the exact canonical action payload hash, short expiry, idempotency key, and redacted audit record.
8. **Honest readiness**: Never infer production readiness from a passing local demo; any unverified critical control blocks public release.

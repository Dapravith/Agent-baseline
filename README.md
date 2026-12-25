# Grounded Notes AI Agent & `unified_llm`

A small, runnable, offline-first Python 3.11+ AI agent that answers questions from approved notes, cites its evidence, and declines unsupported requests. The provider integration is extracted into an independently installable `unified_llm` package (`packages/unified_llm`) reused across the notes agent, a news reviewer (`examples/news_reviewer/review.py`), and a MITT AI draft-only task example (`examples/mitt_ai/draft_task.py`).

## Quick Start (Offline, Zero Third-Party Runtime Dependencies)

```bash
python3 -m venv .venv
source .venv/bin/activate
python run.py "What is an agent?"
python run.py "What is the weather?"
python run.py --test
python run.py --eval
```

- Answers are printed to `stdout`; redacted diagnostic JSON traces go to `stderr`.
- Blank or oversized (>500 chars) input exits with code `2` before any provider call.
- `--test` and `--eval` exit non-zero on any failure or if zero cases are discovered.

## Architecture for First-Time Agent Builders

### What stays deterministic in code vs. what benefits from a model

| Decision | Owner | Why |
|---|---|---|
| Input validation (empty, length <= 500) | Deterministic code (`src/guardrails/validation.py`) | Cheap, exact, prevents wasted tokens and prompt abuse before calling a model. |
| Tool authorization & argument schema | Deterministic code (`src/guardrails/validation.py`, `src/tools/registry.py`) | Never trust a model to choose arbitrary functions, paths, or extra parameters. |
| Deadlines, per-call timeouts, retries, spend caps | Deterministic code (`src/agent/orchestrator.py`) | Models cannot enforce wall-clock budgets or stop themselves when stalled. |
| Citation ID verification | Deterministic code (`validate_answer`) | Guarantees every `[notes/...]` tag came from a real tool result in this run. |
| Memory persistence & session isolation | Deterministic code (`src/memory/store.py`) | Ensures failed/timed-out runs are never saved and sessions never leak. |
| Natural language synthesis & phrasing | LLM (via `unified_llm` in live mode) | Models excel at summarizing retrieved notes and answering varied phrasing. |

### One complete request walkthrough

1. **Startup & Input Validation**: `run.py` loads and validates `config/settings.toml` via `AgentConfig`. `run_agent` validates the question (`1..500` chars) before touching any provider.
2. **Fresh Run State**: Creates a unique `run_id`, adds exactly one versioned system instruction (`PROMPT_VERSION = "v1.1"`), loads bounded session history (user/assistant only), and appends the user question.
3. **Provider Call**: Sends typed `Message`s and the permitted `search_docs` `ToolDefinition` through `LLMClient` (which checks capabilities before sending and disables cross-provider fallback by default). The call runs under a monotonic deadline with a per-call timeout capped by remaining time.
4. **Tool Authorization & Execution**: Rejects any multi-call batch (`len(tool_calls) != 1`). Validates `search_docs` against `allowed_tools`, `TOOLS` registry, `TrustedContext`, and exact `{"query": <non-empty str>}` schema. Executes `search_docs` under the remaining deadline and records both the assistant's `ToolCall` and the matching `ToolResult` with the same `tool_call_id`.
5. **Citation Validation & Memory Commit**: Validates that any `[notes/...]` citation in the final answer was actually retrieved in this run (rejecting fabricated citations). Only after validation and deadline/cancellation checks succeed is the completed exchange saved to process-local session memory and traced to `stderr`.

> **Important limitation**: Validating source IDs prevents *fabricated citations*, but it does **not** prove factual accuracy—a live model could cite a real ID while misstating its content. Factual support must be evaluated separately (see `evals/run_live_eval.py` and its human rubric).

## `unified_llm` Package

Located in `packages/unified_llm` with its own `pyproject.toml` and zero required third-party dependencies:

- **Implemented adapters**: `OfflineTestDoubleProvider` (deterministic test double, not a real LLM) and `OpenRouterProvider` (OpenRouter Chat Completions API `POST /api/v1/chat/completions`).
- **Not yet implemented**: OpenAI, Anthropic, and Gemini adapters are documented in `packages/unified_llm/README.md` but not claimed as supported.
- **Isolated install check**:

```bash
python3 -m venv /tmp/unified-llm-venv
/tmp/unified-llm-venv/bin/pip install --no-build-isolation --no-deps ./packages/unified_llm
(cd /tmp && /tmp/unified-llm-venv/bin/python -c "import unified_llm; print(unified_llm.__all__)")
```

## Khmer Support & Limits of Keyword Matching

`src/tools/search.py` includes real Khmer fixture text for `notes/agent`, `notes/memory`, and `notes/evals`, plus curated Khmer aliases (`ភ្នាក់ងារ`, `មេម៉ូរី`, `អង្គចងចាំ`, `ការវាយតម្លៃ`).

**Limits of keyword/alias matching**:
- Khmer text does not use spaces between words, so simple whitespace/Latin regex tokenization misses Khmer words unless substring/dictionary aliases are maintained.
- Keyword lookup cannot handle typos, paraphrases, or unseen synonyms (e.g., asking "how does it remember?" without saying "memory").
- Moving beyond small curated notes requires proper Khmer word segmentation and hybrid/semantic retrieval evaluated with labeled queries.

## Budget, Spend & Retry Controls

- Local defaults (`config/settings.toml`): `max_input_chars = 500`, `max_steps = 3`, `run_budget_seconds = 5.0`, `per_call_timeout_seconds = 2.0`, `max_repeated_tool_calls = 2`, `max_retries = 2`.
- Live mode (`[live]`): disabled by default (`live_enabled = false`), with separate limits and `max_spend_usd`. Live runs refuse to start if `live_enabled` is false, credentials/model are missing, or budget controls are invalid.
- **Estimate limitations**: Pre-call token counts use a rough `chars // 4` heuristic (especially approximate for Khmer Unicode) and static per-1k-token pricing unless the provider reports exact `usage.cost`. Unknown provider usage is reported as `{"status": "unknown"}` and billed conservatively against the local estimate.
- **Retries**: Only transient errors (`429` rate limit, `5xx`, network reset) are retried within `max_retries` and the remaining monotonic deadline. Authorization, schema, config, auth, and malformed-response errors are never retried.

## Opt-In Live Evaluation

Live evaluation is strictly separate from deterministic `python run.py --eval` and refuses to run unless explicitly authorized:

```bash
# Refuses safely without --confirm-live, live_enabled=true, and OPENROUTER_API_KEY
python evals/run_live_eval.py --trials 2 --model openai/gpt-4o-mini --confirm-live
```

## Additional Examples

- **News Reviewer** (second `unified_llm` consumer outside `src/agent`):
  ```bash
  python examples/news_reviewer/review.py "Central bank updates QR payment rules"
  ```
- **MITT AI Draft-Only Task Example** (injected `Asia/Phnom_Penh` clock, no invented time/priority, no emotion persistence, never writes real tasks):
  ```bash
  python examples/mitt_ai/draft_task.py "I'm tired. Tomorrow I need to review BPC payment integration."
  ```

## Operations Runbook

- **Logging policy**: Only approved metadata (`run_id`, `prompt_version`, `step`, `elapsed_ms`, `tool_name`, `outcome`, `attempt`, `usage`, `provider`, `model`, `request_id`, `error_code`) is emitted to `stderr`. Prompts, answers, tool arguments, retrieved text, credentials, and raw exceptions are excluded and scrubbed with secret redaction.
- **Alert conditions**: Alert on sustained spikes in `outcome=provider_failure`, `outcome=timeout`, `outcome=denial` (possible prompt injection or regression), `error_code=spend_limit_exceeded`, or elevated p95 `elapsed_ms`.
- **Disable live calls (kill switch)**: Set `live_enabled = false` in `config/settings.toml` (or `mode = "offline"`) and unset `OPENROUTER_API_KEY`, then restart the process.
- **Rollback**: Redeploy the previous tagged container image/commit (`git checkout <previous-tag>` or previous immutable image digest) with `mode = "offline"` until verified.
- **Verify recovery**: Run `python run.py --test`, `python run.py --eval`, and `python run.py "What is an agent?"`, confirming exit code `0`, valid `[notes/agent]` citation, and clean redacted `stderr` traces.

## Release Readiness Assessment

Do **not** infer production readiness from a passing local demo. Public release is **BLOCKED** until all unverified critical controls below are implemented and verified.

| Control | Scope | Evidence | Status | Remaining Risk | Next Action |
|---|---|---|---|---|---|
| Offline deterministic baseline & CLI | Local demo | `run.py` smoke commands, `tests/test_agent.py`, `evals/run_eval.py` | **Verified** | Keyword lookup limited to curated notes | Expand fixtures or add retrieval when scope grows |
| `unified_llm` package & isolated install | Local demo / SDK | `tests/test_unified_llm.py` (fake transport + clean venv install) | **Verified** | Only Offline + OpenRouter adapters implemented | Add other adapters only when needed |
| Bounded loop, timeouts, retries, redaction | Local demo / Live | `tests/test_agent.py` (stalled provider/tool, cancel, 429, sentinel) | **Verified** | Thread-based timeout cannot forcibly kill C-level blocking sockets | Use async HTTP client with true cancellation for production services |
| Non-root container smoke test | Local demo | `Dockerfile` built and run as non-root `app` user | **Verified** | Local image scan (`trivy`) not run offline | Run Trivy & `pip-audit` in CI on every PR |
| Live OpenRouter integration & human eval | Live integration | Fake-transport verified; live API intentionally not called offline | **Untested** | Real model latency, Khmer quality, and citation adherence unmeasured | Run opt-in `run_live_eval.py` with authorized key and score human rubric |
| Authentication & authorization | Public release | No user auth layer (local CLI only) | **Untested** (Blocks public release) | Unauthorized access if exposed as a service | Add authenticated identity layer before any multi-user deployment |
| User & data isolation (durable storage) | Public release | Process-local `MemoryStore` only; no multi-tenant DB | **Untested** (Blocks public release) | Cross-user data leakage risk if shared across requests | Isolate storage per authenticated tenant/user with access control tests |
| Rate limiting (inbound) | Public release | No per-user/IP rate limiter | **Untested** (Blocks public release) | Abuse and cost amplification | Add gateway/per-user rate limiting before exposing endpoints |
| Data retention & deletion | Public release | In-memory only; no retention/deletion workflow | **Untested** (Blocks public release) | Compliance and privacy violations | Define retention TTLs and user deletion endpoints before storing user data |
| Secret management | Live / Public release | Env var + `.env.example`; no vault/KMS rotation | **Untested** (Blocks public release) | Static secret leakage or manual rotation errors | Use cloud secret manager with automated rotation |
| Hard spend enforcement | Live / Public release | Heuristic local `max_spend_usd` check only | **Untested** (Blocks public release) | Provider billing can exceed local token estimate | Enforce provider-side hard spend caps and billing alerts |
| Load & concurrency testing | Public release | Single-process CLI tests only | **Untested** (Blocks public release) | Thread exhaustion and tail-latency spikes under load | Run load tests against target deployment topology |
| Production monitoring & alerting | Public release | Structured `stderr` JSON only; no metrics/alerting backend | **Untested** (Blocks public release) | Silent failures in production | Wire logs/metrics to alerting backend and test alert routing |
| Rollback drill | Public release | Documented in runbook; not drilled in staging | **Untested** (Blocks public release) | Unverified recovery time objective | Execute and record a staging rollback drill |

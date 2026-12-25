# Grounded Notes Agent, `unified_llm`, and MITT AI

This repository contains three Python projects that share one set of engineering guidelines:

| Project | Location | What it does |
|---|---|---|
| **Notes agent** | [`run.py`](run.py), [`src/`](src/) | Command-line agent that answers questions from approved notes, cites its source, and declines when the notes have no answer. |
| **`unified_llm`** | [`packages/unified_llm/`](packages/unified_llm/) | Installable library that gives every project the same typed interface to LLM providers. |
| **MITT AI backend** | [`mitt-ai-backend/`](mitt-ai-backend/) | FastAPI service and private Telegram bot for tasks, reminders, and memory. Tasks drafted from conversation need the user's confirmation. |

Everything runs offline by default: no network calls, API keys, or cost. The notes agent and the core of `unified_llm` use only the Python standard library.

> **Status:** suitable for local use and review. **Public release is blocked**; see [Known gaps](#8-known-gaps) and [Release readiness](#9-release-readiness).

## Contents

1. [The guidelines](#1-the-guidelines)
2. [Run the notes agent](#2-run-the-notes-agent)
3. [Understand the notes agent](#3-understand-the-notes-agent)
4. [Understand `unified_llm`](#4-understand-unified_llm)
5. [Run and understand the MITT AI backend](#5-run-and-understand-the-mitt-ai-backend)
6. [Review the code against the guidelines](#6-review-the-code-against-the-guidelines)
7. [Make a change](#7-make-a-change)
8. [Known gaps](#8-known-gaps)
9. [Release readiness](#9-release-readiness)
10. [Configuration and live mode](#10-configuration-and-live-mode)
11. [Operations](#11-operations)
12. [Troubleshooting](#12-troubleshooting)
13. [Further documentation](#13-further-documentation)

**New here?** Work through sections 1 to 6 in order. **Reviewing a pull request?** Go to [section 6](#6-review-the-code-against-the-guidelines).

---

## 1. The guidelines

Three documents define what the code must do. Read them before the source:

| Document | Covers |
|---|---|
| [`docs/rules.md`](docs/rules.md) | Eight engineering, security, and privacy rules |
| [`docs/spec.md`](docs/spec.md) | Functional (FR-1 to FR-6) and non-functional (NFR-1 to NFR-4) requirements |
| [`mitt-ai-backend/AGENTS.md`](mitt-ai-backend/AGENTS.md) | Backend rules and module ownership |

The eight rules in brief:

| # | Rule | Why it matters |
|---|---|---|
| 1 | **Offline by default** | Nobody spends money or sends data by accident. |
| 2 | **Code makes the control decisions** | A model cannot reliably enforce its own limits or permissions. |
| 3 | **No third-party runtime dependencies in the core** | It runs anywhere with Python 3.11+ and has a small attack surface. |
| 4 | **`unified_llm` stays independent** | Any application can reuse it. |
| 5 | **Logs contain approved metadata only** | Prompts, answers, and secrets never reach the logs. |
| 6 | **Inferred emotions are never stored** | Tone may shape a reply but must not become a record about the user. |
| 7 | **Writes need explicit approval** | The user approves the exact action that will run. |
| 8 | **Report readiness honestly** | A passing demo does not prove production readiness. |

Rule 2 shapes most of the design. The model only writes text and proposes tool calls; code decides whether to accept them.

| Decision | Made by |
|---|---|
| Is the input valid? | Code |
| May this tool run with these arguments? | Code |
| Has the run exceeded its time, step, retry, or cost limit? | Code |
| Was the cited source actually retrieved? | Code |
| Should this exchange be saved to memory? | Code |
| How should the answer be worded? | Model (live mode) |

## 2. Run the notes agent

You need Python 3.11 or newer. Run these commands from the repository root.

**Step 1. Create an environment.** There is nothing to install.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Step 2. Ask a question the notes can answer.**

```bash
python run.py "What is an agent?"
```

```text
[notes/agent] An agent uses a model and approved tools to work toward a goal.
```

The answer goes to `stdout`. The JSON lines you also see are diagnostic traces on `stderr`; add `2>/dev/null` to hide them.

**Step 3. Ask one they cannot.** The agent declines instead of guessing.

```bash
python run.py "What is the weather?"
```

```text
I don't know from the approved notes.
```

**Step 4. Try Khmer and invalid input.**

```bash
python run.py "តើភ្នាក់ងារ AI ជាអ្វី?"
python run.py ""; echo "exit code: $?"
```

Blank input, or input over 500 characters, exits with code `2` before any provider is called.

**Step 5. Run the tests and evaluations.**

```bash
python run.py --test
python run.py --eval
```

Expect `OK` from the tests and `7/7` from the evaluations. Both exit non-zero on a failure or if no cases are found.

**Step 6. Run the examples.**

```bash
python examples/news_reviewer/review.py "Central bank updates QR payment rules"
python examples/mitt_ai/draft_task.py "I'm tired. Tomorrow I need to review BPC payment integration."
```

The second drafts a task without saving it. It leaves the time and priority empty because the user gave neither. When run as a script, it uses a fixed date so the output is repeatable.

| Exit code | Meaning |
|---|---|
| `0` | Answered, or correctly declined for lack of evidence |
| `1` | The run stopped (denied, timed out, limit reached, or provider failure), or a test or evaluation failed |
| `2` | Invalid input, configuration, or arguments |

## 3. Understand the notes agent

### How a request flows

```mermaid
flowchart TD
    Q[Question] --> V{Valid input?}
    V -- No --> X[Reject before any provider call]
    V -- Yes --> C[Build context: system prompt, history, question]
    C --> B{Within time, step, and cost limits?}
    B -- No --> S[Stop with a specific outcome]
    B -- Yes --> P[Call provider]
    P --> R{Response type}
    R -- Tool call --> A{Exactly one, and authorized?}
    A -- No --> S
    A -- Yes --> T[Run search_docs and record source IDs]
    T --> B
    R -- Answer --> K{Citations retrieved in this run?}
    K -- No --> S
    K -- Yes --> M[Save to memory and return]
```

If nothing was retrieved, the agent returns the standard "I don't know" reply whatever the model wrote.

### Read the code in this order

| Step | File | Look for |
|---|---|---|
| 1 | [`run.py`](run.py) | Command-line options and exit codes |
| 2 | [`src/agent/state.py`](src/agent/state.py) | `Outcome`: every way a run can end |
| 3 | [`src/agent/config.py`](src/agent/config.py) | Settings validated before a run starts |
| 4 | [`src/guardrails/validation.py`](src/guardrails/validation.py) | Input, tool-call, and citation checks |
| 5 | [`src/guardrails/permissions.py`](src/guardrails/permissions.py) | `PermissionGate`, which authorizes each tool call |
| 6 | [`src/tools/`](src/tools/) | The tool registry, the notes, and keyword search |
| 7 | [`src/agent/budget.py`](src/agent/budget.py), [`src/agent/retry.py`](src/agent/retry.py) | Deadlines, cost estimates, timeouts, and retries |
| 8 | [`src/memory/`](src/memory/) | History separated by tenant, user, and session |
| 9 | [`src/observability/`](src/observability/) | The list of fields allowed in traces and audit records |
| 10 | [`src/agent/orchestrator.py`](src/agent/orchestrator.py) | `run_agent`, which combines all of the above |
| 11 | [`tests/test_agent.py`](tests/test_agent.py) | How each control behaves when something goes wrong |

### Behavior to know about

- **A valid citation does not prove the answer is correct.** The code confirms that a source was retrieved, not that the model described it accurately. Factual support needs human scoring; [`evals/run_live_eval.py`](evals/run_live_eval.py) includes a rubric.
- **Memory lasts for one process.** Separate `python run.py` commands do not share history, even with the same `--session`.
- **Failed runs are not remembered.** Timed-out, cancelled, and rejected answers are never saved.
- **Few errors are retried.** Rate limits (`429`), server errors (`5xx`), and network failures are retried within the deadline. Timeouts, authorization failures, and malformed responses are not.
- **Timeouts cannot kill a blocked thread.** The run stops waiting and discards late results, but the underlying call may continue in the background.
- **Search matches keywords only.** It does not handle typos or paraphrases. Khmer has no spaces between words, so it relies on a small list of aliases in [`src/tools/search.py`](src/tools/search.py).

## 4. Understand `unified_llm`

An application builds a `ProviderRequest`, sends it through `LLMClient`, and gets a `ProviderResponse` containing either text or tool calls. The application code stays the same across providers.

| Adapter | Registry name | Verification |
|---|---|---|
| `OfflineTestDoubleProvider` | `offline` | Deterministic stand-in for tests; not a real model |
| `OpenRouterProvider` | `openrouter` | Simulated responses only |
| `OpenAIProvider` | `openai` | Simulated responses only |
| `AnthropicProvider` | `anthropic` | Simulated responses only |
| `GeminiProvider` | `gemini` | Simulated responses only |

Read [`types.py`](packages/unified_llm/src/unified_llm/types.py), then [`errors.py`](packages/unified_llm/src/unified_llm/errors.py), [`base.py`](packages/unified_llm/src/unified_llm/base.py), [`offline.py`](packages/unified_llm/src/unified_llm/offline.py), and one real adapter such as [`openrouter.py`](packages/unified_llm/src/unified_llm/openrouter.py).

Three behaviors to look for:

- Unsupported features, such as tool calls on an adapter without them, are rejected before any data is sent.
- Falling back to a different provider is disabled by default.
- Token usage is reported as `unknown` when the provider does not return it.

To confirm that the package installs on its own:

```bash
python3 -m venv /tmp/unified-llm-venv
/tmp/unified-llm-venv/bin/pip install --no-build-isolation --no-deps ./packages/unified_llm
(cd /tmp && /tmp/unified-llm-venv/bin/python -c "import unified_llm; print(unified_llm.__version__)")
```

## 5. Run and understand the MITT AI backend

You need Python 3.12 and [`uv`](https://docs.astral.sh/uv/). Run these commands from `mitt-ai-backend/`.

**Step 1. Install.**

```bash
cd mitt-ai-backend
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python --no-build-isolation --no-deps ../packages/unified_llm
```

**Step 2. Set up a local database.** Export these variables so they also apply to the server in step 3. They override any `.env` file.

```bash
export MITT_DATABASE_URL="sqlite:///./mitt_ai.db"
export MITT_LIVE_LLM_ENABLED=false
.venv/bin/alembic upgrade head
```

Always migrate **before** the first start. The app creates any missing tables at startup without recording a migration version, so migrating afterwards fails with `table users already exists`.

**Step 3. Start the server.**

```bash
.venv/bin/uvicorn mitt_ai.api.app:create_app --factory --reload --port 8000
```

**Step 4. Check it from a second terminal.**

```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/ready
```

Interactive API documentation is at <http://localhost:8000/docs>.

**Step 5. Follow a task from draft to confirmation.** This shows rule 7 in action.

```bash
curl -s http://localhost:8000/api/v1/chat \
  -H "X-User-Id: demo" -H "Content-Type: application/json" \
  -d '{"text": "Tomorrow I need to review the payment integration"}'
```

The response contains `"requires_confirmation": true` and a `confirmation_id`. Nothing has been saved as a task yet:

```bash
curl -s http://localhost:8000/api/v1/tasks -H "X-User-Id: demo"
```

Within five minutes, confirm it using your own ID:

```bash
curl -s http://localhost:8000/api/v1/confirmations/<confirmation_id>/confirm \
  -H "X-User-Id: demo" -H "Content-Type: application/json" \
  -d '{"idempotency_key": "demo-key-001"}'
```

Send the same confirmation again: it returns the same task rather than creating a duplicate.

**Step 6. Run the quality checks.**

```bash
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest --cov=mitt_ai --cov-report=term-missing --cov-fail-under=80
```

Four PostgreSQL tests are skipped unless `MITT_TEST_POSTGRES_URL` is set.

### Two request paths

The backend has two separate engines for handling messages. Know which one you are reviewing:

| Entry point | Engine |
|---|---|
| `POST /api/v1/chat`, Telegram webhook, Telegram polling | [`MittOrchestrator`](mitt-ai-backend/src/mitt_ai/agent/orchestrator.py) |
| `POST /api/v1/harness/run` | [`AgentHarness`](mitt-ai-backend/src/mitt_ai/agent/harness.py) |

`AgentHarness` adds a state machine, request routing, prompt-injection detection, and tool risk levels. These controls **do not** cover chat or Telegram messages.

### Read the code in this order

| Step | Location | Look for |
|---|---|---|
| 1 | [`core/config.py`](mitt-ai-backend/src/mitt_ai/core/config.py) | All `MITT_` settings and their defaults |
| 2 | [`api/app.py`](mitt-ai-backend/src/mitt_ai/api/app.py) | Which components run, authentication, and routes |
| 3 | [`db/models.py`](mitt-ai-backend/src/mitt_ai/db/models.py), [`alembic/versions/`](mitt-ai-backend/alembic/versions/) | Tables and migrations |
| 4 | [`agent/orchestrator.py`](mitt-ai-backend/src/mitt_ai/agent/orchestrator.py), [`agent/emotion.py`](mitt-ai-backend/src/mitt_ai/agent/emotion.py) | How chat messages are interpreted |
| 5 | [`services/task_service.py`](mitt-ai-backend/src/mitt_ai/services/task_service.py) | Confirmation, expiry, and duplicate protection |
| 6 | [`services/memory_service.py`](mitt-ai-backend/src/mitt_ai/services/memory_service.py) | Consent, deletion, and emotion rejection |
| 7 | [`agent/harness.py`](mitt-ai-backend/src/mitt_ai/agent/harness.py), [`agent/state_machine.py`](mitt-ai-backend/src/mitt_ai/agent/state_machine.py), [`agent/tool_harness.py`](mitt-ai-backend/src/mitt_ai/agent/tool_harness.py) | The separate harness path |
| 8 | [`telegram/`](mitt-ai-backend/src/mitt_ai/telegram/) | Bot commands, authorization, and message delivery |
| 9 | [`core/resilience.py`](mitt-ai-backend/src/mitt_ai/core/resilience.py) | Circuit breaker, retry, concurrency, and shutdown helpers (mostly not connected; see [Known gaps](#8-known-gaps)) |

### Docker Compose with PostgreSQL

```bash
cd mitt-ai-backend
docker compose build
docker compose run --rm mitt-ai alembic upgrade head
docker compose up
```

The database has no persistent volume, so `docker compose down` deletes its data. The password in the Compose file is for local development only.

## 6. Review the code against the guidelines

**Step 1. Confirm a clean baseline.** Run `--test` and `--eval` from [section 2](#2-run-the-notes-agent) and, for backend changes, the checks from [section 5](#5-run-and-understand-the-mitt-ai-backend).

**Step 2. Check each rule.** Compare the change with the enforcing code and its tests.

| Rule | Enforced in | Evidence | Ask yourself |
|---|---|---|---|
| 1. Offline by default | [`config/settings.toml`](config/settings.toml), [`core/config.py`](mitt-ai-backend/src/mitt_ai/core/config.py) | `test_config_validation_and_live_mode_guards` | Can any default setting or test reach the network? |
| 2. Code makes control decisions | [`validation.py`](src/guardrails/validation.py), [`orchestrator.py`](src/agent/orchestrator.py) | `test_invalid_tool_calls_never_execute`, `test_fabricated_citation_rejected_and_not_saved` | Is model output trusted before it is checked? |
| 3. No core dependencies | [`pyproject.toml`](pyproject.toml), [`packages/unified_llm/pyproject.toml`](packages/unified_llm/pyproject.toml) | `test_isolated_package_installation` | Is `dependencies` still empty in both files? |
| 4. SDK isolation | [`packages/unified_llm/src/`](packages/unified_llm/src/) | Command below | Does the package import application code? |
| 5. Private logs | [`tracing.py`](src/observability/tracing.py), [`core/logging.py`](mitt-ai-backend/src/mitt_ai/core/logging.py) | `test_secret_sentinel_in_exception_absent_from_traces_and_errors` | Could a new log field contain user text? |
| 6. No stored emotions | [`memory_service.py`](mitt-ai-backend/src/mitt_ai/services/memory_service.py) | [`test_services_and_db.py`](mitt-ai-backend/tests/test_services_and_db.py) | Does any new field or table hold a mood? |
| 7. Approved writes | [`task_service.py`](mitt-ai-backend/src/mitt_ai/services/task_service.py) | [`test_services_and_db.py`](mitt-ai-backend/tests/test_services_and_db.py), [`test_telegram_and_e2e.py`](mitt-ai-backend/tests/test_telegram_and_e2e.py) | Can model output cause a write without confirmation? |
| 8. Honest readiness | [Section 9](#9-release-readiness) | Results you ran yourself | Does each "verified" claim have evidence? |

For rule 4, this command should print nothing:

```bash
grep -rnE "^\s*(from|import) (agent|guardrails|memory|tools|observability|mitt_ai)\b" packages/unified_llm/src
```

**Step 3. Check the failure paths.** For each new operation, ask what happens if it times out, is cancelled, runs twice, or receives another user's ID. Look for a test of each case that applies.

**Step 4. Check that the control is active.** A class with passing tests protects nothing until the running application uses it. Trace it from [`run.py`](run.py) or [`api/app.py`](mitt-ai-backend/src/mitt_ai/api/app.py).

**Step 5. Record the result.** Note what you ran, what passed, and what you could not verify.

### Reviewer checklist

- [ ] Tests, evaluations, linting, and type checks pass.
- [ ] New behavior has tests for success and failure.
- [ ] Inputs and model output are validated before use.
- [ ] Database queries are limited to the current user.
- [ ] Logs, errors, and fixtures contain no secrets or user text.
- [ ] Database changes include a tested upgrade and downgrade.
- [ ] Documentation matches the behavior.

## 7. Make a change

<details>
<summary><strong>Add a note</strong></summary>

1. Add the text to `NOTES` in [`src/tools/search.py`](src/tools/search.py), in English and Khmer where possible.
2. Add its search words to `TOPIC_ALIASES`.
3. Add a case to [`evals/dataset_v1.json`](evals/dataset_v1.json).
4. Run `python run.py --test` and `python run.py --eval`.

</details>

<details>
<summary><strong>Add a tool to the notes agent</strong></summary>

1. Register a `ToolSpec` in [`src/tools/registry.py`](src/tools/registry.py), setting `read_only` and `requires_approval` correctly.
2. Add argument validation to `validate_call` in [`src/guardrails/validation.py`](src/guardrails/validation.py). It currently rejects every tool except `search_docs`.
3. Add the name to `allowed_tools` in [`config/settings.toml`](config/settings.toml).
4. Test valid calls, invalid arguments, and denied access.

Tools that require approval are always refused because the notes agent has no approval flow.

</details>

<details>
<summary><strong>Change the system prompt</strong></summary>

1. Edit `SYSTEM_PROMPT` and `PROMPT_VERSION` in [`src/agent/prompts.py`](src/agent/prompts.py).
2. Set the same `prompt_version` in [`config/settings.toml`](config/settings.toml), which is the value recorded in traces.
3. Run the evaluations. They use the offline stand-in, so they cannot measure a prompt's effect on a real model.

</details>

<details>
<summary><strong>Add an LLM provider</strong></summary>

1. Implement the `Provider` protocol in a new module under [`packages/unified_llm/src/unified_llm/`](packages/unified_llm/src/unified_llm/).
2. Convert provider failures into the types in [`errors.py`](packages/unified_llm/src/unified_llm/errors.py).
3. Export it and add it to `default_registry()` in [`__init__.py`](packages/unified_llm/src/unified_llm/__init__.py).
4. Test the request format, tool calls, usage, and errors with a simulated transport.

</details>

<details>
<summary><strong>Change the backend database</strong></summary>

1. Update [`db/models.py`](mitt-ai-backend/src/mitt_ai/db/models.py).
2. Add a migration in [`alembic/versions/`](mitt-ai-backend/alembic/versions/). Keep its revision ID to 32 characters or fewer, which is PostgreSQL's limit here.
3. On a disposable database, run `alembic upgrade head`, `alembic downgrade base`, then `alembic upgrade head`. The downgrade deletes all data.

</details>

## 8. Known gaps

These were found by comparing the documentation with the running code. Some contradict statements in older documents.

| Priority | Gap | Effect | Suggested fix |
|---|---|---|---|
| **High** | The backend accepts its built-in default `MITT_JWT_SECRET`, even when `MITT_ENVIRONMENT=production`. | Anyone with the source code can create a valid login token. | Refuse to start outside development with the default secret. |
| **High** | An empty `MITT_TELEGRAM_WEBHOOK_SECRET` disables webhook verification. | Someone who knows an authorized Telegram ID can forge messages from that user. | Require the secret whenever Telegram is enabled. |
| **High** | Nothing starts `ReminderScheduler`, and `MITT_SCHEDULER_ENABLED` has no effect. | Reminders are stored but never sent. | Start and stop the scheduler with the app. |
| **Medium** | The audit record for an unauthorized Telegram user is rolled back when the request is rejected. | The attempt appears in the logs but not in `audit_events`. | Save the record in its own transaction. |
| **Medium** | `CircuitBreaker`, `BoundedConcurrencyGuard`, and `RetryWithJitter` are not connected to the app, and shutdown does not wait for active runs. | These protections exist only in tests. | Connect them in `create_app`. |
| **Medium** | Chat and Telegram bypass `AgentHarness`. | Its protections do not cover the main entry points. | Move them to the harness, or document the split as intended. |
| **Medium** | Backend CI is in `mitt-ai-backend/.github/`, which GitHub ignores when this repository is the root. | Backend checks do not run on pull requests here. | Move the workflow to the root `.github/workflows/`. |
| **Medium** | Root CI does not fail on vulnerabilities found by `pip-audit` or Trivy. | Known vulnerabilities can be merged. | Make high-severity findings fail the build. |
| **Low** | `python run.py --live-eval` always exits with a usage error. | The option cannot be used. | Run `evals/run_live_eval.py` directly until it is fixed. |
| **Low** | The app creates tables outside Alembic. | Migrating after the first start fails. | Create tables only through migrations. |

## 9. Release readiness

Do not treat passing local tests as production readiness.

| Control | Status | Still needed |
|---|---|---|
| Offline notes agent, tests, and evaluations | **Verified locally** | None for local use |
| `unified_llm` standalone install and adapters | **Verified with simulated responses** | Test against real providers |
| Backend tests, linting, types, and SQLite migrations | **Verified locally** | Run in CI |
| PostgreSQL 16 | **Previously recorded** in [`TEST_RESULTS.md`](mitt-ai-backend/docs/TEST_RESULTS.md) | Run in CI |
| Real model quality, Khmer quality, and latency | **Untested** | Run the live evaluation and score it by hand |
| Real Telegram delivery | **Untested** | Test with a private bot |
| Authentication | **Blocks release** | Fix the default secret and add an identity provider |
| Reminder delivery | **Blocks release** | Start the scheduler and support multiple instances |
| Rate limiting | **Partial** | API limits are per process and need shared storage to scale |
| Data retention | **Partial** | Define retention periods and full account deletion |
| Secret management | **Blocks release** | Use a secret manager with rotation |
| Spending limits | **Blocks release** | Local limits are estimates; set hard limits with each provider |
| Load testing and monitoring | **Blocks release** | Test the deployed system and connect [`alerts.yml`](mitt-ai-backend/docs/alerts.yml) |
| Rollback | **Blocks release** | Complete the [rollback drill](mitt-ai-backend/docs/ROLLBACK_DRILL.md) |

## 10. Configuration and live mode

### Notes agent

Settings are in [`config/settings.toml`](config/settings.toml); invalid values stop the program at startup.

| Setting | Offline | Live | Purpose |
|---|---|---|---|
| `max_input_chars` | 500 | 500 | Longest accepted question |
| `max_steps` | 3 | 4 | Model turns per run |
| `run_budget_seconds` | 5 | 15 | Total time for a run |
| `per_call_timeout_seconds` | 2 | 8 | Time for one provider or tool call |
| `max_tool_calls` | 3 | 3 | Tool calls per run |
| `max_repeated_tool_calls` | 2 | 2 | Identical tool calls allowed |
| `max_retries` | 2 | 2 | Retries after a temporary error |
| `max_spend_usd` | n/a | 0.05 | Estimated cost limit per run |

### Live evaluation

> **This sends data to OpenRouter and costs money.** The cost limit applies to each question, not the whole evaluation. It relies on a rough estimate, especially for Khmer, so set a hard limit in your OpenRouter account too.

1. In `config/settings.toml`, set `live_enabled = true` under `[live]`.
2. Export your key in the shell. The notes agent does not read `.env` files.

   ```bash
   export OPENROUTER_API_KEY="..."
   ```

3. Run the evaluation from the repository root:

   ```bash
   python evals/run_live_eval.py --trials 2 --model openai/gpt-4o-mini --confirm-live
   ```

4. Score the answers with the printed rubric, then set `live_enabled` back to `false`.

The report does not include answer text, so capture the answers separately if you need to score them.

### MITT AI backend

Settings use the `MITT_` prefix and can come from the environment or `mitt-ai-backend/.env`. [`.env.example`](mitt-ai-backend/.env.example) lists the common ones; [`core/config.py`](mitt-ai-backend/src/mitt_ai/core/config.py) has them all.

| Setting | Default | Purpose |
|---|---|---|
| `MITT_ENVIRONMENT` | `development` | Only `development` accepts the `X-User-Id` header; other values require a JWT |
| `MITT_JWT_SECRET` | Insecure placeholder | **Must be changed** outside development; missing from `.env.example` |
| `MITT_DATABASE_URL` | Local SQLite file | Database connection |
| `MITT_LIVE_LLM_ENABLED` | `false` | Allows real provider calls |
| `MITT_LLM_PROVIDER` | `offline` | `offline`, `openrouter`, `openai`, `anthropic`, or `gemini` |
| `MITT_MAX_DAILY_SPEND_USD` | `1.0` | Estimated daily cost limit |
| `MITT_TELEGRAM_BOT_TOKEN` | Empty | Enables real Telegram messages |
| `MITT_TELEGRAM_WEBHOOK_SECRET` | Empty | Verifies webhook requests; always set it when using the webhook |
| `MITT_AUTHORIZED_TELEGRAM_USER_IDS` | `[]` | Telegram users allowed to use the bot |

With a token and at least one authorized ID set, run the bot locally from `mitt-ai-backend/`:

```bash
.venv/bin/python -m mitt_ai.telegram.polling
```

Never commit `.env` files or API keys.

## 11. Operations

**Turn off external calls**

- Notes agent: set `mode = "offline"` and `live_enabled = false`, then unset `OPENROUTER_API_KEY`.
- Backend: set `MITT_LIVE_LLM_ENABLED=false` and `MITT_LLM_PROVIDER=offline`, clear `MITT_TELEGRAM_BOT_TOKEN`, then restart.

**Watch for**

| Signal | Possible cause |
|---|---|
| Rising `provider_failure` or `timeout` | Provider outage or slow network |
| Rising `denial` | Prompt injection or a model behavior change |
| `spend_limit_exceeded` | Unexpected usage or a limit set too low |
| `/ready` returns `503` | Database unavailable |

The backend also serves Prometheus metrics at `/metrics`, without authentication. Restrict access to it.

**Roll back**

1. Switch to offline mode.
2. Redeploy the previous known-good version.
3. Reverse a database migration only after confirming that a backup can be restored.
4. Verify the notes agent with `--test` and `--eval`, or the backend with `/health` and `/ready`.

The full backend procedure is in [`ROLLBACK_DRILL.md`](mitt-ai-backend/docs/ROLLBACK_DRILL.md).

**Run the notes agent in Docker**

```bash
docker build -t agent-baseline .
docker run --rm agent-baseline "What is an agent?"
```

## 12. Troubleshooting

| Problem | Solution |
|---|---|
| JSON appears alongside the answer | Those are traces; add `2>/dev/null`. |
| The agent does not know something in the notes | Use a keyword from `TOPIC_ALIASES`; search does not understand paraphrases. |
| `--live-eval` prints a usage error | Run `python evals/run_live_eval.py` directly. |
| `ModuleNotFoundError: unified_llm` in the backend | Repeat the last command of [step 1](#5-run-and-understand-the-mitt-ai-backend). |
| The backend tries to reach PostgreSQL | `.env.example` uses PostgreSQL; export the SQLite `MITT_DATABASE_URL`. |
| `table users already exists` | The app started before migrations ran. Use a new database if the data is disposable; otherwise back it up and compare its schema with the migrations first. |
| API returns `403` | Send `X-User-Id` in development, or a valid JWT elsewhere. |
| API returns `429` | A rate or budget limit was reached; check the error code in the response. |

## 13. Further documentation

| Topic | Document |
|---|---|
| Architecture decisions | [`docs/architecture.md`](docs/architecture.md), [`DECISIONS.md`](mitt-ai-backend/docs/DECISIONS.md) |
| `unified_llm` | [`packages/unified_llm/README.md`](packages/unified_llm/README.md) |
| Backend overview | [`mitt-ai-backend/README.md`](mitt-ai-backend/README.md), [`ARCHITECTURE.md`](mitt-ai-backend/docs/ARCHITECTURE.md) |
| Agent harness | [`AGENT_HARNESS.md`](mitt-ai-backend/docs/AGENT_HARNESS.md) |
| Security | [`SECURITY.md`](mitt-ai-backend/docs/SECURITY.md) |
| Database | [`DATABASE.md`](mitt-ai-backend/docs/DATABASE.md) |
| Deployment | [`DEPLOYMENT.md`](mitt-ai-backend/docs/DEPLOYMENT.md) |
| Performance | [`PERFORMANCE.md`](mitt-ai-backend/docs/PERFORMANCE.md), [`BENCHMARKS.md`](mitt-ai-backend/docs/BENCHMARKS.md) |
| Past defects | [`DEFECTS.md`](mitt-ai-backend/docs/DEFECTS.md) |

Some of these documents predate the current code. Where they disagree with this README, check the code.

Licensed under the terms in [`LICENSE`](LICENSE).

# AGENTS.md — MITT AI Engineering Rules & Ownership

## Swarm Roles & Module Ownership

| Role | Primary Ownership |
|---|---|
| Team Leader | Planning, integration, tracking (`docs/TASKS.md`, `docs/IMPLEMENTATION_PLAN.md`) |
| Solution Architect | Modular monolith boundaries, DB schema (`src/mitt_ai/db/`, `alembic/`, `docs/ARCHITECTURE.md`) |
| LLM Engineer | Reusable `unified_llm` SDK (`../packages/unified_llm`), OpenRouter adapter, spend tracking |
| AI Agent Engineer | Orchestrator, prompts, intent recognition, tools (`src/mitt_ai/agent/`) |
| Backend Engineer | FastAPI routes, schemas, task service (`src/mitt_ai/api/`, `src/mitt_ai/services/task_service.py`) |
| Memory Engineer | Profiles, conversation history, long-term memory (`profile_service.py`, `memory_service.py`) |
| Conversation Engineer | Khmer + English tone and emotional awareness (`src/mitt_ai/agent/emotion.py`) |
| Integration Engineer | Private Telegram bot & APScheduler reminders (`src/mitt_ai/telegram/`, `reminder_service.py`) |
| Security Engineer | Authorization, confirmation hashing, redacted logging, privacy (`core/logging.py`, `audit_service.py`) |
| QA Engineer | Pytest suites, coverage gates, regression/E2E verification (`tests/`, `docs/TEST_RESULTS.md`) |
| DevOps Engineer | Non-root `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |
| Independent Reviewer | Final code quality, security, and requirement audit (`docs/DEFECTS.md`, `docs/PRODUCTION_READINESS.md`) |

## Non-Negotiable Engineering Rules

1. Stay offline by default (`MITT_LIVE_LLM_ENABLED=false`). Never spend API credits or send real Telegram messages in automated tests.
2. Keep `unified_llm` free of MITT AI domain logic, Telegram, or database imports.
3. Validate every model-generated action before execution; require explicit user confirmation for sensitive mutations (task creation from conversation).
4. Never persist inferred user emotions in long-term memory or task drafts.
5. Never log raw conversation text, prompts, answers, or secrets.
6. Preserve working functionality in the sibling `agent-baseline` repo.

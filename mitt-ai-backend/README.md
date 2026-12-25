# MITT AI — Personal AI Companion & Task Assistant

MITT AI is a modular-monolith FastAPI + PostgreSQL + SQLAlchemy + Alembic + APScheduler + Private Telegram Bot backend powered by the independently installable `unified_llm` Python SDK.

## Quick Start (Local, Offline by Default)

```bash
cd mitt-ai-backend
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python --no-build-isolation --no-deps ../packages/unified_llm

# Run Alembic migrations (SQLite local dev)
MITT_DATABASE_URL="sqlite:///./mitt_ai.db" .venv/bin/alembic upgrade head

# Run quality gates
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest --cov=mitt_ai --cov-report=term-missing --cov-fail-under=80
```

## Docker Compose (PostgreSQL 16 + MITT AI API)

```bash
cd mitt-ai-backend
docker compose up --build
```

## Documentation Index

- [AGENTS.md](AGENTS.md) — Engineering swarm roles, boundaries, and autonomous rules
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Modular monolith architecture and mandatory data flow
- [docs/DATABASE.md](docs/DATABASE.md) — Relational schema, constraints, indexes, and Alembic migrations
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Nine-phase MVP implementation plan
- [docs/TASKS.md](docs/TASKS.md) — Complete T01–T80 tracking matrix (77 active, T11–T13 deferred)
- [docs/DECISIONS.md](docs/DECISIONS.md) — Architecture Decision Records
- [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md) — Verified automated test, lint, typecheck, and coverage evidence
- [docs/DEFECTS.md](docs/DEFECTS.md) — Defects discovered and resolved during verification
- [docs/SECURITY.md](docs/SECURITY.md) — Authorization, privacy, confirmation, and logging controls
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Local, Docker Compose, and CI/CD deployment instructions
- [docs/PRODUCTION_READINESS.md](docs/PRODUCTION_READINESS.md) — Honest readiness matrix and remaining blockers

# Deployment & Operations Guide

## Local Development (Offline)

```bash
cd mitt-ai-backend
cp .env.example .env
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python --no-build-isolation --no-deps ../packages/unified_llm
MITT_DATABASE_URL="sqlite:///./mitt_ai.db" .venv/bin/alembic upgrade head
.venv/bin/uvicorn mitt_ai.api.app:create_app --factory --reload --port 8000
```

## Docker Compose (PostgreSQL 16 + MITT AI)

```bash
cd mitt-ai-backend
docker compose up --build -d
docker compose exec mitt-ai alembic upgrade head
curl -sf http://localhost:8000/health
curl -sf http://localhost:8000/ready
```

## Disabling Live LLM / Telegram (Kill Switch)

1. Set `MITT_LIVE_LLM_ENABLED=false` and `MITT_LLM_PROVIDER=offline`.
2. Unset `MITT_OPENROUTER_API_KEY` and `MITT_TELEGRAM_BOT_TOKEN`.
3. Restart container/service and verify `/health` and `/ready` return HTTP `200`.

## Rollback Procedure

1. Deploy previous immutable image tag/digest.
2. If schema rollback is required, run `alembic downgrade -1` only after verifying backup snapshot.
3. Re-run health checks and `pytest` smoke suite.

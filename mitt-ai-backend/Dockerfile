FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd --system app && useradd --system --gid app --create-home app

WORKDIR /app

COPY packages/unified_llm /app/packages/unified_llm
COPY mitt-ai-backend/pyproject.toml /app/mitt-ai-backend/pyproject.toml
COPY mitt-ai-backend/README.md /app/mitt-ai-backend/README.md
COPY mitt-ai-backend/src /app/mitt-ai-backend/src
COPY mitt-ai-backend/alembic.ini /app/mitt-ai-backend/alembic.ini
COPY mitt-ai-backend/alembic /app/mitt-ai-backend/alembic

RUN pip install --no-cache-dir --no-build-isolation --no-deps /app/packages/unified_llm && \
    pip install --no-cache-dir /app/mitt-ai-backend

RUN chown -R app:app /app

WORKDIR /app/mitt-ai-backend
USER app

EXPOSE 8000

CMD ["uvicorn", "mitt_ai.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

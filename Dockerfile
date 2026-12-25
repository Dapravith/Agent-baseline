FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd --system app && useradd --system --gid app --create-home app

WORKDIR /app

COPY packages/unified_llm /app/packages/unified_llm
RUN pip install --no-cache-dir --no-build-isolation --no-deps /app/packages/unified_llm

COPY run.py /app/run.py
COPY config/settings.toml /app/config/settings.toml
COPY src /app/src
COPY evals /app/evals
COPY examples /app/examples
COPY mitt-ai-backend/src /app/mitt-ai-backend/src
COPY tests /app/tests

RUN chown -R app:app /app

USER app

ENTRYPOINT ["python", "/app/run.py"]
CMD ["What is an agent?"]

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from unified_llm import redact_secrets

APPROVED_LOG_FIELDS = frozenset(
    {
        "event",
        "run_id",
        "user_id",
        "channel",
        "intent",
        "action",
        "outcome",
        "elapsed_ms",
        "step",
        "attempt",
        "provider",
        "model",
        "request_id",
        "usage",
        "error_code",
        "status_code",
        "reminder_id",
        "task_id",
    }
)


def _sanitize(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_secrets(str(value))


def get_logger(name: str = "mitt_ai") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(event: str, **fields: Any) -> dict[str, Any]:
    """Emit structured JSON metadata only; never logs prompts, answers, or secrets."""
    payload: dict[str, Any] = {"event": redact_secrets(event)}
    for key, value in fields.items():
        if key in APPROVED_LOG_FIELDS and value is not None:
            payload[key] = _sanitize(value)
    get_logger().info(json.dumps(payload, ensure_ascii=False))
    return payload

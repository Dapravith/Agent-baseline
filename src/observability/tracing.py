from __future__ import annotations

import json
import sys
from typing import Any, Callable

from unified_llm import redact_secrets

APPROVED_TRACE_FIELDS = frozenset(
    {
        "run_id",
        "prompt_version",
        "step",
        "elapsed_ms",
        "status",
        "outcome",
        "tool_name",
        "attempt",
        "usage",
        "provider",
        "model",
        "request_id",
        "error_code",
    }
)

TraceSink = Callable[[dict[str, Any]], None]


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_secrets(str(value))


def trace(event: str, *, sink: TraceSink | None = None, **fields: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"event": redact_secrets(str(event))}
    for key, value in fields.items():
        if key in APPROVED_TRACE_FIELDS and value is not None:
            record[key] = _sanitize_value(value)
    if sink is not None:
        sink(record)
    else:
        print(json.dumps(record, ensure_ascii=False), file=sys.stderr)
    return record

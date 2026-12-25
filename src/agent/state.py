from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import uuid

from unified_llm import Message, Usage


class Outcome(str, Enum):
    SUCCESS = "success"
    MISSING_EVIDENCE = "missing_evidence"
    DENIAL = "denial"
    TIMEOUT = "timeout"
    LIMIT_EXHAUSTED = "limit_exhausted"
    PROVIDER_FAILURE = "provider_failure"
    INVALID_INPUT = "invalid_input"
    CANCELLED = "cancelled"


@dataclass
class State:
    question: str
    messages: list[Message] = field(default_factory=list)
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    session_id: str = "default"
    prompt_version: str = "v1.1"
    tool_result: str | None = None
    retrieved_ids: set[str] = field(default_factory=set)
    tool_calls_made: int = 0
    call_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    attempts: int = 0
    estimated_spend_usd: float = 0.0


@dataclass(frozen=True)
class RunResult:
    answer: str
    outcome: Outcome
    run_id: str
    prompt_version: str
    citations: tuple[str, ...] = ()
    steps: int = 0
    attempts: int = 0
    elapsed_ms: int = 0
    usage: Usage = field(default_factory=Usage.unknown)
    provider: str | None = None
    model: str | None = None
    request_id: str | None = None
    error_code: str | None = None

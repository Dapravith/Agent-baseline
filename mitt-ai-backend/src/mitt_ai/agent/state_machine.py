from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from mitt_ai.core.errors import MittAIError
from mitt_ai.db.models import utcnow


class ExecutionState(StrEnum):
    RECEIVED = "received"
    AUTHENTICATED = "authenticated"
    ROUTED = "routed"
    CONTEXT_READY = "context_ready"
    MODEL_RUNNING = "model_running"
    TOOL_PENDING = "tool_pending"
    TOOL_RUNNING = "tool_running"
    VALIDATING = "validating"
    COMPLETED = "completed"
    WAITING_FOR_CONFIRMATION = "waiting_for_confirmation"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    FAILED = "failed"
    RECOVERING = "recovering"


TERMINAL_STATES: frozenset[ExecutionState] = frozenset(
    {
        ExecutionState.COMPLETED,
        ExecutionState.CANCELLED,
        ExecutionState.TIMEOUT,
        ExecutionState.FAILED,
    }
)

ALLOWED_TRANSITIONS: dict[ExecutionState, frozenset[ExecutionState]] = {
    ExecutionState.RECEIVED: frozenset(
        {
            ExecutionState.AUTHENTICATED,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.AUTHENTICATED: frozenset(
        {
            ExecutionState.ROUTED,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.ROUTED: frozenset(
        {
            ExecutionState.CONTEXT_READY,
            ExecutionState.TOOL_PENDING,
            ExecutionState.VALIDATING,
            ExecutionState.WAITING_FOR_CONFIRMATION,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.CONTEXT_READY: frozenset(
        {
            ExecutionState.MODEL_RUNNING,
            ExecutionState.TOOL_PENDING,
            ExecutionState.VALIDATING,
            ExecutionState.WAITING_FOR_CONFIRMATION,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.MODEL_RUNNING: frozenset(
        {
            ExecutionState.TOOL_PENDING,
            ExecutionState.VALIDATING,
            ExecutionState.WAITING_FOR_CONFIRMATION,
            ExecutionState.RECOVERING,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.TOOL_PENDING: frozenset(
        {
            ExecutionState.TOOL_RUNNING,
            ExecutionState.WAITING_FOR_CONFIRMATION,
            ExecutionState.RECOVERING,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.TOOL_RUNNING: frozenset(
        {
            ExecutionState.MODEL_RUNNING,
            ExecutionState.TOOL_PENDING,
            ExecutionState.VALIDATING,
            ExecutionState.RECOVERING,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.VALIDATING: frozenset(
        {
            ExecutionState.COMPLETED,
            ExecutionState.WAITING_FOR_CONFIRMATION,
            ExecutionState.RECOVERING,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.WAITING_FOR_CONFIRMATION: frozenset(
        {
            ExecutionState.TOOL_PENDING,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.RECOVERING: frozenset(
        {
            ExecutionState.ROUTED,
            ExecutionState.CONTEXT_READY,
            ExecutionState.MODEL_RUNNING,
            ExecutionState.TOOL_PENDING,
            ExecutionState.VALIDATING,
            ExecutionState.COMPLETED,
            ExecutionState.CANCELLED,
            ExecutionState.TIMEOUT,
            ExecutionState.FAILED,
        }
    ),
    ExecutionState.COMPLETED: frozenset(),
    ExecutionState.CANCELLED: frozenset(),
    ExecutionState.TIMEOUT: frozenset(),
    ExecutionState.FAILED: frozenset(),
}


class InvalidStateTransitionError(MittAIError):
    def __init__(self, current_state: ExecutionState, target_state: ExecutionState) -> None:
        self.current_state = current_state
        self.target_state = target_state
        super().__init__(
            f"Invalid state transition: {current_state.value} -> {target_state.value}.",
            code="invalid_state_transition",
            status_code=409,
        )


class StepLimitExceededError(MittAIError):
    def __init__(self, max_steps: int) -> None:
        self.max_steps = max_steps
        super().__init__(
            f"Execution exceeded maximum step limit of {max_steps}.",
            code="step_limit_exceeded",
            status_code=429,
        )


class LoopDetectedError(MittAIError):
    def __init__(self, call_signature: str, count: int) -> None:
        self.call_signature = call_signature
        self.count = count
        super().__init__(
            f"Repeated call loop detected for signature {call_signature!r} (count={count}).",
            code="loop_detected",
            status_code=409,
        )


@dataclass(frozen=True)
class ExecutionCheckpoint:
    run_id: str
    user_id: str
    state: ExecutionState
    step: int
    path: str | None = None
    intent: str | None = None
    tool_history: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "user_id": self.user_id,
            "state": self.state.value,
            "step": self.step,
            "path": self.path,
            "intent": self.intent,
            "tool_history": list(self.tool_history),
            "metadata": dict(self.metadata),
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionCheckpoint:
        created_raw = data.get("created_at")
        created_at = (
            datetime.fromisoformat(created_raw) if isinstance(created_raw, str) else utcnow()
        )
        return cls(
            run_id=str(data["run_id"]),
            user_id=str(data["user_id"]),
            state=ExecutionState(str(data["state"])),
            step=int(data.get("step", 0)),
            path=str(data["path"]) if data.get("path") is not None else None,
            intent=str(data["intent"]) if data.get("intent") is not None else None,
            tool_history=tuple(str(item) for item in data.get("tool_history", ())),
            metadata=dict(data.get("metadata", {})),
            created_at=created_at,
        )


class ExecutionStateMachine:
    """Finite state machine enforcing explicit transitions, step caps, and loop guards."""

    def __init__(
        self,
        *,
        run_id: str,
        user_id: str,
        max_steps: int = 6,
        max_repeated_calls: int = 2,
        initial_state: ExecutionState = ExecutionState.RECEIVED,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if max_repeated_calls <= 1:
            raise ValueError("max_repeated_calls must be at least 2.")
        self.run_id = run_id
        self.user_id = user_id
        self.max_steps = max_steps
        self.max_repeated_calls = max_repeated_calls
        self._state = initial_state
        self._step = 0
        self._history: list[ExecutionState] = [initial_state]
        self._call_counts: dict[str, int] = {}
        self._tool_history: list[str] = []

    @property
    def state(self) -> ExecutionState:
        return self._state

    @property
    def step(self) -> int:
        return self._step

    @property
    def history(self) -> tuple[ExecutionState, ...]:
        return tuple(self._history)

    @property
    def tool_history(self) -> tuple[str, ...]:
        return tuple(self._tool_history)

    @property
    def is_terminal(self) -> bool:
        return self._state in TERMINAL_STATES

    def can_transition(self, target: ExecutionState) -> bool:
        return target in ALLOWED_TRANSITIONS[self._state]

    def transition(self, target: ExecutionState) -> ExecutionState:
        if target not in ALLOWED_TRANSITIONS[self._state]:
            raise InvalidStateTransitionError(self._state, target)
        self._state = target
        self._history.append(target)
        return self._state

    def record_step(self, *, call_signature: str | None = None) -> int:
        next_step = self._step + 1
        if next_step > self.max_steps:
            raise StepLimitExceededError(self.max_steps)

        if call_signature is not None:
            next_count = self._call_counts.get(call_signature, 0) + 1
            if next_count >= self.max_repeated_calls:
                raise LoopDetectedError(call_signature, next_count)
            self._call_counts[call_signature] = next_count
            self._tool_history.append(call_signature)

        self._step = next_step
        return self._step

    def checkpoint(
        self,
        *,
        path: str | None = None,
        intent: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionCheckpoint:
        return ExecutionCheckpoint(
            run_id=self.run_id,
            user_id=self.user_id,
            state=self._state,
            step=self._step,
            path=path,
            intent=intent,
            tool_history=tuple(self._tool_history),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: ExecutionCheckpoint,
        *,
        max_steps: int = 6,
        max_repeated_calls: int = 2,
        recover: bool = False,
    ) -> ExecutionStateMachine:
        start_state = (
            ExecutionState.RECOVERING
            if recover and checkpoint.state != ExecutionState.COMPLETED
            else checkpoint.state
        )
        machine = cls(
            run_id=checkpoint.run_id,
            user_id=checkpoint.user_id,
            max_steps=max_steps,
            max_repeated_calls=max_repeated_calls,
            initial_state=start_state,
        )
        machine._step = checkpoint.step
        for sig in checkpoint.tool_history:
            machine._tool_history.append(sig)
            machine._call_counts[sig] = machine._call_counts.get(sig, 0) + 1
        return machine

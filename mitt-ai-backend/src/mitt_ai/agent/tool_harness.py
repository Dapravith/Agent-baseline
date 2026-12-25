from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic
from typing import Any

from pydantic import BaseModel, ValidationError

from mitt_ai.core.errors import (
    ConfirmationError,
    MittAIError,
    UnauthorizedError,
    ValidationDomainError,
)
from mitt_ai.core.logging import log_event


class ToolRisk(StrEnum):
    READ_ONLY = "read_only"
    REVERSIBLE_WRITE = "reversible_write"
    SENSITIVE_WRITE = "sensitive_write"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"


class ToolTimeoutError(MittAIError):
    def __init__(self, tool_name: str, timeout_seconds: float) -> None:
        self.tool_name = tool_name
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"Tool {tool_name!r} timed out after {timeout_seconds:.2f}s.",
            code="tool_timeout",
            status_code=504,
        )


class ToolExecutionError(MittAIError):
    def __init__(self, tool_name: str, detail: str = "Tool execution failed.") -> None:
        self.tool_name = tool_name
        super().__init__(detail, code="tool_execution_error", status_code=500)


class ToolCancelledError(MittAIError):
    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        super().__init__(
            f"Tool {tool_name!r} was cancelled before completion.",
            code="tool_cancelled",
            status_code=499,
        )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel] | None
    required_permissions: frozenset[str]
    risk: ToolRisk
    timeout_seconds: float
    max_retries: int
    idempotent: bool
    requires_confirmation: bool
    audit_required: bool
    handler: Callable[[Any], Any]

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("ToolSpec.name must be non-empty.")
        if self.timeout_seconds <= 0:
            raise ValueError("ToolSpec.timeout_seconds must be positive.")
        if self.max_retries < 0:
            raise ValueError("ToolSpec.max_retries must be non-negative.")


@dataclass(frozen=True)
class ToolExecutionResult:
    tool_name: str
    risk: ToolRisk
    output: Any
    attempts: int
    elapsed_ms: float
    audited: bool


class ToolExecutionHarness:
    """Allowlisted, risk-classified tool execution engine with strict schema and timeout guards."""

    def __init__(self, *, max_workers: int = 4) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be positive.")
        self._specs: dict[str, ToolSpec] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="mitt-tool-harness",
        )

    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        spec = self._specs.get(name)
        if spec is None:
            raise UnauthorizedError(f"Tool {name!r} is not registered in the allowlist.")
        return spec

    def list_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs.values())

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        user_id: str,
        permissions: frozenset[str],
        confirmed: bool = False,
        cancel_event: threading.Event | None = None,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
        run_id: str | None = None,
    ) -> ToolExecutionResult:
        if cancel_event is not None and cancel_event.is_set():
            raise ToolCancelledError(name)

        spec = self.get(name)
        missing_perms = spec.required_permissions - permissions
        if missing_perms:
            raise UnauthorizedError(
                f"Missing required permission(s) for tool {name!r}: {sorted(missing_perms)}."
            )

        if spec.requires_confirmation and not confirmed:
            raise UnauthorizedError(f"Tool {name!r} requires explicit user confirmation.")

        if not isinstance(arguments, dict):
            raise ValidationDomainError("Tool arguments must be a dictionary.")

        try:
            validated_input = spec.input_schema.model_validate(arguments)
        except ValidationError as exc:
            error_fields = sorted(
                {".".join(str(loc) for loc in err["loc"]) for err in exc.errors()}
            )
            raise ValidationDomainError(
                f"Invalid input for tool {name!r}: {error_fields}."
            ) from exc

        # Never blindly retry non-idempotent tools even if max_retries was configured > 0.
        effective_retries = spec.max_retries if spec.idempotent else 0
        max_attempts = 1 + effective_retries
        start = monotonic()
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise ToolCancelledError(name)

            future = self._executor.submit(spec.handler, validated_input)
            try:
                raw_output = future.result(timeout=spec.timeout_seconds)
            except FuturesTimeoutError as exc:
                future.cancel()
                last_exc = ToolTimeoutError(name, spec.timeout_seconds)
                if attempt < max_attempts:
                    continue
                self._emit_audit(
                    spec,
                    user_id=user_id,
                    run_id=run_id,
                    outcome="timeout",
                    attempts=attempt,
                    elapsed_ms=(monotonic() - start) * 1000.0,
                    audit_callback=audit_callback,
                )
                raise last_exc from exc
            except (UnauthorizedError, ValidationDomainError, ConfirmationError):
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < max_attempts:
                    continue
                self._emit_audit(
                    spec,
                    user_id=user_id,
                    run_id=run_id,
                    outcome="error",
                    attempts=attempt,
                    elapsed_ms=(monotonic() - start) * 1000.0,
                    audit_callback=audit_callback,
                )
                raise ToolExecutionError(name, f"Tool {name!r} failed during execution.") from exc

            if spec.output_schema is not None:
                try:
                    output: Any = spec.output_schema.model_validate(raw_output)
                except ValidationError as exc:
                    raise ValidationDomainError(
                        f"Tool {name!r} returned output violating its schema."
                    ) from exc
            else:
                output = raw_output

            elapsed_ms = (monotonic() - start) * 1000.0
            audited = self._emit_audit(
                spec,
                user_id=user_id,
                run_id=run_id,
                outcome="success",
                attempts=attempt,
                elapsed_ms=elapsed_ms,
                audit_callback=audit_callback,
            )
            return ToolExecutionResult(
                tool_name=spec.name,
                risk=spec.risk,
                output=output,
                attempts=attempt,
                elapsed_ms=elapsed_ms,
                audited=audited,
            )

        raise ToolExecutionError(name, f"Tool {name!r} failed.") from last_exc

    def _emit_audit(
        self,
        spec: ToolSpec,
        *,
        user_id: str,
        run_id: str | None,
        outcome: str,
        attempts: int,
        elapsed_ms: float,
        audit_callback: Callable[[dict[str, Any]], None] | None,
    ) -> bool:
        log_event(
            "tool_execution",
            run_id=run_id,
            user_id=user_id,
            action=f"tool.{spec.name}",
            outcome=outcome,
            attempt=attempts,
            elapsed_ms=max(0, round(elapsed_ms)),
        )
        if not spec.audit_required:
            return False
        if audit_callback is not None:
            audit_callback(
                {
                    "tool_name": spec.name,
                    "risk": spec.risk.value,
                    "user_id": user_id,
                    "run_id": run_id,
                    "outcome": outcome,
                    "attempts": attempts,
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            )
        return True

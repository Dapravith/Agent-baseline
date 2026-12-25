from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from guardrails.validation import ToolAuthorizationError, TrustedContext, validate_call
from tools.registry import ToolSpec


@dataclass(frozen=True)
class Principal:
    user_id: str = "local-user"
    tenant_id: str = "default"
    allow_writes: bool = False


class PermissionGate:
    """Authorizes model tool calls against trusted app context, registry, and schema."""

    def __init__(
        self,
        *,
        allowed_tools: tuple[str, ...],
        tool_specs: Mapping[str, ToolSpec],
        context: TrustedContext,
        principal: Principal | None = None,
        max_query_chars: int = 500,
    ) -> None:
        self.allowed_tools = allowed_tools
        self.tool_specs = tool_specs
        self.context = context
        self.principal = principal or Principal()
        self.max_query_chars = max_query_chars

    def authorize(self, name: Any, arguments: Any) -> dict[str, str]:
        validated = validate_call(
            name,
            arguments,
            self.allowed_tools,
            registry=self.tool_specs,
            context=self.context,
            max_query_chars=self.max_query_chars,
        )
        spec = self.tool_specs[name]
        if not spec.read_only and not self.principal.allow_writes:
            raise ToolAuthorizationError("Write tools are not permitted in read-only context.")
        if spec.requires_approval:
            raise ToolAuthorizationError("Tool requires explicit out-of-band user approval.")
        return validated

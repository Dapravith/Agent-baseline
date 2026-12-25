from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mitt_ai.core.errors import UnauthorizedError, ValidationDomainError


@dataclass(frozen=True)
class ToolDefinitionEntry:
    name: str
    description: str
    read_only: bool
    requires_confirmation: bool
    required_keys: frozenset[str]
    optional_keys: frozenset[str]
    handler: Callable[..., Any]


class AgentToolRegistry:
    """Explicit allowlisted tool registry with schema and confirmation checks."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinitionEntry] = {}

    def register(self, entry: ToolDefinitionEntry) -> None:
        self._tools[entry.name] = entry

    def validate_and_authorize(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        allowed_tools: frozenset[str],
        confirmed: bool = False,
    ) -> ToolDefinitionEntry:
        if name not in allowed_tools or name not in self._tools:
            raise UnauthorizedError(f"Tool {name!r} is not permitted.")
        entry = self._tools[name]
        if not isinstance(arguments, dict):
            raise ValidationDomainError("Tool arguments must be a dictionary.")
        keys = set(arguments.keys())
        missing = entry.required_keys - keys
        extra = keys - (entry.required_keys | entry.optional_keys)
        if missing:
            raise ValidationDomainError(f"Missing required tool argument(s): {sorted(missing)}.")
        if extra:
            raise ValidationDomainError(f"Unexpected tool argument(s): {sorted(extra)}.")
        if entry.requires_confirmation and not confirmed:
            raise UnauthorizedError(f"Tool {name!r} requires explicit user confirmation.")
        return entry

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from tools.search import search_docs
from unified_llm import ToolDefinition


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    read_only: bool = True
    requires_approval: bool = False

    def to_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )


TOOL_SPECS: dict[str, ToolSpec] = {
    "search_docs": ToolSpec(
        name="search_docs",
        description="Search approved notes by keyword or curated Khmer alias.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 500,
                    "description": "Search query for approved notes.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=search_docs,
        read_only=True,
        requires_approval=False,
    )
}

TOOLS = {name: spec.handler for name, spec in TOOL_SPECS.items()}


def get_tool_definitions(allowed_tools: tuple[str, ...] | list[str]) -> tuple[ToolDefinition, ...]:
    return tuple(
        TOOL_SPECS[name].to_definition()
        for name in allowed_tools
        if name in TOOL_SPECS
    )


def execute(name: str, arguments: dict[str, Any]) -> str:
    if name not in TOOL_SPECS:
        raise ValueError(f"Tool {name!r} is not registered.")
    return TOOL_SPECS[name].handler(**arguments)

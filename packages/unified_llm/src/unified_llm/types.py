from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ToolDefinition.name must be a non-empty string.")
        if not isinstance(self.description, str):
            raise ValueError("ToolDefinition.description must be a string.")
        if not isinstance(self.parameters, dict):
            raise ValueError("ToolDefinition.parameters must be a JSON schema dict.")


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("ToolCall.id must be a non-empty string.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ToolCall.name must be a non-empty string.")
        if not isinstance(self.arguments, dict):
            raise ValueError("ToolCall.arguments must be a dict.")


@dataclass(frozen=True)
class ToolResult:
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.tool_call_id, str) or not self.tool_call_id.strip():
            raise ValueError("ToolResult.tool_call_id must be a non-empty string.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ToolResult.name must be a non-empty string.")
        if not isinstance(self.content, str):
            raise ValueError("ToolResult.content must be a string.")


@dataclass(frozen=True)
class Message:
    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"Unsupported role: {self.role!r}")
        if self.role == "tool":
            if not self.tool_call_id:
                raise ValueError("Tool messages require tool_call_id.")
            if self.content is None:
                raise ValueError("Tool messages require string content.")
        if self.role in {"system", "user"} and self.content is None:
            raise ValueError(f"{self.role} messages require string content.")
        if self.role == "assistant" and self.content is None and not self.tool_calls:
            raise ValueError("Assistant messages require content or tool_calls.")


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def is_known(self) -> bool:
        return (
            self.input_tokens is not None
            or self.output_tokens is not None
            or self.total_tokens is not None
        )

    def to_metadata(self) -> dict[str, Any]:
        if not self.is_known:
            return {"status": "unknown"}
        return {
            "status": "known",
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def unknown(cls) -> Usage:
        return cls(input_tokens=None, output_tokens=None, total_tokens=None)


@dataclass(frozen=True)
class ProviderCapabilities:
    supports_tools: bool = True
    supports_parallel_tool_calls: bool = False
    supports_json_mode: bool = False


@dataclass(frozen=True)
class ProviderRequest:
    messages: tuple[Message, ...]
    model: str
    tools: tuple[ToolDefinition, ...] = ()
    timeout_seconds: float | None = None
    max_output_tokens: int | None = None
    parallel_tool_calls: bool = False
    require_json: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("ProviderRequest.messages must not be empty.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("ProviderRequest.model must be a non-empty string.")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("ProviderRequest.timeout_seconds must be positive.")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError("ProviderRequest.max_output_tokens must be positive.")


@dataclass(frozen=True)
class ProviderResponse:
    provider: str
    model: str
    finish_reason: str
    request_id: str | None
    usage: Usage
    text: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    reported_cost_usd: float | None = None

    def __post_init__(self) -> None:
        has_text = self.text is not None
        has_calls = len(self.tool_calls) > 0
        if has_text == has_calls:
            raise ValueError(
                "ProviderResponse must contain either an unambiguous final answer "
                "or a non-empty set of tool_calls, not both or neither."
            )
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("ProviderResponse.provider must be a non-empty string.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("ProviderResponse.model must be a non-empty string.")
        if not isinstance(self.finish_reason, str) or not self.finish_reason.strip():
            raise ValueError("ProviderResponse.finish_reason must be a non-empty string.")
        if not isinstance(self.usage, Usage):
            raise ValueError("ProviderResponse.usage must be a Usage instance.")

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from typing import Any

from unified_llm import (
    LLMClient,
    Message,
    OfflineTestDoubleProvider,
    OpenRouterProvider,
    Provider,
    ProviderCapabilities,
    ProviderRequest,
    ProviderResponse,
    ToolCall,
    Usage,
)


@dataclass
class Reply:
    text: str | None = None
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)


class DemoProvider(OfflineTestDoubleProvider):
    """Backwards-compatible alias for the deterministic offline test double."""


class LegacyProviderAdapter:
    """Adapts a legacy ``respond(state) -> Reply`` test double to ``Provider``."""

    provider_name = "legacy-test-double"
    capabilities = ProviderCapabilities(
        supports_tools=True,
        supports_parallel_tool_calls=False,
        supports_json_mode=False,
    )

    def __init__(self, legacy_provider: Any, state_ref: Any) -> None:
        self._legacy = legacy_provider
        self._state_ref = state_ref
        self._counter = itertools.count(1)

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        call_num = next(self._counter)
        reply = self._legacy.respond(self._state_ref)
        if reply.text is not None:
            return ProviderResponse(
                provider=self.provider_name,
                model=request.model,
                finish_reason="stop",
                request_id=f"legacy-req-{call_num}",
                usage=Usage.unknown(),
                text=reply.text,
            )
        return ProviderResponse(
            provider=self.provider_name,
            model=request.model,
            finish_reason="tool_calls",
            request_id=f"legacy-req-{call_num}",
            usage=Usage.unknown(),
            tool_calls=(
                ToolCall(
                    id=f"legacy_call_{call_num}",
                    name=reply.tool or "",
                    arguments=reply.arguments if isinstance(reply.arguments, dict) else {},
                ),
            ),
        )


__all__ = [
    "DemoProvider",
    "LLMClient",
    "LegacyProviderAdapter",
    "Message",
    "OfflineTestDoubleProvider",
    "OpenRouterProvider",
    "Provider",
    "ProviderRequest",
    "ProviderResponse",
    "Reply",
    "ToolCall",
    "Usage",
]

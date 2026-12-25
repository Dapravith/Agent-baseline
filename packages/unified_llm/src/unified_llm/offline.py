from __future__ import annotations

import itertools

from unified_llm.base import validate_capabilities
from unified_llm.errors import ProviderMalformedResponseError
from unified_llm.types import (
    ProviderCapabilities,
    ProviderRequest,
    ProviderResponse,
    ToolCall,
    Usage,
)


class OfflineTestDoubleProvider:
    """Deterministic offline test double, not a real LLM.

    Requests ``search_docs`` once for the latest user question and then returns
    the latest tool result as the final answer.
    """

    provider_name = "offline-test-double"
    capabilities = ProviderCapabilities(
        supports_tools=True,
        supports_parallel_tool_calls=False,
        supports_json_mode=False,
    )

    def __init__(
        self,
        *,
        tool_name: str = "search_docs",
        model: str = "offline-test-double-v1",
    ) -> None:
        self.tool_name = tool_name
        self.default_model = model
        self._counter = itertools.count(1)

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        validate_capabilities(self, request)
        call_num = next(self._counter)
        request_id = f"offline-req-{call_num}"
        model = request.model or self.default_model

        last_user_idx = -1
        last_user_text = ""
        for idx, msg in enumerate(request.messages):
            if msg.role == "user" and msg.content is not None:
                last_user_idx = idx
                last_user_text = msg.content

        if last_user_idx == -1:
            raise ProviderMalformedResponseError(
                "Offline test double requires at least one user message.",
                provider=self.provider_name,
                request_id=request_id,
            )

        tool_after_user = [
            msg
            for msg in request.messages[last_user_idx + 1 :]
            if msg.role == "tool" and msg.content is not None
        ]

        if not tool_after_user:
            return ProviderResponse(
                provider=self.provider_name,
                model=model,
                finish_reason="tool_calls",
                request_id=request_id,
                usage=Usage.unknown(),
                tool_calls=(
                    ToolCall(
                        id=f"call_offline_{call_num}",
                        name=self.tool_name,
                        arguments={"query": last_user_text},
                    ),
                ),
            )

        return ProviderResponse(
            provider=self.provider_name,
            model=model,
            finish_reason="stop",
            request_id=request_id,
            usage=Usage.unknown(),
            text=tool_after_user[-1].content,
        )

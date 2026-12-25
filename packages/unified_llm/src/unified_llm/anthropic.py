from __future__ import annotations

import json
import os
from typing import Any

from unified_llm.base import validate_capabilities
from unified_llm.errors import (
    ProviderAuthError,
    ProviderConfigError,
    ProviderMalformedResponseError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from unified_llm.http import HTTPResponse, Transport, make_urllib_transport
from unified_llm.types import (
    Message,
    ProviderCapabilities,
    ProviderRequest,
    ProviderResponse,
    ToolCall,
    ToolDefinition,
    Usage,
)

ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_API_VERSION = "2023-06-01"


def _serialize_messages(messages: tuple[Message, ...]) -> tuple[str | None, list[dict[str, Any]]]:
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue
        if msg.role == "user":
            out.append({"role": "user", "content": msg.content or ""})
            continue
        if msg.role == "assistant":
            if msg.tool_calls:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for call in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments,
                        }
                    )
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": "assistant", "content": msg.content or ""})
            continue
        if msg.role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id,
                            "content": msg.content or "",
                        }
                    ],
                }
            )
    system_text = "\n\n".join(system_parts) if system_parts else None
    return system_text, out


def _serialize_tool(tool: ToolDefinition) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters,
    }


def _parse_usage(raw_usage: Any) -> Usage:
    if not isinstance(raw_usage, dict):
        return Usage.unknown()
    in_tok = raw_usage.get("input_tokens")
    out_tok = raw_usage.get("output_tokens")
    if not isinstance(in_tok, int) and not isinstance(out_tok, int):
        return Usage.unknown()
    total = (in_tok or 0) + (out_tok or 0) if isinstance(in_tok, int) and isinstance(out_tok, int) else None
    return Usage(
        input_tokens=in_tok if isinstance(in_tok, int) else None,
        output_tokens=out_tok if isinstance(out_tok, int) else None,
        total_tokens=total,
    )


class AnthropicProvider:
    """Native Anthropic Messages API adapter implementing the unified_llm contract."""

    provider_name = "anthropic"
    capabilities = ProviderCapabilities(
        supports_tools=True,
        supports_parallel_tool_calls=True,
        supports_json_mode=False,
    )

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = ANTHROPIC_MESSAGES_URL,
        anthropic_version: str = ANTHROPIC_API_VERSION,
        default_max_tokens: int = 1024,
        default_timeout_seconds: float = 15.0,
        transport: Transport | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ProviderConfigError(
                "Missing Anthropic API key. Set ANTHROPIC_API_KEY or pass api_key explicitly.",
                provider=self.provider_name,
            )
        if model is not None and not model.strip():
            raise ProviderConfigError(
                "Configured Anthropic model must not be empty.",
                provider=self.provider_name,
            )
        if default_timeout_seconds <= 0 or default_max_tokens <= 0:
            raise ProviderConfigError(
                "default_timeout_seconds and default_max_tokens must be positive.",
                provider=self.provider_name,
            )
        self._api_key = resolved_key.strip()
        self.default_model = model.strip() if model else None
        self.base_url = base_url
        self.anthropic_version = anthropic_version
        self.default_max_tokens = default_max_tokens
        self.default_timeout_seconds = default_timeout_seconds
        self._transport = transport or make_urllib_transport(self.provider_name)

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        validate_capabilities(self, request)
        model = request.model or self.default_model
        if not model:
            raise ProviderConfigError(
                "An explicit model must be configured for Anthropic requests.",
                provider=self.provider_name,
            )

        system_text, serialized_msgs = _serialize_messages(request.messages)
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": request.max_output_tokens or self.default_max_tokens,
            "messages": serialized_msgs,
        }
        if system_text:
            payload["system"] = system_text
        if request.tools:
            payload["tools"] = [_serialize_tool(t) for t in request.tools]
            payload["tool_choice"] = {
                "type": "auto",
                "disable_parallel_tool_use": not request.parallel_tool_calls,
            }

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": self.anthropic_version,
            "Content-Type": "application/json",
        }
        timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self.default_timeout_seconds
        )
        http_resp = self._transport(self.base_url, headers, payload, timeout)
        return self._parse_response(http_resp, requested_model=model)

    def _parse_response(
        self,
        http_resp: HTTPResponse,
        *,
        requested_model: str,
    ) -> ProviderResponse:
        request_id = http_resp.headers.get("request-id") or http_resp.headers.get("x-request-id")

        if http_resp.status_code in (401, 403):
            raise ProviderAuthError(
                f"Anthropic authentication failed (HTTP {http_resp.status_code}).",
                status_code=http_resp.status_code,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code == 429:
            retry_after_raw = http_resp.headers.get("retry-after")
            retry_after: float | None = None
            if retry_after_raw is not None:
                try:
                    retry_after = float(retry_after_raw)
                except ValueError:
                    retry_after = None
            raise ProviderRateLimitError(
                "Anthropic rate limit exceeded (HTTP 429).",
                retry_after_seconds=retry_after,
                status_code=429,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code >= 500 or http_resp.status_code == 408:
            raise ProviderTransientError(
                f"Anthropic transient failure (HTTP {http_resp.status_code}).",
                status_code=http_resp.status_code,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code != 200:
            raise ProviderMalformedResponseError(
                f"Unexpected Anthropic HTTP status {http_resp.status_code}.",
                provider=self.provider_name,
                request_id=request_id,
            )

        try:
            data = json.loads(http_resp.body)
        except json.JSONDecodeError as exc:
            raise ProviderMalformedResponseError(
                "Anthropic returned invalid JSON.",
                provider=self.provider_name,
                request_id=request_id,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderMalformedResponseError(
                "Anthropic response body must be a JSON object.",
                provider=self.provider_name,
                request_id=request_id,
            )

        body_id = data.get("id")
        resolved_request_id = body_id if isinstance(body_id, str) and body_id else request_id
        resolved_model = data.get("model")
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            resolved_model = requested_model
        finish_reason = data.get("stop_reason")
        if not isinstance(finish_reason, str) or not finish_reason.strip():
            finish_reason = "stop"

        blocks = data.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise ProviderMalformedResponseError(
                "Anthropic response missing non-empty content blocks.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )

        text_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for block in blocks:
            if not isinstance(block, dict):
                raise ProviderMalformedResponseError(
                    "Anthropic content block must be an object.",
                    provider=self.provider_name,
                    request_id=resolved_request_id,
                )
            btype = block.get("type")
            if btype == "text":
                txt = block.get("text")
                if isinstance(txt, str) and txt.strip():
                    text_parts.append(txt)
            elif btype == "tool_use":
                call_id = block.get("id")
                name = block.get("name")
                args = block.get("input")
                if (
                    not isinstance(call_id, str)
                    or not call_id.strip()
                    or not isinstance(name, str)
                    or not name.strip()
                    or not isinstance(args, dict)
                ):
                    raise ProviderMalformedResponseError(
                        "Anthropic tool_use block missing valid id, name, or input dict.",
                        provider=self.provider_name,
                        request_id=resolved_request_id,
                    )
                parsed_calls.append(ToolCall(id=call_id, name=name, arguments=args))

        usage = _parse_usage(data.get("usage"))
        if parsed_calls and text_parts:
            raise ProviderMalformedResponseError(
                "Ambiguous Anthropic response: contained both text and tool_use blocks.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )
        if parsed_calls:
            return ProviderResponse(
                provider=self.provider_name,
                model=resolved_model,
                finish_reason=finish_reason,
                request_id=resolved_request_id,
                usage=usage,
                tool_calls=tuple(parsed_calls),
            )
        if not text_parts:
            raise ProviderMalformedResponseError(
                "Anthropic response contained neither text nor tool_use blocks.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )
        return ProviderResponse(
            provider=self.provider_name,
            model=resolved_model,
            finish_reason=finish_reason,
            request_id=resolved_request_id,
            usage=usage,
            text="\n".join(text_parts),
        )

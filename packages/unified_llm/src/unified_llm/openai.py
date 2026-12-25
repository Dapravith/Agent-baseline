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

OPENAI_CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"


def _serialize_message(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    if message.role == "assistant" and message.tool_calls:
        return {
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ],
        }
    return {"role": message.role, "content": message.content}


def _serialize_tool(tool: ToolDefinition) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _parse_usage(raw_usage: Any) -> Usage:
    if not isinstance(raw_usage, dict):
        return Usage.unknown()
    prompt_tokens = raw_usage.get("prompt_tokens")
    completion_tokens = raw_usage.get("completion_tokens")
    total_tokens = raw_usage.get("total_tokens")
    if not any(isinstance(v, int) for v in (prompt_tokens, completion_tokens, total_tokens)):
        return Usage.unknown()
    return Usage(
        input_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
        output_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
        total_tokens=total_tokens if isinstance(total_tokens, int) else None,
    )


class OpenAIProvider:
    """Native OpenAI Chat Completions adapter (also supports OpenAI-compatible base URLs)."""

    provider_name = "openai"
    capabilities = ProviderCapabilities(
        supports_tools=True,
        supports_parallel_tool_calls=True,
        supports_json_mode=True,
    )

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = OPENAI_CHAT_COMPLETIONS_URL,
        organization: str | None = None,
        default_timeout_seconds: float = 15.0,
        transport: Transport | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ProviderConfigError(
                "Missing OpenAI API key. Set OPENAI_API_KEY or pass api_key explicitly.",
                provider=self.provider_name,
            )
        if model is not None and not model.strip():
            raise ProviderConfigError(
                "Configured OpenAI model must not be empty.",
                provider=self.provider_name,
            )
        if default_timeout_seconds <= 0:
            raise ProviderConfigError(
                "default_timeout_seconds must be positive.",
                provider=self.provider_name,
            )
        self._api_key = resolved_key.strip()
        self.default_model = model.strip() if model else None
        self.base_url = base_url
        self.organization = organization
        self.default_timeout_seconds = default_timeout_seconds
        self._transport = transport or make_urllib_transport(self.provider_name)

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        validate_capabilities(self, request)
        model = request.model or self.default_model
        if not model:
            raise ProviderConfigError(
                "An explicit model must be configured for OpenAI requests.",
                provider=self.provider_name,
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": [_serialize_message(m) for m in request.messages],
        }
        if request.tools:
            payload["tools"] = [_serialize_tool(t) for t in request.tools]
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = request.parallel_tool_calls
        if request.max_output_tokens is not None:
            payload["max_tokens"] = request.max_output_tokens
        if request.require_json:
            payload["response_format"] = {"type": "json_object"}

        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self.organization:
            headers["OpenAI-Organization"] = self.organization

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
        request_id = http_resp.headers.get("x-request-id")

        if http_resp.status_code in (401, 403):
            raise ProviderAuthError(
                f"OpenAI authentication failed (HTTP {http_resp.status_code}).",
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
                "OpenAI rate limit exceeded (HTTP 429).",
                retry_after_seconds=retry_after,
                status_code=429,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code >= 500 or http_resp.status_code == 408:
            raise ProviderTransientError(
                f"OpenAI transient failure (HTTP {http_resp.status_code}).",
                status_code=http_resp.status_code,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code != 200:
            raise ProviderMalformedResponseError(
                f"Unexpected OpenAI HTTP status {http_resp.status_code}.",
                provider=self.provider_name,
                request_id=request_id,
            )

        try:
            data = json.loads(http_resp.body)
        except json.JSONDecodeError as exc:
            raise ProviderMalformedResponseError(
                "OpenAI returned invalid JSON.",
                provider=self.provider_name,
                request_id=request_id,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderMalformedResponseError(
                "OpenAI response body must be a JSON object.",
                provider=self.provider_name,
                request_id=request_id,
            )

        body_id = data.get("id")
        resolved_request_id = body_id if isinstance(body_id, str) and body_id else request_id
        resolved_model = data.get("model")
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            resolved_model = requested_model

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderMalformedResponseError(
                "OpenAI response missing non-empty choices list.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message")
        if not isinstance(finish_reason, str) or not isinstance(message, dict):
            raise ProviderMalformedResponseError(
                "OpenAI choice missing finish_reason or message.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )

        usage = _parse_usage(data.get("usage"))
        raw_tool_calls = message.get("tool_calls")
        raw_content = message.get("content")

        parsed_calls: list[ToolCall] = []
        if raw_tool_calls is not None:
            if not isinstance(raw_tool_calls, list):
                raise ProviderMalformedResponseError(
                    "OpenAI message.tool_calls must be a list.",
                    provider=self.provider_name,
                    request_id=resolved_request_id,
                )
            for item in raw_tool_calls:
                if not isinstance(item, dict):
                    raise ProviderMalformedResponseError(
                        "Tool call entry must be an object.",
                        provider=self.provider_name,
                        request_id=resolved_request_id,
                    )
                call_id = item.get("id")
                fn = item.get("function")
                if not isinstance(call_id, str) or not isinstance(fn, dict):
                    raise ProviderMalformedResponseError(
                        "Tool call missing valid id or function.",
                        provider=self.provider_name,
                        request_id=resolved_request_id,
                    )
                fn_name = fn.get("name")
                raw_args = fn.get("arguments")
                if not isinstance(fn_name, str) or not fn_name.strip():
                    raise ProviderMalformedResponseError(
                        "Tool call missing function name.",
                        provider=self.provider_name,
                        request_id=resolved_request_id,
                    )
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError as exc:
                        raise ProviderMalformedResponseError(
                            "Tool call arguments must be valid JSON.",
                            provider=self.provider_name,
                            request_id=resolved_request_id,
                        ) from exc
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    raise ProviderMalformedResponseError(
                        "Tool call arguments must be a JSON string or object.",
                        provider=self.provider_name,
                        request_id=resolved_request_id,
                    )
                if not isinstance(parsed_args, dict):
                    raise ProviderMalformedResponseError(
                        "Tool call arguments must decode to an object.",
                        provider=self.provider_name,
                        request_id=resolved_request_id,
                    )
                parsed_calls.append(ToolCall(id=call_id, name=fn_name, arguments=parsed_args))

        has_text = isinstance(raw_content, str) and bool(raw_content.strip())
        if parsed_calls and has_text:
            raise ProviderMalformedResponseError(
                "Ambiguous OpenAI response: contained both text and tool_calls.",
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
        if not has_text:
            raise ProviderMalformedResponseError(
                "OpenAI response contained neither final answer text nor tool_calls.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )
        return ProviderResponse(
            provider=self.provider_name,
            model=resolved_model,
            finish_reason=finish_reason,
            request_id=resolved_request_id,
            usage=usage,
            text=raw_content,
        )

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import socket
from typing import Any, Callable
from urllib import error as urllib_error
from urllib import request as urllib_request

from unified_llm.base import validate_capabilities
from unified_llm.errors import (
    ProviderAuthError,
    ProviderConfigError,
    ProviderMalformedResponseError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderTransientError,
)
from unified_llm.types import (
    Message,
    ProviderCapabilities,
    ProviderRequest,
    ProviderResponse,
    ToolCall,
    ToolDefinition,
    Usage,
)

OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass(frozen=True)
class HTTPResponse:
    status_code: int
    headers: dict[str, str]
    body: str


Transport = Callable[[str, dict[str, str], dict[str, Any], float], HTTPResponse]


def _urllib_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
) -> HTTPResponse:
    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib_request.urlopen(req, timeout=timeout_seconds) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return HTTPResponse(
                status_code=resp.status,
                headers=resp_headers,
                body=resp.read().decode("utf-8", errors="replace"),
            )
    except urllib_error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return HTTPResponse(status_code=exc.code, headers=resp_headers, body=body)
    except (TimeoutError, socket.timeout) as exc:
        raise ProviderTimeoutError(
            "OpenRouter request timed out.", provider="openrouter"
        ) from exc
    except urllib_error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise ProviderTimeoutError(
                "OpenRouter request timed out.", provider="openrouter"
            ) from exc
        raise ProviderTransientError(
            "Network error communicating with OpenRouter.", provider="openrouter"
        ) from exc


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


class OpenRouterProvider:
    """OpenRouter Chat Completions adapter implementing the unified_llm contract.

    Wire format verified against OpenRouter Chat Completions API documentation
    (POST /api/v1/chat/completions, OpenAI-compatible tool calling schema).
    """

    provider_name = "openrouter"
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
        base_url: str = OPENROUTER_CHAT_COMPLETIONS_URL,
        http_referer: str | None = None,
        app_title: str | None = None,
        default_timeout_seconds: float = 15.0,
        transport: Transport | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ProviderConfigError(
                "Missing OpenRouter API key. Set OPENROUTER_API_KEY or pass api_key explicitly.",
                provider=self.provider_name,
            )
        if model is not None and not model.strip():
            raise ProviderConfigError(
                "Configured OpenRouter model must not be empty.",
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
        self.http_referer = http_referer
        self.app_title = app_title
        self.default_timeout_seconds = default_timeout_seconds
        self._transport = transport or _urllib_transport

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        validate_capabilities(self, request)
        model = request.model or self.default_model
        if not model:
            raise ProviderConfigError(
                "An explicit model must be configured for OpenRouter requests.",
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
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.app_title:
            headers["X-Title"] = self.app_title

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
                f"OpenRouter authentication failed (HTTP {http_resp.status_code}).",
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
                "OpenRouter rate limit exceeded (HTTP 429).",
                retry_after_seconds=retry_after,
                status_code=429,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code >= 500 or http_resp.status_code == 408:
            raise ProviderTransientError(
                f"OpenRouter transient failure (HTTP {http_resp.status_code}).",
                status_code=http_resp.status_code,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code != 200:
            raise ProviderMalformedResponseError(
                f"Unexpected OpenRouter HTTP status {http_resp.status_code}.",
                provider=self.provider_name,
                request_id=request_id,
            )

        try:
            data = json.loads(http_resp.body)
        except json.JSONDecodeError as exc:
            raise ProviderMalformedResponseError(
                "OpenRouter returned invalid JSON.",
                provider=self.provider_name,
                request_id=request_id,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderMalformedResponseError(
                "OpenRouter response body must be a JSON object.",
                provider=self.provider_name,
                request_id=request_id,
            )

        body_request_id = data.get("id")
        resolved_request_id = (
            body_request_id if isinstance(body_request_id, str) and body_request_id else request_id
        )
        resolved_model = data.get("model")
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            resolved_model = requested_model

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderMalformedResponseError(
                "OpenRouter response missing non-empty choices list.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )

        choice = choices[0]
        if not isinstance(choice, dict):
            raise ProviderMalformedResponseError(
                "OpenRouter choice entry must be an object.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )

        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason.strip():
            raise ProviderMalformedResponseError(
                "OpenRouter choice missing finish_reason.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )

        message = choice.get("message")
        if not isinstance(message, dict):
            raise ProviderMalformedResponseError(
                "OpenRouter choice missing message object.",
                provider=self.provider_name,
                request_id=resolved_request_id,
            )

        usage = _parse_usage(data.get("usage"))
        raw_cost = data.get("usage", {}).get("cost") if isinstance(data.get("usage"), dict) else None
        reported_cost = float(raw_cost) if isinstance(raw_cost, (int, float)) else None

        raw_tool_calls = message.get("tool_calls")
        raw_content = message.get("content")

        parsed_calls: list[ToolCall] = []
        if raw_tool_calls is not None:
            if not isinstance(raw_tool_calls, list):
                raise ProviderMalformedResponseError(
                    "OpenRouter message.tool_calls must be a list.",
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
                if not isinstance(call_id, str) or not call_id.strip() or not isinstance(fn, dict):
                    raise ProviderMalformedResponseError(
                        "Tool call missing valid id or function object.",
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
                        "Tool call arguments JSON must decode to an object.",
                        provider=self.provider_name,
                        request_id=resolved_request_id,
                    )
                parsed_calls.append(ToolCall(id=call_id, name=fn_name, arguments=parsed_args))

        has_nonempty_text = isinstance(raw_content, str) and bool(raw_content.strip())
        if parsed_calls and has_nonempty_text:
            raise ProviderMalformedResponseError(
                "Ambiguous OpenRouter response: contained both text and tool_calls.",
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
                reported_cost_usd=reported_cost,
            )

        if not isinstance(raw_content, str) or not raw_content.strip():
            raise ProviderMalformedResponseError(
                "OpenRouter response contained neither final answer text nor tool_calls.",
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
            reported_cost_usd=reported_cost,
        )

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

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def _serialize_messages(
    messages: tuple[Message, ...],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue
        if msg.role == "user":
            contents.append({"role": "user", "parts": [{"text": msg.content or ""}]})
            continue
        if msg.role == "assistant":
            parts: list[dict[str, Any]] = []
            if msg.content:
                parts.append({"text": msg.content})
            for call in msg.tool_calls:
                parts.append({"functionCall": {"name": call.name, "args": call.arguments}})
            contents.append({"role": "model", "parts": parts})
            continue
        if msg.role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": msg.name or "tool",
                                "response": {
                                    "tool_call_id": msg.tool_call_id,
                                    "content": msg.content or "",
                                },
                            }
                        }
                    ],
                }
            )
    system_instruction = (
        {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None
    )
    return system_instruction, contents


def _serialize_tool(tool: ToolDefinition) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    }


def _parse_usage(raw_usage: Any) -> Usage:
    if not isinstance(raw_usage, dict):
        return Usage.unknown()
    in_tok = raw_usage.get("promptTokenCount")
    out_tok = raw_usage.get("candidatesTokenCount")
    tot_tok = raw_usage.get("totalTokenCount")
    if not any(isinstance(v, int) for v in (in_tok, out_tok, tot_tok)):
        return Usage.unknown()
    return Usage(
        input_tokens=in_tok if isinstance(in_tok, int) else None,
        output_tokens=out_tok if isinstance(out_tok, int) else None,
        total_tokens=tot_tok if isinstance(tot_tok, int) else None,
    )


class GeminiProvider:
    """Native Google Gemini REST API adapter implementing the unified_llm contract."""

    provider_name = "gemini"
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
        base_url: str = GEMINI_API_BASE_URL,
        default_timeout_seconds: float = 15.0,
        transport: Transport | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ProviderConfigError(
                "Missing Gemini API key. Set GEMINI_API_KEY or pass api_key explicitly.",
                provider=self.provider_name,
            )
        if model is not None and not model.strip():
            raise ProviderConfigError(
                "Configured Gemini model must not be empty.",
                provider=self.provider_name,
            )
        if default_timeout_seconds <= 0:
            raise ProviderConfigError(
                "default_timeout_seconds must be positive.",
                provider=self.provider_name,
            )
        self._api_key = resolved_key.strip()
        self.default_model = model.strip() if model else None
        self.base_url = base_url.rstrip("/")
        self.default_timeout_seconds = default_timeout_seconds
        self._transport = transport or make_urllib_transport(self.provider_name)

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        validate_capabilities(self, request)
        model = request.model or self.default_model
        if not model:
            raise ProviderConfigError(
                "An explicit model must be configured for Gemini requests.",
                provider=self.provider_name,
            )

        system_instruction, contents = _serialize_messages(request.messages)
        payload: dict[str, Any] = {"contents": contents}
        if system_instruction:
            payload["systemInstruction"] = system_instruction
        if request.tools:
            payload["tools"] = [{"functionDeclarations": [_serialize_tool(t) for t in request.tools]}]

        gen_config: dict[str, Any] = {}
        if request.max_output_tokens is not None:
            gen_config["maxOutputTokens"] = request.max_output_tokens
        if request.require_json:
            gen_config["responseMimeType"] = "application/json"
        if gen_config:
            payload["generationConfig"] = gen_config

        url = f"{self.base_url}/{model}:generateContent"
        # Pass API key via header instead of query string to prevent accidental URL logging.
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self.default_timeout_seconds
        )
        http_resp = self._transport(url, headers, payload, timeout)
        return self._parse_response(http_resp, requested_model=model)

    def _parse_response(
        self,
        http_resp: HTTPResponse,
        *,
        requested_model: str,
    ) -> ProviderResponse:
        request_id = http_resp.headers.get("x-request-id") or http_resp.headers.get("x-goog-request-id")

        if http_resp.status_code in (401, 403):
            raise ProviderAuthError(
                f"Gemini authentication failed (HTTP {http_resp.status_code}).",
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
                "Gemini rate limit exceeded (HTTP 429).",
                retry_after_seconds=retry_after,
                status_code=429,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code >= 500 or http_resp.status_code == 408:
            raise ProviderTransientError(
                f"Gemini transient failure (HTTP {http_resp.status_code}).",
                status_code=http_resp.status_code,
                provider=self.provider_name,
                request_id=request_id,
            )
        if http_resp.status_code != 200:
            raise ProviderMalformedResponseError(
                f"Unexpected Gemini HTTP status {http_resp.status_code}.",
                provider=self.provider_name,
                request_id=request_id,
            )

        try:
            data = json.loads(http_resp.body)
        except json.JSONDecodeError as exc:
            raise ProviderMalformedResponseError(
                "Gemini returned invalid JSON.",
                provider=self.provider_name,
                request_id=request_id,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderMalformedResponseError(
                "Gemini response body must be a JSON object.",
                provider=self.provider_name,
                request_id=request_id,
            )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            raise ProviderMalformedResponseError(
                "Gemini response missing non-empty candidates list.",
                provider=self.provider_name,
                request_id=request_id,
            )

        cand = candidates[0]
        finish_reason = cand.get("finishReason")
        if not isinstance(finish_reason, str) or not finish_reason.strip():
            finish_reason = "STOP"
        content = cand.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list) or not parts:
            raise ProviderMalformedResponseError(
                "Gemini candidate missing content parts.",
                provider=self.provider_name,
                request_id=request_id,
            )

        text_parts: list[str] = []
        parsed_calls: list[ToolCall] = []
        for idx, part in enumerate(parts, start=1):
            if not isinstance(part, dict):
                continue
            if isinstance(part.get("text"), str) and part["text"].strip():
                text_parts.append(part["text"])
            if "functionCall" in part:
                fc = part["functionCall"]
                if not isinstance(fc, dict):
                    raise ProviderMalformedResponseError(
                        "Gemini functionCall must be an object.",
                        provider=self.provider_name,
                        request_id=request_id,
                    )
                fn_name = fc.get("name")
                fn_args = fc.get("args", {})
                if not isinstance(fn_name, str) or not fn_name.strip() or not isinstance(fn_args, dict):
                    raise ProviderMalformedResponseError(
                        "Gemini functionCall missing valid name or args object.",
                        provider=self.provider_name,
                        request_id=request_id,
                    )
                call_id = fc.get("id") if isinstance(fc.get("id"), str) and fc.get("id") else f"call_gemini_{idx}"
                parsed_calls.append(ToolCall(id=call_id, name=fn_name, arguments=fn_args))

        usage = _parse_usage(data.get("usageMetadata"))
        resolved_model = data.get("modelVersion")
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            resolved_model = requested_model
        resp_id = data.get("responseId")
        resolved_request_id = resp_id if isinstance(resp_id, str) and resp_id else request_id

        if parsed_calls and text_parts:
            raise ProviderMalformedResponseError(
                "Ambiguous Gemini response: contained both text and functionCall parts.",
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
                "Gemini response contained neither text nor functionCall parts.",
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

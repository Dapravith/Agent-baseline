from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "packages" / "unified_llm"
PKG_SRC = PKG_DIR / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from unified_llm import (
    ANTHROPIC_MESSAGES_URL,
    AnthropicProvider,
    GEMINI_API_BASE_URL,
    GeminiProvider,
    HTTPResponse,
    LLMClient,
    Message,
    OPENAI_CHAT_COMPLETIONS_URL,
    OPENROUTER_CHAT_COMPLETIONS_URL,
    OfflineTestDoubleProvider,
    OpenAIProvider,
    OpenRouterProvider,
    ProviderAuthError,
    ProviderCapabilities,
    ProviderCapabilityError,
    ProviderConfigError,
    ProviderMalformedResponseError,
    ProviderRateLimitError,
    ProviderRequest,
    ProviderResponse,
    ProviderTransientError,
    ToolCall,
    ToolDefinition,
    ToolResult,
    Usage,
    default_registry,
    redact_secrets,
)


class UnifiedLLMContractTests(unittest.TestCase):
    def test_provider_response_requires_unambiguous_answer_or_calls(self) -> None:
        call = ToolCall(id="c1", name="search_docs", arguments={"query": "agent"})
        with self.assertRaises(ValueError):
            ProviderResponse(
                provider="test",
                model="m",
                finish_reason="stop",
                request_id="r1",
                usage=Usage.unknown(),
                text="hello",
                tool_calls=(call,),
            )
        with self.assertRaises(ValueError):
            ProviderResponse(
                provider="test",
                model="m",
                finish_reason="stop",
                request_id="r1",
                usage=Usage.unknown(),
            )

    def test_unknown_usage_reports_unknown(self) -> None:
        usage = Usage.unknown()
        self.assertFalse(usage.is_known)
        self.assertEqual({"status": "unknown"}, usage.to_metadata())

    def test_tool_result_and_message_validation(self) -> None:
        result = ToolResult(tool_call_id="c1", name="search_docs", content="[notes/agent] ok")
        self.assertEqual("c1", result.tool_call_id)
        with self.assertRaises(ValueError):
            Message(role="tool", content="missing id")

    def test_offline_test_double_requests_tool_once_then_returns_result(self) -> None:
        provider = OfflineTestDoubleProvider()
        req1 = ProviderRequest(
            model="offline-test-double-v1",
            messages=(
                Message(role="system", content="sys"),
                Message(role="user", content="What is an agent?"),
            ),
        )
        resp1 = provider.complete(req1)
        self.assertEqual(1, len(resp1.tool_calls))
        self.assertEqual("search_docs", resp1.tool_calls[0].name)
        self.assertFalse(resp1.usage.is_known)

        req2 = ProviderRequest(
            model="offline-test-double-v1",
            messages=(
                *req1.messages,
                Message(role="assistant", tool_calls=resp1.tool_calls),
                Message(
                    role="tool",
                    tool_call_id=resp1.tool_calls[0].id,
                    name="search_docs",
                    content="[notes/agent] An agent uses tools.",
                ),
            ),
        )
        resp2 = provider.complete(req2)
        self.assertEqual("[notes/agent] An agent uses tools.", resp2.text)
        self.assertEqual("stop", resp2.finish_reason)

    def test_openrouter_missing_credentials_fails_clearly(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ProviderConfigError):
                OpenRouterProvider(model="openai/gpt-4o-mini")

    def test_openrouter_wire_format_tool_call_and_followup(self) -> None:
        captured: list[dict] = []

        def fake_transport(url, headers, payload, timeout):
            captured.append(
                {"url": url, "headers": headers, "payload": payload, "timeout": timeout}
            )
            if len(captured) == 1:
                return HTTPResponse(
                    status_code=200,
                    headers={"x-request-id": "hdr-req-1"},
                    body=json.dumps(
                        {
                            "id": "gen-1001",
                            "model": "openai/gpt-4o-mini",
                            "choices": [
                                {
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_abc123",
                                                "type": "function",
                                                "function": {
                                                    "name": "search_docs",
                                                    "arguments": json.dumps({"query": "agent"}),
                                                },
                                            }
                                        ],
                                    },
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 40,
                                "completion_tokens": 12,
                                "total_tokens": 52,
                            },
                        }
                    ),
                )
            return HTTPResponse(
                status_code=200,
                headers={"x-request-id": "hdr-req-2"},
                body=json.dumps(
                    {
                        "id": "gen-1002",
                        "model": "openai/gpt-4o-mini",
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "[notes/agent] An agent uses tools.",
                                },
                            }
                        ],
                    }
                ),
            )

        provider = OpenRouterProvider(
            api_key="sk-or-fake-test-key",
            model="openai/gpt-4o-mini",
            transport=fake_transport,
        )
        tool_def = ToolDefinition(
            name="search_docs",
            description="Search approved notes.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        req1 = ProviderRequest(
            model="openai/gpt-4o-mini",
            messages=(
                Message(role="system", content="Be grounded."),
                Message(role="user", content="What is an agent?"),
            ),
            tools=(tool_def,),
            timeout_seconds=4.5,
            max_output_tokens=200,
            parallel_tool_calls=False,
        )
        resp1 = provider.complete(req1)
        self.assertEqual(OPENROUTER_CHAT_COMPLETIONS_URL, captured[0]["url"])
        self.assertEqual("Bearer sk-or-fake-test-key", captured[0]["headers"]["Authorization"])
        self.assertEqual("openai/gpt-4o-mini", captured[0]["payload"]["model"])
        self.assertFalse(captured[0]["payload"]["parallel_tool_calls"])
        self.assertEqual(200, captured[0]["payload"]["max_tokens"])
        self.assertEqual(4.5, captured[0]["timeout"])
        self.assertEqual("gen-1001", resp1.request_id)
        self.assertEqual("tool_calls", resp1.finish_reason)
        self.assertEqual(52, resp1.usage.total_tokens)
        self.assertEqual("call_abc123", resp1.tool_calls[0].id)
        self.assertEqual({"query": "agent"}, resp1.tool_calls[0].arguments)

        req2 = ProviderRequest(
            model="openai/gpt-4o-mini",
            messages=(
                *req1.messages,
                Message(role="assistant", tool_calls=resp1.tool_calls),
                Message(
                    role="tool",
                    tool_call_id="call_abc123",
                    name="search_docs",
                    content="[notes/agent] An agent uses tools.",
                ),
            ),
            tools=(tool_def,),
        )
        resp2 = provider.complete(req2)
        sent_messages = captured[1]["payload"]["messages"]
        self.assertEqual("assistant", sent_messages[2]["role"])
        self.assertEqual("call_abc123", sent_messages[2]["tool_calls"][0]["id"])
        self.assertEqual("tool", sent_messages[3]["role"])
        self.assertEqual("call_abc123", sent_messages[3]["tool_call_id"])
        self.assertEqual("[notes/agent] An agent uses tools.", resp2.text)
        self.assertFalse(resp2.usage.is_known)

    def test_openrouter_error_mapping_and_malformed_json(self) -> None:
        def make_provider(status: int, body: str, headers: dict | None = None):
            return OpenRouterProvider(
                api_key="sk-or-fake-key-12345",
                model="openai/gpt-4o-mini",
                transport=lambda u, h, p, t: HTTPResponse(status, headers or {}, body),
            )

        req = ProviderRequest(
            model="openai/gpt-4o-mini",
            messages=(Message(role="user", content="hi"),),
        )
        with self.assertRaises(ProviderAuthError):
            make_provider(401, "{}").complete(req)
        with self.assertRaises(ProviderRateLimitError) as rl:
            make_provider(429, "{}", {"retry-after": "1.5"}).complete(req)
        self.assertEqual(1.5, rl.exception.retry_after_seconds)
        self.assertTrue(rl.exception.retryable)
        with self.assertRaises(ProviderTransientError):
            make_provider(503, "{}").complete(req)
        with self.assertRaises(ProviderMalformedResponseError):
            make_provider(200, "not-json").complete(req)

    def test_cross_provider_fallback_disabled_by_default(self) -> None:
        p1 = OfflineTestDoubleProvider()
        p2 = OfflineTestDoubleProvider()
        with self.assertRaises(ProviderConfigError):
            LLMClient(p1, fallback_provider=p2)

    def test_unsupported_capability_rejected_before_sending_data(self) -> None:
        called = False

        class TextOnlyProvider:
            provider_name = "text-only"
            capabilities = ProviderCapabilities(
                supports_tools=False,
                supports_parallel_tool_calls=False,
                supports_json_mode=False,
            )

            def complete(self, request: ProviderRequest) -> ProviderResponse:
                nonlocal called
                called = True
                raise AssertionError("Should not be called")

        client = LLMClient(TextOnlyProvider())
        req = ProviderRequest(
            model="m1",
            messages=(Message(role="user", content="hi"),),
            tools=(ToolDefinition("search_docs", "desc", {"type": "object"}),),
        )
        with self.assertRaises(ProviderCapabilityError):
            client.complete(req)
        self.assertFalse(called)

    def test_redact_secrets(self) -> None:
        raw = "Failed with Bearer sk-secret1234567890 and api_key=topsecretvalue"
        redacted = redact_secrets(raw)
        self.assertNotIn("sk-secret1234567890", redacted)
        self.assertNotIn("topsecretvalue", redacted)

    def test_second_consumer_news_reviewer(self) -> None:
        script = ROOT / "examples" / "news_reviewer" / "review.py"
        proc = subprocess.run(
            [sys.executable, str(script), "Central bank updates QR payment rules"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(0, proc.returncode, msg=proc.stderr)
        self.assertIn("Needs verification before publishing:", proc.stdout)

    def test_isolated_package_installation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            venv_dir = Path(tmpdir) / "venv"
            subprocess.run(
                [sys.executable, "-m", "venv", str(venv_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
            venv_python = bin_dir / "python"
            venv_pip = bin_dir / "pip"
            install = subprocess.run(
                [
                    str(venv_pip),
                    "install",
                    "--no-build-isolation",
                    "--no-deps",
                    str(PKG_DIR),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(0, install.returncode, msg=install.stderr + install.stdout)

            # Run from clean temp dir so repo paths cannot leak into sys.path.
            check = subprocess.run(
                [
                    str(venv_python),
                    "-c",
                    (
                        "from unified_llm import LLMClient, Message, OfflineTestDoubleProvider, ProviderRequest; "
                        "p = OfflineTestDoubleProvider(); "
                        "r = LLMClient(p).complete(ProviderRequest(model='m', messages=(Message(role='user', content='hi'),))); "
                        "assert r.tool_calls[0].name == 'search_docs'"
                    ),
                ],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(0, check.returncode, msg=check.stderr + check.stdout)

    def test_openai_native_adapter_tool_call_followup_and_errors(self) -> None:
        captured: list[dict] = []

        def fake_transport(url, headers, payload, timeout):
            captured.append({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
            if len(captured) == 1:
                return HTTPResponse(
                    200,
                    {"x-request-id": "oa-req-1"},
                    json.dumps(
                        {
                            "id": "chatcmpl-1",
                            "model": "gpt-4o-mini",
                            "choices": [
                                {
                                    "finish_reason": "tool_calls",
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_oa_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "search_docs",
                                                    "arguments": json.dumps({"query": "agent"}),
                                                },
                                            }
                                        ],
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                        }
                    ),
                )
            return HTTPResponse(
                200,
                {"x-request-id": "oa-req-2"},
                json.dumps(
                    {
                        "id": "chatcmpl-2",
                        "model": "gpt-4o-mini",
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "[notes/agent] Ok."},
                            }
                        ],
                    }
                ),
            )

        provider = OpenAIProvider(api_key="sk-oa-test", model="gpt-4o-mini", transport=fake_transport)
        tool = ToolDefinition("search_docs", "Search notes", {"type": "object"})
        req1 = ProviderRequest(
            model="gpt-4o-mini",
            messages=(Message(role="user", content="What is an agent?"),),
            tools=(tool,),
        )
        r1 = provider.complete(req1)
        self.assertEqual(OPENAI_CHAT_COMPLETIONS_URL, captured[0]["url"])
        self.assertEqual("Bearer sk-oa-test", captured[0]["headers"]["Authorization"])
        self.assertEqual("call_oa_1", r1.tool_calls[0].id)
        self.assertEqual(40, r1.usage.total_tokens)

        r2 = provider.complete(
            ProviderRequest(
                model="gpt-4o-mini",
                messages=(
                    *req1.messages,
                    Message(role="assistant", tool_calls=r1.tool_calls),
                    Message(role="tool", tool_call_id="call_oa_1", name="search_docs", content="[notes/agent] Ok."),
                ),
                tools=(tool,),
            )
        )
        self.assertEqual("[notes/agent] Ok.", r2.text)
        self.assertFalse(r2.usage.is_known)

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ProviderConfigError):
                OpenAIProvider(model="gpt-4o-mini")

    def test_anthropic_native_adapter_system_tool_use_and_followup(self) -> None:
        captured: list[dict] = []

        def fake_transport(url, headers, payload, timeout):
            captured.append({"url": url, "headers": headers, "payload": payload})
            if len(captured) == 1:
                return HTTPResponse(
                    200,
                    {"request-id": "ant-req-1"},
                    json.dumps(
                        {
                            "id": "msg_ant_1",
                            "model": "claude-3-5-haiku-latest",
                            "stop_reason": "tool_use",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "toolu_01",
                                    "name": "search_docs",
                                    "input": {"query": "memory"},
                                }
                            ],
                            "usage": {"input_tokens": 50, "output_tokens": 20},
                        }
                    ),
                )
            return HTTPResponse(
                200,
                {"request-id": "ant-req-2"},
                json.dumps(
                    {
                        "id": "msg_ant_2",
                        "model": "claude-3-5-haiku-latest",
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "[notes/memory] Stored context."}],
                        "usage": {"input_tokens": 80, "output_tokens": 15},
                    }
                ),
            )

        provider = AnthropicProvider(
            api_key="sk-ant-test", model="claude-3-5-haiku-latest", transport=fake_transport
        )
        tool = ToolDefinition("search_docs", "Search notes", {"type": "object"})
        req1 = ProviderRequest(
            model="claude-3-5-haiku-latest",
            messages=(
                Message(role="system", content="Stay grounded."),
                Message(role="user", content="Explain memory"),
            ),
            tools=(tool,),
        )
        r1 = provider.complete(req1)
        self.assertEqual(ANTHROPIC_MESSAGES_URL, captured[0]["url"])
        self.assertEqual("sk-ant-test", captured[0]["headers"]["x-api-key"])
        self.assertEqual("Stay grounded.", captured[0]["payload"]["system"])
        self.assertEqual("toolu_01", r1.tool_calls[0].id)
        self.assertEqual(70, r1.usage.total_tokens)

        r2 = provider.complete(
            ProviderRequest(
                model="claude-3-5-haiku-latest",
                messages=(
                    *req1.messages,
                    Message(role="assistant", tool_calls=r1.tool_calls),
                    Message(role="tool", tool_call_id="toolu_01", name="search_docs", content="[notes/memory] Stored context."),
                ),
                tools=(tool,),
            )
        )
        self.assertEqual("tool_result", captured[1]["payload"]["messages"][-1]["content"][0]["type"])
        self.assertEqual("[notes/memory] Stored context.", r2.text)

    def test_gemini_native_adapter_system_function_call_and_registry(self) -> None:
        captured: list[dict] = []

        def fake_transport(url, headers, payload, timeout):
            captured.append({"url": url, "headers": headers, "payload": payload})
            if len(captured) == 1:
                return HTTPResponse(
                    200,
                    {"x-request-id": "gem-req-1"},
                    json.dumps(
                        {
                            "responseId": "resp_gem_1",
                            "modelVersion": "gemini-2.5-flash",
                            "candidates": [
                                {
                                    "finishReason": "STOP",
                                    "content": {
                                        "role": "model",
                                        "parts": [
                                            {
                                                "functionCall": {
                                                    "name": "search_docs",
                                                    "args": {"query": "evals"},
                                                }
                                            }
                                        ],
                                    },
                                }
                            ],
                            "usageMetadata": {
                                "promptTokenCount": 40,
                                "candidatesTokenCount": 12,
                                "totalTokenCount": 52,
                            },
                        }
                    ),
                )
            return HTTPResponse(
                200,
                {"x-request-id": "gem-req-2"},
                json.dumps(
                    {
                        "responseId": "resp_gem_2",
                        "modelVersion": "gemini-2.5-flash",
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "[notes/evals] Evals measure quality."}],
                                },
                            }
                        ],
                    }
                ),
            )

        provider = GeminiProvider(
            api_key="gm-test-key", model="gemini-2.5-flash", transport=fake_transport
        )
        tool = ToolDefinition("search_docs", "Search notes", {"type": "object"})
        req1 = ProviderRequest(
            model="gemini-2.5-flash",
            messages=(
                Message(role="system", content="Stay grounded."),
                Message(role="user", content="What are evals?"),
            ),
            tools=(tool,),
        )
        r1 = provider.complete(req1)
        self.assertEqual(f"{GEMINI_API_BASE_URL}/gemini-2.5-flash:generateContent", captured[0]["url"])
        self.assertEqual("gm-test-key", captured[0]["headers"]["x-goog-api-key"])
        self.assertEqual("search_docs", r1.tool_calls[0].name)
        self.assertEqual(52, r1.usage.total_tokens)

        r2 = provider.complete(
            ProviderRequest(
                model="gemini-2.5-flash",
                messages=(
                    *req1.messages,
                    Message(role="assistant", tool_calls=r1.tool_calls),
                    Message(role="tool", tool_call_id=r1.tool_calls[0].id, name="search_docs", content="[notes/evals] Evals measure quality."),
                ),
                tools=(tool,),
            )
        )
        self.assertEqual("[notes/evals] Evals measure quality.", r2.text)

        reg = default_registry()
        self.assertEqual(("anthropic", "gemini", "offline", "openai", "openrouter"), reg.names())

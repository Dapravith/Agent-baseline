# unified-llm

An independently installable, zero-dependency Python 3.11+ provider package with a typed interface for messages, tool definitions, tool calls with IDs, results, final responses, usage, and errors.

This package intentionally contains **no** application policies, memory stores, Telegram logic, or task logic so it can be reused across the notes agent, MITT AI, a news reviewer, and other Python applications.

## Implemented Adapters

All five adapters are implemented and verified with fake-transport contract tests:

1. `OfflineTestDoubleProvider` — deterministic offline test double for local development and tests (not an actual LLM).
2. `OpenRouterProvider` — `POST https://openrouter.ai/api/v1/chat/completions`.
3. `OpenAIProvider` — `POST https://api.openai.com/v1/chat/completions` (also supports any OpenAI-compatible `base_url` such as Ollama, vLLM, or LM Studio).
4. `AnthropicProvider` — `POST https://api.anthropic.com/v1/messages` (`anthropic-version: 2023-06-01`).
5. `GeminiProvider` — `POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` (`x-goog-api-key` header).

Cross-provider fallback is **disabled by default** (`LLMClient(..., allow_cross_provider_fallback=False)`). Unsupported capabilities (such as tool calling, parallel tool calls, or JSON mode on an adapter that does not declare support) are rejected via `ProviderCapabilityError` before sending any data.

## Wire Format Reference

`OpenRouterProvider` follows the OpenRouter Chat Completions API (OpenAI-compatible tool calling wire format):

- Endpoint: `POST https://openrouter.ai/api/v1/chat/completions`
- Request: `model`, `messages`, optional `tools` (`[{"type": "function", "function": {"name", "description", "parameters"}}]`), `tool_choice: "auto"`, `parallel_tool_calls`, `max_tokens`, and `Authorization: Bearer <OPENROUTER_API_KEY>`.
- Tool call response: `choices[0].finish_reason == "tool_calls"`, `choices[0].message.tool_calls` with `id`, `function.name`, and JSON-encoded `function.arguments`.
- Tool result follow-up: assistant message containing `tool_calls` followed by `{"role": "tool", "tool_call_id": "<id>", "content": "..."}`.
- Usage: `usage.prompt_tokens`, `usage.completion_tokens`, `usage.total_tokens` (reported as `Usage.unknown()` when absent).
- Official reference: https://openrouter.ai/docs/api/reference/overview and https://openrouter.ai/docs/features/tool-calling

## Implementing Additional Providers (Not Yet Implemented)

Other providers can implement the `Provider` protocol without changing callers:

- **OpenAI**: Map `ProviderRequest` to `POST /v1/responses` or `/v1/chat/completions` with `Authorization: Bearer $OPENAI_API_KEY`. Translate tool definitions, parse `tool_calls` with their IDs into `ToolCall`, map `usage` to `Usage`, and preserve `x-request-id`.
- **Anthropic**: Map `system` messages to the top-level `system` parameter in `POST /v1/messages`, translate `ToolDefinition` to `tools[].input_schema`, map `tool_use` content blocks to `ToolCall` and `tool_result` blocks back from `Message(role="tool")`, and map `input_tokens`/`output_tokens` to `Usage`.
- **Gemini**: Map `system` messages to `system_instruction` in `generateContent`, translate `ToolDefinition` to `function_declarations`, map `functionCall` parts to `ToolCall` (synthesizing stable call IDs if the API omits them) and `Message(role="tool")` to `functionResponse` parts, and map `usageMetadata` to `Usage`.

Do not claim support for these providers until their adapters and fake-transport tests are implemented.

## Isolated Installation

```bash
python3 -m venv /tmp/unified-llm-venv
/tmp/unified-llm-venv/bin/pip install --no-build-isolation --no-deps ./packages/unified_llm
/tmp/unified-llm-venv/bin/python -c "import unified_llm; print(unified_llm.__all__)"
```

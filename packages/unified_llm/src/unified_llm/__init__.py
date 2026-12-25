"""Typed, provider-agnostic LLM interface for Python applications."""

from unified_llm.anthropic import (
    ANTHROPIC_API_VERSION,
    ANTHROPIC_MESSAGES_URL,
    AnthropicProvider,
)
from unified_llm.base import (
    AsyncLLMClient,
    AsyncProvider,
    LLMClient,
    Provider,
    ProviderRegistry,
    validate_capabilities,
)
from unified_llm.errors import (
    ProviderAuthError,
    ProviderCapabilityError,
    ProviderConfigError,
    ProviderError,
    ProviderMalformedResponseError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderTransientError,
    redact_secrets,
)
from unified_llm.gemini import GEMINI_API_BASE_URL, GeminiProvider
from unified_llm.http import HTTPResponse, Transport
from unified_llm.offline import OfflineTestDoubleProvider
from unified_llm.openai import OPENAI_CHAT_COMPLETIONS_URL, OpenAIProvider
from unified_llm.openrouter import (
    OPENROUTER_CHAT_COMPLETIONS_URL,
    OpenRouterProvider,
)
from unified_llm.types import (
    Message,
    ProviderCapabilities,
    ProviderRequest,
    ProviderResponse,
    Role,
    ToolCall,
    ToolDefinition,
    ToolResult,
    Usage,
)

__version__ = "0.3.0"


def default_registry() -> ProviderRegistry:
    registry = ProviderRegistry()
    registry.register("offline", OfflineTestDoubleProvider)
    registry.register("openrouter", OpenRouterProvider)
    registry.register("openai", OpenAIProvider)
    registry.register("anthropic", AnthropicProvider)
    registry.register("gemini", GeminiProvider)
    return registry


__all__ = [
    "ANTHROPIC_API_VERSION",
    "ANTHROPIC_MESSAGES_URL",
    "AnthropicProvider",
    "AsyncLLMClient",
    "AsyncProvider",
    "GEMINI_API_BASE_URL",
    "GeminiProvider",
    "HTTPResponse",
    "LLMClient",
    "Message",
    "OPENAI_CHAT_COMPLETIONS_URL",
    "OPENROUTER_CHAT_COMPLETIONS_URL",
    "OfflineTestDoubleProvider",
    "OpenAIProvider",
    "OpenRouterProvider",
    "Provider",
    "ProviderAuthError",
    "ProviderCapabilities",
    "ProviderCapabilityError",
    "ProviderConfigError",
    "ProviderError",
    "ProviderMalformedResponseError",
    "ProviderRateLimitError",
    "ProviderRegistry",
    "ProviderRequest",
    "ProviderResponse",
    "ProviderTimeoutError",
    "ProviderTransientError",
    "Role",
    "ToolCall",
    "ToolDefinition",
    "ToolResult",
    "Transport",
    "Usage",
    "__version__",
    "default_registry",
    "redact_secrets",
    "validate_capabilities",
]

from __future__ import annotations

import asyncio
from typing import Callable, Protocol, runtime_checkable

from unified_llm.errors import ProviderCapabilityError, ProviderConfigError
from unified_llm.types import (
    ProviderCapabilities,
    ProviderRequest,
    ProviderResponse,
)


@runtime_checkable
class Provider(Protocol):
    provider_name: str
    capabilities: ProviderCapabilities

    def complete(self, request: ProviderRequest) -> ProviderResponse: ...


@runtime_checkable
class AsyncProvider(Protocol):
    provider_name: str
    capabilities: ProviderCapabilities

    async def acomplete(self, request: ProviderRequest) -> ProviderResponse: ...


def validate_capabilities(provider: Provider | AsyncProvider, request: ProviderRequest) -> None:
    caps = provider.capabilities
    if request.tools and not caps.supports_tools:
        raise ProviderCapabilityError(
            f"Provider {provider.provider_name!r} does not support tool calling.",
            provider=provider.provider_name,
        )
    if request.parallel_tool_calls and not caps.supports_parallel_tool_calls:
        raise ProviderCapabilityError(
            f"Provider {provider.provider_name!r} does not support parallel tool calls.",
            provider=provider.provider_name,
        )
    if request.require_json and not caps.supports_json_mode:
        raise ProviderCapabilityError(
            f"Provider {provider.provider_name!r} does not support JSON mode.",
            provider=provider.provider_name,
        )


class LLMClient:
    """Thin synchronous client wrapper enforcing capability checks and explicit fallback policy."""

    def __init__(
        self,
        provider: Provider,
        *,
        allow_cross_provider_fallback: bool = False,
        fallback_provider: Provider | None = None,
    ) -> None:
        if fallback_provider is not None and not allow_cross_provider_fallback:
            raise ProviderConfigError(
                "Cross-provider fallback is disabled by default; "
                "set allow_cross_provider_fallback=True explicitly to opt in."
            )
        self.provider = provider
        self.allow_cross_provider_fallback = allow_cross_provider_fallback
        self.fallback_provider = fallback_provider

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        validate_capabilities(self.provider, request)
        return self.provider.complete(request)


class AsyncLLMClient:
    """Async client wrapper supporting AsyncProvider or sync Provider via thread offload."""

    def __init__(
        self,
        provider: AsyncProvider | Provider,
        *,
        allow_cross_provider_fallback: bool = False,
        fallback_provider: AsyncProvider | Provider | None = None,
    ) -> None:
        if fallback_provider is not None and not allow_cross_provider_fallback:
            raise ProviderConfigError(
                "Cross-provider fallback is disabled by default; "
                "set allow_cross_provider_fallback=True explicitly to opt in."
            )
        self.provider = provider
        self.allow_cross_provider_fallback = allow_cross_provider_fallback
        self.fallback_provider = fallback_provider

    async def acomplete(self, request: ProviderRequest) -> ProviderResponse:
        validate_capabilities(self.provider, request)
        if hasattr(self.provider, "acomplete"):
            return await self.provider.acomplete(request)  # type: ignore[union-attr]
        return await asyncio.to_thread(self.provider.complete, request)  # type: ignore[union-attr]


class ProviderRegistry:
    """Explicit runtime registry of named provider factories (no silent fallback)."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., Provider]] = {}

    def register(self, name: str, factory: Callable[..., Provider]) -> None:
        key = name.strip().lower()
        if not key:
            raise ProviderConfigError("Provider registry name must not be empty.")
        self._factories[key] = factory

    def create(self, name: str, **kwargs: object) -> Provider:
        key = name.strip().lower()
        if key not in self._factories:
            available = ", ".join(sorted(self._factories)) or "none"
            raise ProviderConfigError(
                f"Provider {name!r} is not registered. Available: {available}."
            )
        return self._factories[key](**kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

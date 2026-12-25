from __future__ import annotations

import re

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*[^\s,;'\"]+"),
)


def redact_secrets(text: str) -> str:
    sanitized = text
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        retryable: bool = False,
        status_code: int | None = None,
        provider: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(redact_secrets(message))
        self.code = code
        self.retryable = retryable
        self.status_code = status_code
        self.provider = provider
        self.request_id = request_id


class ProviderConfigError(ProviderError):
    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(
            message,
            code="provider_config_error",
            retryable=False,
            provider=provider,
        )


class ProviderCapabilityError(ProviderError):
    def __init__(self, message: str, *, provider: str | None = None) -> None:
        super().__init__(
            message,
            code="provider_capability_error",
            retryable=False,
            provider=provider,
        )


class ProviderAuthError(ProviderError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code="provider_auth_error",
            retryable=False,
            status_code=status_code,
            provider=provider,
            request_id=request_id,
        )


class ProviderRateLimitError(ProviderError):
    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
        status_code: int | None = 429,
        provider: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code="provider_rate_limit",
            retryable=True,
            status_code=status_code,
            provider=provider,
            request_id=request_id,
        )
        self.retry_after_seconds = retry_after_seconds


class ProviderTimeoutError(ProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code="provider_timeout",
            retryable=True,
            provider=provider,
            request_id=request_id,
        )


class ProviderTransientError(ProviderError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code="provider_transient_error",
            retryable=True,
            status_code=status_code,
            provider=provider,
            request_id=request_id,
        )


class ProviderMalformedResponseError(ProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            code="provider_malformed_response",
            retryable=False,
            provider=provider,
            request_id=request_id,
        )

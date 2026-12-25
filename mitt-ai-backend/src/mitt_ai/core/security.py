from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mitt_ai.core.errors import MittAIError, UnauthorizedError


class RateLimitExceededError(MittAIError):
    def __init__(self, message: str = "Rate limit exceeded.") -> None:
        super().__init__(message, code="rate_limit_exceeded", status_code=429)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    try:
        padded = segment + "=" * (-len(segment) % 4)
        return base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, UnicodeEncodeError, binascii.Error) as exc:
        raise UnauthorizedError("Malformed JWT encoding.") from exc


def create_jwt(
    *,
    subject: str,
    secret: str,
    issuer: str = "mitt-ai",
    expires_in_seconds: int = 3600,
    now: float | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    if not subject or not subject.strip():
        raise ValueError("JWT subject must be non-empty.")
    if not secret:
        raise ValueError("JWT secret must be non-empty.")

    issued_at = int(time.time() if now is None else now)
    header = {"alg": "HS256", "typ": "JWT"}
    payload: dict[str, Any] = dict(extra_claims or {})
    payload.update(
        {
            "sub": subject.strip(),
            "iss": issuer,
            "iat": issued_at,
            "exp": issued_at + expires_in_seconds,
        }
    )

    header_b64 = _b64url_encode(
        json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(signature)}"


def verify_jwt(
    token: str,
    *,
    secret: str,
    issuer: str | None = None,
    now: float | None = None,
    leeway_seconds: int = 0,
) -> dict[str, Any]:
    if not token or not secret:
        raise UnauthorizedError("Invalid JWT token.")

    parts = token.split(".")
    if len(parts) != 3:
        raise UnauthorizedError("Malformed JWT token.")

    header_b64, payload_b64, signature_b64 = parts

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnauthorizedError("Invalid JWT header.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise UnauthorizedError("Unsupported JWT algorithm.")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(signature_b64)
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise UnauthorizedError("Invalid JWT signature.")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnauthorizedError("Invalid JWT payload.") from exc

    if not isinstance(payload, dict):
        raise UnauthorizedError("Invalid JWT payload.")

    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        raise UnauthorizedError("JWT token missing expiration.")

    current_time = time.time() if now is None else now
    if current_time > float(exp) + leeway_seconds:
        raise UnauthorizedError("JWT token has expired.")

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise UnauthorizedError("JWT token missing subject.")

    if issuer is not None:
        token_iss = payload.get("iss")
        if not isinstance(token_iss, str) or not hmac.compare_digest(token_iss, issuer):
            raise UnauthorizedError("Invalid JWT issuer.")

    return payload


@dataclass
class _Bucket:
    tokens: float
    last_refill: float


class RateLimiter:
    def __init__(
        self,
        capacity: int = 60,
        refill_per_sec: float = 1.0,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        if refill_per_sec <= 0:
            raise ValueError("refill_per_sec must be positive.")
        self._capacity = float(capacity)
        self._refill_per_sec = float(refill_per_sec)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: dict[str, _Bucket] = {}

    def allow(self, key: str, tokens: float = 1.0) -> bool:
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(tokens=self._capacity, last_refill=now)
                self._buckets[key] = bucket
            else:
                elapsed = max(0.0, now - bucket.last_refill)
                bucket.tokens = min(
                    self._capacity,
                    bucket.tokens + elapsed * self._refill_per_sec,
                )
                bucket.last_refill = now

            if bucket.tokens < tokens:
                return False
            bucket.tokens -= tokens
            return True

    def check(self, key: str, tokens: float = 1.0) -> None:
        if not self.allow(key, tokens=tokens):
            raise RateLimitExceededError("Rate limit exceeded.")

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

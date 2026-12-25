from __future__ import annotations

import base64
import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mitt_ai.api.app import create_app
from mitt_ai.core.config import Settings
from mitt_ai.core.errors import UnauthorizedError
from mitt_ai.core.security import RateLimiter, RateLimitExceededError, create_jwt, verify_jwt
from mitt_ai.db.session import build_engine, init_db


def test_jwt_create_and_verify_roundtrip() -> None:
    token = create_jwt(
        subject="user-123",
        secret="super-secret-key",
        issuer="mitt-ai",
        expires_in_seconds=600,
        now=1_700_000_000,
    )
    claims = verify_jwt(
        token,
        secret="super-secret-key",
        issuer="mitt-ai",
        now=1_700_000_100,
    )
    assert claims["sub"] == "user-123"
    assert claims["iss"] == "mitt-ai"
    assert claims["exp"] == 1_700_000_600


def test_jwt_expired_rejected() -> None:
    token = create_jwt(
        subject="user-123",
        secret="super-secret-key",
        issuer="mitt-ai",
        expires_in_seconds=60,
        now=1_700_000_000,
    )
    with pytest.raises(UnauthorizedError, match="expired"):
        verify_jwt(
            token,
            secret="super-secret-key",
            issuer="mitt-ai",
            now=1_700_000_061,
        )


def test_jwt_tampered_payload_and_wrong_secret_rejected() -> None:
    token = create_jwt(
        subject="user-123",
        secret="super-secret-key",
        issuer="mitt-ai",
        expires_in_seconds=600,
        now=1_700_000_000,
    )
    header_b64, _payload_b64, sig_b64 = token.split(".")
    forged_payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {"sub": "admin", "iss": "mitt-ai", "iat": 1_700_000_000, "exp": 1_700_000_600}
            ).encode("utf-8")
        )
        .rstrip(b"=")
        .decode("ascii")
    )
    tampered = f"{header_b64}.{forged_payload}.{sig_b64}"

    with pytest.raises(UnauthorizedError, match="signature"):
        verify_jwt(tampered, secret="super-secret-key", issuer="mitt-ai", now=1_700_000_100)

    with pytest.raises(UnauthorizedError, match="signature"):
        verify_jwt(token, secret="wrong-secret", issuer="mitt-ai", now=1_700_000_100)


def test_jwt_wrong_issuer_and_malformed_rejected() -> None:
    token = create_jwt(
        subject="user-123",
        secret="super-secret-key",
        issuer="other-issuer",
        expires_in_seconds=600,
        now=1_700_000_000,
    )
    with pytest.raises(UnauthorizedError, match="issuer"):
        verify_jwt(token, secret="super-secret-key", issuer="mitt-ai", now=1_700_000_100)

    with pytest.raises(UnauthorizedError):
        verify_jwt("not-a-jwt", secret="super-secret-key", issuer="mitt-ai")


def test_rate_limiter_token_bucket_refill_and_thread_safety() -> None:
    now = [100.0]
    limiter = RateLimiter(capacity=3, refill_per_sec=1.0, clock=lambda: now[0])

    assert limiter.allow("u1") is True
    assert limiter.allow("u1") is True
    assert limiter.allow("u1") is True
    assert limiter.allow("u1") is False

    # Independent bucket for another user
    assert limiter.allow("u2") is True

    # Refill 1 token after 1 second
    now[0] += 1.0
    assert limiter.allow("u1") is True
    with pytest.raises(RateLimitExceededError):
        limiter.check("u1")

    # Concurrent access
    concurrent_limiter = RateLimiter(capacity=10, refill_per_sec=0.01)
    allowed_count = 0
    lock = threading.Lock()

    def worker() -> None:
        nonlocal allowed_count
        if concurrent_limiter.allow("shared-user"):
            with lock:
                allowed_count += 1

    threads = [threading.Thread(target=worker) for _ in range(25)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert allowed_count == 10


def test_api_bearer_jwt_and_non_dev_rejects_x_user_id(tmp_path: Path, fake_telegram) -> None:
    db_file = tmp_path / "prod_auth.db"
    prod_settings = Settings(
        environment="production",
        database_url=f"sqlite:///{db_file}",
        jwt_secret="prod-jwt-secret",
        jwt_issuer="mitt-ai-prod",
        api_rate_limit_capacity=10,
        api_rate_limit_refill_per_sec=1.0,
    )
    engine = build_engine(prod_settings.database_url)
    init_db(engine)
    try:
        app = create_app(
            prod_settings,
            engine=engine,
            telegram_transport=fake_telegram,
            initialize_schema=False,
        )
        client = TestClient(app)

        # X-User-Id must be rejected in non-development environments
        resp = client.get("/api/v1/profile", headers={"X-User-Id": "spoofed-user"})
        assert resp.status_code == 403

        # Malformed Authorization header rejected
        resp = client.get("/api/v1/profile", headers={"Authorization": "Basic abc"})
        assert resp.status_code == 403

        # Valid JWT succeeds
        valid_token = create_jwt(
            subject="jwt-user-1",
            secret=prod_settings.jwt_secret,
            issuer=prod_settings.jwt_issuer,
            expires_in_seconds=300,
        )
        ok = client.get("/api/v1/profile", headers={"Authorization": f"Bearer {valid_token}"})
        assert ok.status_code == 200
        assert ok.json()["display_name"] == "jwt-user-1"

        # Expired JWT rejected
        expired_token = create_jwt(
            subject="jwt-user-1",
            secret=prod_settings.jwt_secret,
            issuer=prod_settings.jwt_issuer,
            expires_in_seconds=-10,
        )
        exp_resp = client.get(
            "/api/v1/profile", headers={"Authorization": f"Bearer {expired_token}"}
        )
        assert exp_resp.status_code == 403

        # Tampered JWT rejected
        tampered = valid_token[:-2] + ("AA" if not valid_token.endswith("AA") else "BB")
        tampered_resp = client.get(
            "/api/v1/profile", headers={"Authorization": f"Bearer {tampered}"}
        )
        assert tampered_resp.status_code == 403
    finally:
        engine.dispose()


def test_api_rate_limiting_returns_429_per_user(tmp_path: Path, fake_telegram) -> None:
    db_file = tmp_path / "rate_limit.db"
    rl_settings = Settings(
        environment="production",
        database_url=f"sqlite:///{db_file}",
        jwt_secret="rl-secret",
        jwt_issuer="mitt-ai",
        api_rate_limit_capacity=2,
        api_rate_limit_refill_per_sec=0.01,
    )
    engine = build_engine(rl_settings.database_url)
    init_db(engine)
    try:
        app = create_app(
            rl_settings,
            engine=engine,
            telegram_transport=fake_telegram,
            initialize_schema=False,
        )
        client = TestClient(app)

        token_u1 = create_jwt(
            subject="rl-user-1",
            secret=rl_settings.jwt_secret,
            issuer=rl_settings.jwt_issuer,
        )
        token_u2 = create_jwt(
            subject="rl-user-2",
            secret=rl_settings.jwt_secret,
            issuer=rl_settings.jwt_issuer,
        )

        assert client.get("/api/v1/profile", headers={"Authorization": f"Bearer {token_u1}"}).status_code == 200
        assert client.get("/api/v1/profile", headers={"Authorization": f"Bearer {token_u1}"}).status_code == 200
        limited = client.get("/api/v1/profile", headers={"Authorization": f"Bearer {token_u1}"})
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "rate_limit_exceeded"

        # Separate user is unaffected
        assert client.get("/api/v1/profile", headers={"Authorization": f"Bearer {token_u2}"}).status_code == 200

        # Mounted metrics endpoint records HTTP requests
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "mitt_http_requests_total" in metrics_resp.text
    finally:
        engine.dispose()

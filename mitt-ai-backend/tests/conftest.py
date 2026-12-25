from __future__ import annotations

from pathlib import Path

import pytest

from mitt_ai.core.config import Settings
from mitt_ai.db.session import build_engine, build_session_factory, init_db
from mitt_ai.telegram.transport import FakeTelegramTransport


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    db_file = tmp_path / "mitt_test.db"
    return Settings(
        database_url=f"sqlite:///{db_file}",
        default_timezone="Asia/Phnom_Penh",
        live_llm_enabled=False,
        authorized_telegram_user_ids=[1001, 1002],
        telegram_webhook_secret="test-webhook-secret",
        confirmation_ttl_seconds=300,
    )


@pytest.fixture()
def db_engine(test_settings: Settings):
    engine = build_engine(test_settings.database_url)
    init_db(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def session_factory(db_engine):
    return build_session_factory(db_engine)


@pytest.fixture()
def fake_telegram() -> FakeTelegramTransport:
    return FakeTelegramTransport()

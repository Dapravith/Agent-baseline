from __future__ import annotations

from functools import lru_cache
from zoneinfo import ZoneInfo

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MITT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "MITT AI"
    environment: str = "development"
    default_timezone: str = "Asia/Phnom_Penh"

    database_url: str = "sqlite:///./mitt_ai.db"
    sql_echo: bool = False

    # LLM & Budget controls (offline by default)
    live_llm_enabled: bool = False
    llm_provider: str = "offline"  # offline | openrouter | openai | anthropic | gemini
    openrouter_api_key: str = ""
    openrouter_model: str = "openai/gpt-4o-mini"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1/chat/completions"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-haiku-latest"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    max_input_chars: int = 1000
    max_steps: int = 4
    run_budget_seconds: float = 10.0
    per_call_timeout_seconds: float = 5.0
    max_output_tokens: int = 512
    max_retries: int = 2
    max_daily_spend_usd: float = 1.0
    estimated_cost_per_1k_tokens_usd: float = 0.002

    # Database pooling
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_timeout_seconds: int = 30
    db_pool_recycle_seconds: int = 1800

    # Context retrieval limits & caching
    retrieval_max_messages: int = 10
    retrieval_max_memories: int = 5
    retrieval_max_tasks: int = 10
    retrieval_max_reminders: int = 5
    retrieval_max_summaries: int = 1
    context_token_budget: int = 1500
    profile_cache_ttl_seconds: float = 60.0

    # Confirmation & Reminders
    confirmation_ttl_seconds: int = 300
    default_quiet_hours_start: str = "22:00"
    default_quiet_hours_end: str = "07:00"
    reminder_max_retries: int = 3
    scheduler_enabled: bool = False

    # Telegram Private Bot
    telegram_bot_token: str = ""
    telegram_webhook_secret: str = ""
    authorized_telegram_user_ids: list[int] = Field(default_factory=list)

    # API Auth & Rate Limiting
    jwt_secret: str = "dev-insecure-jwt-secret-change-me"
    jwt_issuer: str = "mitt-ai"
    api_rate_limit_capacity: int = 60
    api_rate_limit_refill_per_sec: float = 1.0

    @field_validator("default_timezone")
    @classmethod
    def _validate_tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value

    @field_validator(
        "max_input_chars",
        "max_steps",
        "max_output_tokens",
        "confirmation_ttl_seconds",
        "api_rate_limit_capacity",
    )
    @classmethod
    def _validate_positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Configuration integer limits must be positive.")
        return value

    @field_validator(
        "run_budget_seconds",
        "per_call_timeout_seconds",
        "max_daily_spend_usd",
        "api_rate_limit_refill_per_sec",
    )
    @classmethod
    def _validate_positive_float(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Configuration float limits must be positive.")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

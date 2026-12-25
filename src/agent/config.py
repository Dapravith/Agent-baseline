from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any


def _require_positive_int(data: dict[str, Any], key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Config {key!r} must be a positive integer.")
    return value


def _require_non_negative_int(data: dict[str, Any], key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Config {key!r} must be a non-negative integer.")
    return value


def _require_positive_float(data: dict[str, Any], key: str, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ValueError(f"Config {key!r} must be a positive number.")
    return float(value)


@dataclass(frozen=True)
class LiveConfig:
    live_enabled: bool = False
    provider: str = "openrouter"
    model: str = ""
    max_steps: int = 4
    run_budget_seconds: float = 15.0
    per_call_timeout_seconds: float = 8.0
    max_tool_calls: int = 3
    max_repeated_tool_calls: int = 2
    max_output_chars: int = 2000
    max_tokens: int = 512
    max_retries: int = 2
    max_spend_usd: float = 0.05
    estimated_cost_per_1k_tokens_usd: float = 0.002
    allow_cross_provider_fallback: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LiveConfig:
        if not isinstance(raw, dict):
            raise ValueError("Config [live] section must be a table.")
        live_enabled = raw.get("live_enabled", False)
        if not isinstance(live_enabled, bool):
            raise ValueError("Config live.live_enabled must be a boolean.")
        provider = raw.get("provider", "openrouter")
        if not isinstance(provider, str) or provider not in {"openrouter"}:
            raise ValueError(f"Unsupported live provider: {provider!r}.")
        model = raw.get("model", "")
        if not isinstance(model, str):
            raise ValueError("Config live.model must be a string.")
        allow_fallback = raw.get("allow_cross_provider_fallback", False)
        if not isinstance(allow_fallback, bool):
            raise ValueError("Config live.allow_cross_provider_fallback must be a boolean.")

        run_budget = _require_positive_float(raw, "run_budget_seconds", 15.0)
        per_call = _require_positive_float(raw, "per_call_timeout_seconds", min(8.0, run_budget))
        if per_call > run_budget:
            raise ValueError("Config live.per_call_timeout_seconds cannot exceed run_budget_seconds.")

        return cls(
            live_enabled=live_enabled,
            provider=provider,
            model=model.strip(),
            max_steps=_require_positive_int(raw, "max_steps", 4),
            run_budget_seconds=run_budget,
            per_call_timeout_seconds=per_call,
            max_tool_calls=_require_positive_int(raw, "max_tool_calls", 3),
            max_repeated_tool_calls=_require_positive_int(raw, "max_repeated_tool_calls", 2),
            max_output_chars=_require_positive_int(raw, "max_output_chars", 2000),
            max_tokens=_require_positive_int(raw, "max_tokens", 512),
            max_retries=_require_non_negative_int(raw, "max_retries", 2),
            max_spend_usd=_require_positive_float(raw, "max_spend_usd", 0.05),
            estimated_cost_per_1k_tokens_usd=_require_positive_float(
                raw, "estimated_cost_per_1k_tokens_usd", 0.002
            ),
            allow_cross_provider_fallback=allow_fallback,
        )


@dataclass(frozen=True)
class AgentConfig:
    mode: str
    prompt_version: str
    max_input_chars: int
    max_steps: int
    run_budget_seconds: float
    per_call_timeout_seconds: float
    max_tool_calls: int
    max_repeated_tool_calls: int
    max_output_chars: int
    max_tokens: int
    max_retries: int
    max_history_messages: int
    allowed_tools: tuple[str, ...]
    live: LiveConfig

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AgentConfig:
        if not isinstance(raw, dict):
            raise ValueError("Settings must be a mapping.")
        mode = raw.get("mode", "offline")
        if mode not in {"offline", "live"}:
            raise ValueError(f"Config 'mode' must be 'offline' or 'live', got {mode!r}.")
        prompt_version = raw.get("prompt_version", "v1.1")
        if not isinstance(prompt_version, str) or not prompt_version.strip():
            raise ValueError("Config 'prompt_version' must be a non-empty string.")

        allowed_raw = raw.get("allowed_tools")
        if not isinstance(allowed_raw, (list, tuple)) or not all(
            isinstance(t, str) and t.strip() for t in allowed_raw
        ):
            raise ValueError("Config 'allowed_tools' must be a list of non-empty tool names.")

        max_steps = _require_positive_int(raw, "max_steps", 3)
        run_budget = _require_positive_float(raw, "run_budget_seconds", 5.0)
        default_per_call = min(2.0, run_budget)
        per_call = _require_positive_float(raw, "per_call_timeout_seconds", default_per_call)
        if per_call > run_budget:
            raise ValueError("Config 'per_call_timeout_seconds' cannot exceed 'run_budget_seconds'.")

        live_raw = raw.get("live", {})
        live_cfg = LiveConfig.from_dict(live_raw)

        return cls(
            mode=mode,
            prompt_version=prompt_version.strip(),
            max_input_chars=_require_positive_int(raw, "max_input_chars", 500),
            max_steps=max_steps,
            run_budget_seconds=run_budget,
            per_call_timeout_seconds=per_call,
            max_tool_calls=_require_positive_int(raw, "max_tool_calls", max_steps),
            max_repeated_tool_calls=_require_positive_int(raw, "max_repeated_tool_calls", 2),
            max_output_chars=_require_positive_int(raw, "max_output_chars", 2000),
            max_tokens=_require_positive_int(raw, "max_tokens", 512),
            max_retries=_require_non_negative_int(raw, "max_retries", 2),
            max_history_messages=_require_non_negative_int(raw, "max_history_messages", 10),
            allowed_tools=tuple(allowed_raw),
            live=live_cfg,
        )

    def effective_limits(self) -> dict[str, Any]:
        if self.mode == "live":
            return {
                "max_steps": self.live.max_steps,
                "run_budget_seconds": self.live.run_budget_seconds,
                "per_call_timeout_seconds": self.live.per_call_timeout_seconds,
                "max_tool_calls": self.live.max_tool_calls,
                "max_repeated_tool_calls": self.live.max_repeated_tool_calls,
                "max_output_chars": self.live.max_output_chars,
                "max_tokens": self.live.max_tokens,
                "max_retries": self.live.max_retries,
            }
        return {
            "max_steps": self.max_steps,
            "run_budget_seconds": self.run_budget_seconds,
            "per_call_timeout_seconds": self.per_call_timeout_seconds,
            "max_tool_calls": self.max_tool_calls,
            "max_repeated_tool_calls": self.max_repeated_tool_calls,
            "max_output_chars": self.max_output_chars,
            "max_tokens": self.max_tokens,
            "max_retries": self.max_retries,
        }

    def with_overrides(
        self,
        *,
        mode: str | None = None,
        live_enabled: bool | None = None,
        live_model: str | None = None,
    ) -> AgentConfig:
        raw: dict[str, Any] = {
            "mode": mode if mode is not None else self.mode,
            "prompt_version": self.prompt_version,
            "max_input_chars": self.max_input_chars,
            "max_steps": self.max_steps,
            "run_budget_seconds": self.run_budget_seconds,
            "per_call_timeout_seconds": self.per_call_timeout_seconds,
            "max_tool_calls": self.max_tool_calls,
            "max_repeated_tool_calls": self.max_repeated_tool_calls,
            "max_output_chars": self.max_output_chars,
            "max_tokens": self.max_tokens,
            "max_retries": self.max_retries,
            "max_history_messages": self.max_history_messages,
            "allowed_tools": list(self.allowed_tools),
            "live": {
                "live_enabled": live_enabled if live_enabled is not None else self.live.live_enabled,
                "provider": self.live.provider,
                "model": live_model if live_model is not None else self.live.model,
                "max_steps": self.live.max_steps,
                "run_budget_seconds": self.live.run_budget_seconds,
                "per_call_timeout_seconds": self.live.per_call_timeout_seconds,
                "max_tool_calls": self.live.max_tool_calls,
                "max_repeated_tool_calls": self.live.max_repeated_tool_calls,
                "max_output_chars": self.live.max_output_chars,
                "max_tokens": self.live.max_tokens,
                "max_retries": self.live.max_retries,
                "max_spend_usd": self.live.max_spend_usd,
                "estimated_cost_per_1k_tokens_usd": self.live.estimated_cost_per_1k_tokens_usd,
                "allow_cross_provider_fallback": self.live.allow_cross_provider_fallback,
            },
        }
        return AgentConfig.from_dict(raw)


def load_config(path: Path) -> AgentConfig:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return AgentConfig.from_dict(raw)

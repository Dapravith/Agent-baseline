from __future__ import annotations

from time import monotonic
from typing import Callable

from unified_llm import Message, ProviderResponse, Usage


def merge_usage(left: Usage, right: Usage) -> Usage:
    if not left.is_known:
        return right
    if not right.is_known:
        return left
    in_tok = (
        (left.input_tokens or 0) + (right.input_tokens or 0)
        if left.input_tokens is not None or right.input_tokens is not None
        else None
    )
    out_tok = (
        (left.output_tokens or 0) + (right.output_tokens or 0)
        if left.output_tokens is not None or right.output_tokens is not None
        else None
    )
    tot_tok = (
        (left.total_tokens or 0) + (right.total_tokens or 0)
        if left.total_tokens is not None or right.total_tokens is not None
        else None
    )
    return Usage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=tot_tok)


def estimate_prompt_tokens(messages: list[Message], max_output_tokens: int) -> int:
    chars = sum(len(m.content or "") for m in messages)
    return max(1, chars // 4) + max_output_tokens


class RunBudget:
    """Enforces monotonic wall-clock deadlines, per-call caps, and live spend limits."""

    def __init__(
        self,
        *,
        run_budget_seconds: float,
        per_call_timeout_seconds: float,
        mode: str,
        max_tokens: int,
        max_spend_usd: float,
        estimated_cost_per_1k_tokens_usd: float,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._clock = clock
        self.start = clock()
        self.deadline = self.start + run_budget_seconds
        self.per_call_timeout_seconds = per_call_timeout_seconds
        self.mode = mode
        self.max_tokens = max_tokens
        self.max_spend_usd = max_spend_usd
        self.estimated_cost_per_1k_tokens_usd = estimated_cost_per_1k_tokens_usd
        self.total_usage = Usage.unknown()
        self.estimated_spend_usd = 0.0

    def remaining_seconds(self) -> float:
        return self.deadline - self._clock()

    def is_expired(self) -> bool:
        return self.remaining_seconds() <= 0

    def next_call_timeout(self) -> float:
        return min(self.per_call_timeout_seconds, self.remaining_seconds())

    def elapsed_ms(self) -> int:
        return max(0, round((self._clock() - self.start) * 1000))

    def can_afford_call(self, messages: list[Message]) -> bool:
        if self.mode != "live":
            return True
        est_tokens = estimate_prompt_tokens(messages, self.max_tokens)
        est_cost = (est_tokens / 1000.0) * self.estimated_cost_per_1k_tokens_usd
        return (self.estimated_spend_usd + est_cost) <= self.max_spend_usd

    def record_response(self, response: ProviderResponse, messages: list[Message]) -> None:
        self.total_usage = merge_usage(self.total_usage, response.usage)
        if self.mode != "live":
            return
        if response.reported_cost_usd is not None:
            self.estimated_spend_usd += response.reported_cost_usd
        elif response.usage.total_tokens is not None:
            self.estimated_spend_usd += (
                response.usage.total_tokens / 1000.0
            ) * self.estimated_cost_per_1k_tokens_usd
        else:
            est_tokens = estimate_prompt_tokens(messages, self.max_tokens)
            self.estimated_spend_usd += (
                est_tokens / 1000.0
            ) * self.estimated_cost_per_1k_tokens_usd

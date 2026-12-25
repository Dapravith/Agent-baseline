from __future__ import annotations

import json
import os
import threading
import time
from time import monotonic
from typing import Any, Callable

from agent.budget import RunBudget
from agent.config import AgentConfig
from agent.prompts import SYSTEM_PROMPT
from agent.retry import RetryPolicy, run_bounded, wait_backoff
from agent.state import Outcome, RunResult, State
from guardrails.permissions import PermissionGate, Principal
from guardrails.rate_limit import RateLimiter
from guardrails.validation import (
    CitationValidationError,
    InputValidationError,
    ToolAuthorizationError,
    TrustedContext,
    validate_answer,
    validate_text,
)
from llm.provider import DemoProvider, LegacyProviderAdapter
from memory.context import ContextBuilder
from memory.store import MemoryRepository, MemoryStore
from observability.audit import AuditLogger
from observability.tracing import TraceSink, trace
from tools.registry import TOOL_SPECS, execute, get_tool_definitions
from tools.search import extract_source_ids
from unified_llm import (
    LLMClient,
    Message,
    OpenRouterProvider,
    Provider,
    ProviderConfigError,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    ProviderTimeoutError,
)


def _build_default_provider(config: AgentConfig) -> tuple[Provider, str]:
    if config.mode == "live":
        if not config.live.live_enabled:
            raise ProviderConfigError(
                "Live mode is disabled in configuration (live.live_enabled = false)."
            )
        model = config.live.model or os.environ.get("OPENROUTER_MODEL", "").strip()
        if not model:
            raise ProviderConfigError(
                "Live mode requires an explicit model in config live.model or OPENROUTER_MODEL."
            )
        if config.live.max_spend_usd <= 0 or config.live.estimated_cost_per_1k_tokens_usd <= 0:
            raise ProviderConfigError(
                "Live mode requires positive spend and cost-estimate controls."
            )
        provider = OpenRouterProvider(
            model=model,
            default_timeout_seconds=config.live.per_call_timeout_seconds,
        )
        return provider, model

    provider = DemoProvider()
    return provider, "offline-test-double-v1"


def _resolve_provider(
    provider: Any,
    config: AgentConfig,
    state: State,
) -> tuple[Provider, str]:
    if provider is None:
        return _build_default_provider(config)
    if hasattr(provider, "complete"):
        model_name = (
            getattr(provider, "default_model", None)
            or config.live.model
            or "configured-provider"
        )
        return provider, model_name
    if hasattr(provider, "respond"):
        return LegacyProviderAdapter(provider, state), "legacy-test-double"
    raise TypeError("Provider must implement complete(request) or respond(state).")


def run_agent(
    question: Any,
    settings: dict[str, Any] | AgentConfig,
    *,
    provider: Any = None,
    memory: MemoryRepository | None = None,
    session_id: str = "default",
    principal: Principal | None = None,
    rate_limiter: RateLimiter | None = None,
    audit_logger: AuditLogger | None = None,
    clock: Callable[[], float] = monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    cancel_event: threading.Event | None = None,
    trace_sink: TraceSink | None = None,
) -> RunResult:
    config = settings if isinstance(settings, AgentConfig) else AgentConfig.from_dict(settings)
    limits = config.effective_limits()
    actor = principal or Principal()
    budget = RunBudget(
        run_budget_seconds=limits["run_budget_seconds"],
        per_call_timeout_seconds=limits["per_call_timeout_seconds"],
        mode=config.mode,
        max_tokens=limits["max_tokens"],
        max_spend_usd=config.live.max_spend_usd,
        estimated_cost_per_1k_tokens_usd=config.live.estimated_cost_per_1k_tokens_usd,
        clock=clock,
    )
    retry_policy = RetryPolicy(max_retries=limits["max_retries"])

    try:
        validated_question = validate_text(question, max_chars=config.max_input_chars)
    except InputValidationError:
        trace(
            "input_rejected",
            sink=trace_sink,
            prompt_version=config.prompt_version,
            outcome=Outcome.INVALID_INPUT.value,
            error_code="invalid_input",
        )
        return RunResult(
            answer="Input rejected.",
            outcome=Outcome.INVALID_INPUT,
            run_id="rejected",
            prompt_version=config.prompt_version,
            error_code="invalid_input",
        )

    state = State(
        question=validated_question,
        session_id=session_id,
        prompt_version=config.prompt_version,
    )

    if rate_limiter is not None:
        rate_key = f"{actor.tenant_id}:{actor.user_id}"
        if not rate_limiter.allow(rate_key):
            trace(
                "rate_limited",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                elapsed_ms=budget.elapsed_ms(),
                outcome=Outcome.LIMIT_EXHAUSTED.value,
                error_code="inbound_rate_limited",
            )
            if audit_logger is not None:
                audit_logger.record(
                    actor_id=actor.user_id,
                    tenant_id=actor.tenant_id,
                    action="agent.run",
                    outcome=Outcome.LIMIT_EXHAUSTED.value,
                    run_id=state.run_id,
                    error_code="inbound_rate_limited",
                )
            return RunResult(
                answer="Stopped: rate limit exceeded.",
                outcome=Outcome.LIMIT_EXHAUSTED,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                elapsed_ms=budget.elapsed_ms(),
                error_code="inbound_rate_limited",
            )

    memory_store: MemoryRepository = (
        memory
        if memory is not None
        else MemoryStore(max_messages=config.max_history_messages, clock=clock)
    )
    context_builder = ContextBuilder(
        system_prompt=SYSTEM_PROMPT,
        max_history_messages=config.max_history_messages,
    )
    state.messages = context_builder.build(
        validated_question,
        memory=memory_store,
        session_id=session_id,
        tenant_id=actor.tenant_id,
        user_id=actor.user_id,
    )

    try:
        active_provider, model_name = _resolve_provider(provider, config, state)
    except ProviderConfigError as exc:
        trace(
            "provider_config_error",
            sink=trace_sink,
            run_id=state.run_id,
            prompt_version=state.prompt_version,
            elapsed_ms=budget.elapsed_ms(),
            outcome=Outcome.PROVIDER_FAILURE.value,
            error_code=exc.code,
        )
        return RunResult(
            answer=f"Stopped: {exc}",
            outcome=Outcome.PROVIDER_FAILURE,
            run_id=state.run_id,
            prompt_version=state.prompt_version,
            elapsed_ms=budget.elapsed_ms(),
            error_code=exc.code,
        )

    client = LLMClient(
        active_provider,
        allow_cross_provider_fallback=config.live.allow_cross_provider_fallback,
    )
    gate = PermissionGate(
        allowed_tools=config.allowed_tools,
        tool_specs=TOOL_SPECS,
        context=TrustedContext(
            allowed_tools=frozenset(config.allowed_tools),
            session_id=session_id,
            mode=config.mode,
        ),
        principal=actor,
        max_query_chars=config.max_input_chars,
    )
    tool_defs = get_tool_definitions(config.allowed_tools)

    last_provider_name: str | None = getattr(active_provider, "provider_name", None)
    last_model_name: str | None = model_name
    last_request_id: str | None = None

    def _finish(
        answer: str,
        outcome: Outcome,
        *,
        steps: int,
        citations: tuple[str, ...] = (),
        error_code: str | None = None,
    ) -> RunResult:
        if audit_logger is not None:
            audit_logger.record(
                actor_id=actor.user_id,
                tenant_id=actor.tenant_id,
                action="agent.run",
                outcome=outcome.value,
                run_id=state.run_id,
                error_code=error_code,
            )
        return RunResult(
            answer=answer,
            outcome=outcome,
            run_id=state.run_id,
            prompt_version=state.prompt_version,
            citations=citations,
            steps=steps,
            attempts=state.attempts,
            elapsed_ms=budget.elapsed_ms(),
            usage=budget.total_usage,
            provider=last_provider_name,
            model=last_model_name,
            request_id=last_request_id,
            error_code=error_code,
        )

    for step in range(limits["max_steps"]):
        if cancel_event is not None and cancel_event.is_set():
            trace(
                "cancelled",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                outcome=Outcome.CANCELLED.value,
            )
            return _finish("Stopped: run cancelled.", Outcome.CANCELLED, steps=step, error_code="cancelled")

        if budget.is_expired():
            trace(
                "timeout",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                outcome=Outcome.TIMEOUT.value,
            )
            return _finish(
                "Stopped: run time budget exceeded.",
                Outcome.TIMEOUT,
                steps=step,
                error_code="deadline_exceeded",
            )

        if not budget.can_afford_call(state.messages):
            trace(
                "spend_limit_exceeded",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                outcome=Outcome.LIMIT_EXHAUSTED.value,
                error_code="spend_limit_exceeded",
            )
            return _finish(
                "Stopped: spend budget exceeded.",
                Outcome.LIMIT_EXHAUSTED,
                steps=step,
                error_code="spend_limit_exceeded",
            )

        response: ProviderResponse | None = None
        for attempt in range(retry_policy.max_retries + 1):
            if budget.is_expired():
                trace(
                    "timeout",
                    sink=trace_sink,
                    run_id=state.run_id,
                    prompt_version=state.prompt_version,
                    step=step,
                    attempt=attempt + 1,
                    elapsed_ms=budget.elapsed_ms(),
                    outcome=Outcome.TIMEOUT.value,
                )
                return _finish(
                    "Stopped: run time budget exceeded.",
                    Outcome.TIMEOUT,
                    steps=step,
                    error_code="deadline_exceeded",
                )

            call_timeout = budget.next_call_timeout()
            req = ProviderRequest(
                messages=tuple(state.messages),
                model=model_name,
                tools=tool_defs,
                timeout_seconds=call_timeout,
                max_output_tokens=limits["max_tokens"],
                parallel_tool_calls=False,
            )
            state.attempts += 1
            try:
                response = run_bounded(
                    lambda: client.complete(req),
                    timeout_seconds=call_timeout,
                    cancel_event=cancel_event,
                    clock=clock,
                )
                break
            except InterruptedError:
                trace(
                    "cancelled",
                    sink=trace_sink,
                    run_id=state.run_id,
                    prompt_version=state.prompt_version,
                    step=step,
                    attempt=attempt + 1,
                    elapsed_ms=budget.elapsed_ms(),
                    outcome=Outcome.CANCELLED.value,
                )
                return _finish("Stopped: run cancelled.", Outcome.CANCELLED, steps=step, error_code="cancelled")
            except (TimeoutError, ProviderTimeoutError):
                trace(
                    "provider_timeout",
                    sink=trace_sink,
                    run_id=state.run_id,
                    prompt_version=state.prompt_version,
                    step=step,
                    attempt=attempt + 1,
                    elapsed_ms=budget.elapsed_ms(),
                    outcome=Outcome.TIMEOUT.value,
                    error_code="provider_timeout",
                )
                return _finish(
                    "Stopped: provider call timed out.",
                    Outcome.TIMEOUT,
                    steps=step,
                    error_code="provider_timeout",
                )
            except ProviderError as exc:
                last_request_id = exc.request_id or last_request_id
                trace(
                    "provider_error",
                    sink=trace_sink,
                    run_id=state.run_id,
                    prompt_version=state.prompt_version,
                    step=step,
                    attempt=attempt + 1,
                    elapsed_ms=budget.elapsed_ms(),
                    provider=exc.provider or last_provider_name,
                    request_id=exc.request_id,
                    outcome=Outcome.PROVIDER_FAILURE.value,
                    error_code=exc.code,
                )
                if retry_policy.can_retry(exc, attempt):
                    remaining_after = budget.remaining_seconds()
                    if remaining_after <= 0:
                        return _finish(
                            "Stopped: run time budget exceeded.",
                            Outcome.TIMEOUT,
                            steps=step,
                            error_code="deadline_exceeded",
                        )
                    wait_time = retry_policy.compute_delay(exc, attempt, remaining_after)
                    if not wait_backoff(wait_time, cancel_event=cancel_event, sleep_fn=sleep_fn):
                        return _finish(
                            "Stopped: run cancelled.",
                            Outcome.CANCELLED,
                            steps=step,
                            error_code="cancelled",
                        )
                    continue
                return _finish(
                    "Stopped: provider request failed.",
                    Outcome.PROVIDER_FAILURE,
                    steps=step,
                    error_code=exc.code,
                )
            except Exception:
                trace(
                    "provider_unexpected_error",
                    sink=trace_sink,
                    run_id=state.run_id,
                    prompt_version=state.prompt_version,
                    step=step,
                    attempt=attempt + 1,
                    elapsed_ms=budget.elapsed_ms(),
                    provider=last_provider_name,
                    outcome=Outcome.PROVIDER_FAILURE.value,
                    error_code="unexpected_provider_error",
                )
                return _finish(
                    "Stopped: provider request failed.",
                    Outcome.PROVIDER_FAILURE,
                    steps=step,
                    error_code="unexpected_provider_error",
                )

        assert response is not None
        last_provider_name = response.provider
        last_model_name = response.model
        last_request_id = response.request_id
        budget.record_response(response, state.messages)

        if response.text is not None:
            try:
                clean_answer, citations, is_missing = validate_answer(
                    response.text,
                    state.retrieved_ids,
                    max_output_chars=limits["max_output_chars"],
                )
            except CitationValidationError:
                trace(
                    "citation_rejected",
                    sink=trace_sink,
                    run_id=state.run_id,
                    prompt_version=state.prompt_version,
                    step=step,
                    elapsed_ms=budget.elapsed_ms(),
                    provider=last_provider_name,
                    model=last_model_name,
                    request_id=last_request_id,
                    usage=budget.total_usage.to_metadata(),
                    outcome=Outcome.PROVIDER_FAILURE.value,
                    error_code="invalid_citation",
                )
                return _finish(
                    "Stopped: response failed citation validation.",
                    Outcome.PROVIDER_FAILURE,
                    steps=step + 1,
                    error_code="invalid_citation",
                )

            if (cancel_event is not None and cancel_event.is_set()) or budget.is_expired():
                late_outcome = Outcome.TIMEOUT if budget.is_expired() else Outcome.CANCELLED
                return _finish(
                    "Stopped: run time budget exceeded.",
                    late_outcome,
                    steps=step + 1,
                    error_code="late_completion_discarded",
                )

            outcome = Outcome.MISSING_EVIDENCE if is_missing else Outcome.SUCCESS
            state.messages.append(Message(role="assistant", content=clean_answer))
            memory_store.record_exchange(
                validated_question,
                clean_answer,
                session_id=session_id,
                tenant_id=actor.tenant_id,
                user_id=actor.user_id,
            )
            trace(
                "complete",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                outcome=outcome.value,
                provider=last_provider_name,
                model=last_model_name,
                request_id=last_request_id,
                usage=budget.total_usage.to_metadata(),
            )
            return _finish(clean_answer, outcome, steps=step + 1, citations=citations)

        if len(response.tool_calls) != 1:
            trace(
                "tool_batch_denied",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                provider=last_provider_name,
                model=last_model_name,
                request_id=last_request_id,
                outcome=Outcome.DENIAL.value,
                error_code="multiple_tool_calls_denied",
            )
            return _finish(
                "Stopped: multiple tool calls per turn are not allowed.",
                Outcome.DENIAL,
                steps=step + 1,
                error_code="multiple_tool_calls_denied",
            )

        call = response.tool_calls[0]
        try:
            validated_args = gate.authorize(call.name, call.arguments)
        except ToolAuthorizationError:
            trace(
                "tool_denied",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                tool_name=call.name,
                provider=last_provider_name,
                model=last_model_name,
                request_id=last_request_id,
                outcome=Outcome.DENIAL.value,
                error_code="tool_denied",
            )
            return _finish(
                "Stopped: tool call denied.",
                Outcome.DENIAL,
                steps=step + 1,
                error_code="tool_denied",
            )

        if state.tool_calls_made >= limits["max_tool_calls"]:
            trace(
                "tool_limit_reached",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                tool_name=call.name,
                outcome=Outcome.LIMIT_EXHAUSTED.value,
                error_code="tool_limit_reached",
            )
            return _finish(
                "Stopped: step limit reached.",
                Outcome.LIMIT_EXHAUSTED,
                steps=step + 1,
                error_code="tool_limit_reached",
            )

        call_key = (call.name, json.dumps(validated_args, sort_keys=True, ensure_ascii=False))
        state.call_counts[call_key] = state.call_counts.get(call_key, 0) + 1
        if state.call_counts[call_key] > limits["max_repeated_tool_calls"]:
            msg = (
                "Stopped: step limit reached."
                if step == limits["max_steps"] - 1
                else "Stopped: repeated tool call limit reached."
            )
            trace(
                "repeated_tool_call_stopped",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                tool_name=call.name,
                outcome=Outcome.LIMIT_EXHAUSTED.value,
                error_code="repeated_tool_call",
            )
            return _finish(
                msg,
                Outcome.LIMIT_EXHAUSTED,
                steps=step + 1,
                error_code="repeated_tool_call",
            )

        if budget.is_expired():
            trace(
                "timeout",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                tool_name=call.name,
                outcome=Outcome.TIMEOUT.value,
            )
            return _finish(
                "Stopped: run time budget exceeded.",
                Outcome.TIMEOUT,
                steps=step + 1,
                error_code="deadline_exceeded",
            )

        tool_timeout = budget.next_call_timeout()
        try:
            tool_output = run_bounded(
                lambda: execute(call.name, validated_args),
                timeout_seconds=tool_timeout,
                cancel_event=cancel_event,
                clock=clock,
            )
        except InterruptedError:
            trace(
                "cancelled",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                tool_name=call.name,
                outcome=Outcome.CANCELLED.value,
            )
            return _finish("Stopped: run cancelled.", Outcome.CANCELLED, steps=step + 1, error_code="cancelled")
        except TimeoutError:
            trace(
                "tool_timeout",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                tool_name=call.name,
                outcome=Outcome.TIMEOUT.value,
                error_code="tool_timeout",
            )
            return _finish(
                "Stopped: tool execution timed out.",
                Outcome.TIMEOUT,
                steps=step + 1,
                error_code="tool_timeout",
            )
        except Exception:
            trace(
                "tool_error",
                sink=trace_sink,
                run_id=state.run_id,
                prompt_version=state.prompt_version,
                step=step,
                elapsed_ms=budget.elapsed_ms(),
                tool_name=call.name,
                outcome=Outcome.PROVIDER_FAILURE.value,
                error_code="tool_execution_error",
            )
            return _finish(
                "Stopped: tool execution failed.",
                Outcome.PROVIDER_FAILURE,
                steps=step + 1,
                error_code="tool_execution_error",
            )

        state.tool_calls_made += 1
        state.tool_result = tool_output
        state.retrieved_ids.update(extract_source_ids(tool_output))
        state.messages.append(Message(role="assistant", tool_calls=(call,)))
        state.messages.append(
            Message(
                role="tool",
                tool_call_id=call.id,
                name=call.name,
                content=tool_output,
            )
        )
        trace(
            "tool_complete",
            sink=trace_sink,
            run_id=state.run_id,
            prompt_version=state.prompt_version,
            step=step,
            elapsed_ms=budget.elapsed_ms(),
            tool_name=call.name,
            provider=last_provider_name,
            model=last_model_name,
            request_id=last_request_id,
        )

    trace(
        "step_limit_reached",
        sink=trace_sink,
        run_id=state.run_id,
        prompt_version=state.prompt_version,
        step=limits["max_steps"],
        elapsed_ms=budget.elapsed_ms(),
        outcome=Outcome.LIMIT_EXHAUSTED.value,
        error_code="step_limit_reached",
    )
    return _finish(
        "Stopped: step limit reached.",
        Outcome.LIMIT_EXHAUSTED,
        steps=limits["max_steps"],
        error_code="step_limit_reached",
    )


def run(
    question: Any,
    settings: dict[str, Any] | AgentConfig,
    provider: Any = None,
    memory: MemoryRepository | None = None,
    *,
    session_id: str = "default",
) -> str:
    """Backwards-compatible string-returning entry point."""
    result = run_agent(
        question,
        settings,
        provider=provider,
        memory=memory,
        session_id=session_id,
    )
    if result.outcome == Outcome.INVALID_INPUT:
        raise InputValidationError(result.answer)
    if result.outcome == Outcome.DENIAL:
        raise ToolAuthorizationError(result.answer)
    return result.answer

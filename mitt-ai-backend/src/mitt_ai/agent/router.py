from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from mitt_ai.agent.state import IntentType

_REMINDER_RE = re.compile(
    r"\bremind me\s+(?:in\s+(\d+)\s*(?:min|mins|minutes?)|at\s+([01]?\d|2[0-3]):([0-5]\d))\s*(?:to\s+)?(.+)$",
    re.IGNORECASE,
)
_LIST_TASKS_RE = re.compile(
    r"\b(?:list|show|what are)\s+(?:my\s+)?tasks\b|បង្ហាញការងារ", re.IGNORECASE
)
_DAILY_PLAN_RE = re.compile(
    r"\b(?:plan my day|daily plan|what(?:'s| is) on my schedule|today(?:'s)? plan)\b|ផែនការថ្ងៃនេះ",
    re.IGNORECASE,
)
_FORGET_RE = re.compile(r"^\s*(?:forget|delete memory)\s+(.+)$", re.IGNORECASE)
_REMEMBER_RE = re.compile(r"^\s*(?:remember(?:\s+that)?|save memory)\s+(.+)$", re.IGNORECASE)
_LIST_MEMORY_RE = re.compile(
    r"\b(?:list|show|what do you remember)\s+(?:my\s+)?memor(?:y|ies)\b", re.IGNORECASE
)
_COMPLETE_TASK_RE = re.compile(
    r"^\s*(?:complete|finish|mark done|done with)\s+task\b", re.IGNORECASE
)
_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank you|ok|okay|good morning|good afternoon|good evening|សួស្តី|អរគុណ)[!.\s]*$",
    re.IGNORECASE,
)
_COMPLEX_CUES_RE = re.compile(
    r"\b(?:plan my week|weekly plan|prioritize|compare|trade-?offs?|break down|step by step|"
    r"reorganize|analyze|strategy|roadmap|multi-step|and then|also remind me|after that)\b",
    re.IGNORECASE,
)
_ADVICE_RE = re.compile(
    r"\b(?:what should i do|any advice|help me decide|how should i|suggest|recommend)\b|"
    r"គួរធ្វើដូចម្តេច|ជួយណែនាំ",
    re.IGNORECASE,
)
_EMOTION_RE = re.compile(
    r"\b(?:tired|exhausted|stressed|overwhelmed|anxious|frustrated|sad|just want to talk|just venting)\b|"
    r"ហត់|តានតឹង|ពិបាកចិត្ត",
    re.IGNORECASE,
)

_FAST_INTENTS: frozenset[IntentType] = frozenset(
    {
        IntentType.LIST_TASKS,
        IntentType.COMPLETE_TASK,
        IntentType.CREATE_REMINDER,
        IntentType.SAVE_MEMORY,
        IntentType.LIST_MEMORY,
        IntentType.FORGET_MEMORY,
        IntentType.PROFILE_UPDATE,
    }
)


class ExecutionPath(StrEnum):
    FAST_PATH = "fast_path"
    STANDARD_PATH = "standard_path"
    COMPLEX_PATH = "complex_path"


@dataclass(frozen=True)
class RouteDecision:
    path: ExecutionPath
    intent: IntentType
    reason: str
    requires_llm: bool
    requires_context: bool
    estimated_max_steps: int


def infer_intent_deterministic(text: str) -> IntentType:
    """Classify common intents deterministically without invoking an LLM."""
    cleaned = text.strip()
    if _REMEMBER_RE.match(cleaned):
        return IntentType.SAVE_MEMORY
    if _FORGET_RE.match(cleaned):
        return IntentType.FORGET_MEMORY
    if _LIST_MEMORY_RE.search(cleaned):
        return IntentType.LIST_MEMORY
    if _DAILY_PLAN_RE.search(cleaned):
        return IntentType.DAILY_PLANNING
    if _REMINDER_RE.search(cleaned):
        return IntentType.CREATE_REMINDER
    if _LIST_TASKS_RE.search(cleaned):
        return IntentType.LIST_TASKS
    if _COMPLETE_TASK_RE.match(cleaned):
        return IntentType.COMPLETE_TASK
    if _ADVICE_RE.search(cleaned):
        return IntentType.ADVICE_REQUEST
    if _EMOTION_RE.search(cleaned):
        return IntentType.EMOTIONAL_LISTENING
    return IntentType.GENERAL_CHAT


def route_execution(
    text: str,
    intent: IntentType | None = None,
    *,
    is_command: bool = False,
    is_confirmed_action: bool = False,
) -> RouteDecision:
    """Deterministically route a request to FAST_PATH, STANDARD_PATH, or COMPLEX_PATH."""
    cleaned = text.strip()
    resolved_intent = intent if intent is not None else infer_intent_deterministic(cleaned)

    if is_command or cleaned.startswith("/"):
        return RouteDecision(
            path=ExecutionPath.FAST_PATH,
            intent=resolved_intent,
            reason="explicit_command",
            requires_llm=False,
            requires_context=False,
            estimated_max_steps=2,
        )

    if is_confirmed_action:
        return RouteDecision(
            path=ExecutionPath.FAST_PATH,
            intent=resolved_intent,
            reason="confirmed_action",
            requires_llm=False,
            requires_context=False,
            estimated_max_steps=2,
        )

    if _GREETING_RE.match(cleaned) and resolved_intent == IntentType.GENERAL_CHAT:
        return RouteDecision(
            path=ExecutionPath.FAST_PATH,
            intent=resolved_intent,
            reason="simple_greeting",
            requires_llm=False,
            requires_context=False,
            estimated_max_steps=1,
        )

    if resolved_intent in _FAST_INTENTS and not _COMPLEX_CUES_RE.search(cleaned):
        return RouteDecision(
            path=ExecutionPath.FAST_PATH,
            intent=resolved_intent,
            reason=f"deterministic_intent:{resolved_intent.value}",
            requires_llm=False,
            requires_context=resolved_intent in {IntentType.LIST_TASKS, IntentType.LIST_MEMORY},
            estimated_max_steps=2,
        )

    clause_count = len([part for part in re.split(r"[.;?\n]+", cleaned) if part.strip()])
    has_complex_cues = bool(_COMPLEX_CUES_RE.search(cleaned))
    if (
        has_complex_cues
        or len(cleaned) >= 240
        or clause_count >= 3
        or (resolved_intent == IntentType.DAILY_PLANNING and len(cleaned) >= 80)
    ):
        return RouteDecision(
            path=ExecutionPath.COMPLEX_PATH,
            intent=resolved_intent,
            reason="multi_step_or_complex_reasoning",
            requires_llm=True,
            requires_context=True,
            estimated_max_steps=6,
        )

    return RouteDecision(
        path=ExecutionPath.STANDARD_PATH,
        intent=resolved_intent,
        reason=f"standard_intent:{resolved_intent.value}",
        requires_llm=resolved_intent not in {IntentType.DAILY_PLANNING},
        requires_context=True,
        estimated_max_steps=4,
    )

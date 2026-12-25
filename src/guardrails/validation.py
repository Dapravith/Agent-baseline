from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Collection, Mapping

from agent.prompts import MISSING_EVIDENCE_RESPONSE

_BRACKET_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+)\]")


class InputValidationError(ValueError):
    pass


class ToolAuthorizationError(ValueError):
    pass


class CitationValidationError(ValueError):
    pass


@dataclass(frozen=True)
class TrustedContext:
    allowed_tools: frozenset[str]
    session_id: str = "default"
    mode: str = "offline"


def validate_text(text: Any, *, max_chars: int = 500) -> str:
    if not isinstance(text, str) or not text.strip():
        raise InputValidationError("Text must not be empty.")
    if len(text) > max_chars:
        raise InputValidationError(f"Text must be {max_chars} characters or fewer.")
    return text.strip()


def validate_call(
    name: Any,
    arguments: Any,
    allowed: Collection[str],
    *,
    registry: Mapping[str, Any] | None = None,
    context: TrustedContext | None = None,
    max_query_chars: int = 500,
) -> dict[str, str]:
    if not isinstance(name, str) or name not in allowed:
        raise ToolAuthorizationError("Tool is not allowed.")
    if context is not None and name not in context.allowed_tools:
        raise ToolAuthorizationError("Tool is not permitted in trusted context.")
    if registry is not None and name not in registry:
        raise ToolAuthorizationError("Tool is not registered.")
    if name != "search_docs":
        raise ToolAuthorizationError("Tool has no approved schema.")
    if not isinstance(arguments, dict):
        raise ToolAuthorizationError("Arguments must be an object.")
    if set(arguments.keys()) != {"query"}:
        raise ToolAuthorizationError("Only a single 'query' argument is accepted.")
    raw_query = arguments["query"]
    if not isinstance(raw_query, str):
        raise ToolAuthorizationError("Argument 'query' must be a string.")
    try:
        validated_query = validate_text(raw_query, max_chars=max_query_chars)
    except ValueError as exc:
        raise ToolAuthorizationError(str(exc)) from exc
    return {"query": validated_query}


def extract_citations(answer: str) -> tuple[str, ...]:
    seen: list[str] = []
    for match in _BRACKET_CITATION_RE.findall(answer):
        if match not in seen:
            seen.append(match)
    return tuple(seen)


def validate_answer(
    answer: str,
    retrieved_ids: set[str],
    *,
    max_output_chars: int = 2000,
) -> tuple[str, tuple[str, ...], bool]:
    """Validate answer citations against retrieved source IDs.

    Returns ``(clean_answer, citations, is_missing_evidence)``.
    Note: Validating source IDs prevents fabricated citations, but does not
    guarantee factual accuracy; factual support is evaluated separately.
    """
    if not isinstance(answer, str) or not answer.strip():
        raise CitationValidationError("Answer must be a non-empty string.")
    cleaned = answer.strip()
    if len(cleaned) > max_output_chars:
        cleaned = cleaned[: max_output_chars - 3] + "..."

    citations = extract_citations(cleaned)
    fabricated = [cid for cid in citations if cid not in retrieved_ids]
    if fabricated:
        raise CitationValidationError(
            f"Answer cited unretrieved source ID(s): {', '.join(fabricated)}."
        )

    is_abstention = MISSING_EVIDENCE_RESPONSE.lower() in cleaned.lower()
    if not retrieved_ids:
        if is_abstention:
            return MISSING_EVIDENCE_RESPONSE, (), True
        return MISSING_EVIDENCE_RESPONSE, (), True

    if is_abstention and not citations:
        return MISSING_EVIDENCE_RESPONSE, (), True

    if not citations:
        raise CitationValidationError("Answer omitted required citation from retrieved sources.")

    return cleaned, citations, False

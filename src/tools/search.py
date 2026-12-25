from __future__ import annotations

import re
from typing import Mapping

from agent.prompts import MISSING_EVIDENCE_RESPONSE

MAX_SNIPPET_CHARS = 400

NOTES: dict[str, dict[str, str]] = {
    "agent": {
        "en": "An agent uses a model and approved tools to work toward a goal.",
        "km": "ភ្នាក់ងារ AI ប្រើប្រាស់ម៉ូដែល និងឧបករណ៍ដែលបានអនុម័ត ដើម្បីធ្វើការឆ្ពោះទៅរកគោលដៅមួយ។",
    },
    "memory": {
        "en": "Memory stores selected conversation context.",
        "km": "មេម៉ូរីរក្សាទុកបរិបទសន្ទនាដែលបានជ្រើសរើស។",
    },
    "evals": {
        "en": "Evals measure agent response quality.",
        "km": "ការវាយតម្លៃវាស់វែងគុណភាពចម្លើយរបស់ភ្នាក់ងារ។",
    },
}

TOPIC_ALIASES: dict[str, tuple[str, ...]] = {
    "agent": ("agent", "agents", "ភ្នាក់ងារ"),
    "memory": ("memory", "memories", "មេម៉ូរី", "អង្គចងចាំ"),
    "evals": ("eval", "evals", "evaluation", "evaluations", "ការវាយតម្លៃ"),
}

_KHMER_RANGE_RE = re.compile(r"[\u1780-\u17ff]")
_LATIN_WORD_RE = re.compile(r"[a-z]+")
_SOURCE_ID_RE = re.compile(r"\[(notes/[a-z0-9_-]+)\]")


def _contains_khmer(text: str) -> bool:
    return bool(_KHMER_RANGE_RE.search(text))


def _contains_latin(text: str) -> bool:
    return bool(_LATIN_WORD_RE.search(text.lower()))


def extract_source_ids(text: str) -> set[str]:
    return set(_SOURCE_ID_RE.findall(text))


def _bounded(snippet: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    if len(snippet) <= limit:
        return snippet
    return snippet[: limit - 3] + "..."


def search_docs(
    query: str,
    *,
    notes: Mapping[str, Mapping[str, str]] | None = None,
) -> str:
    """Search approved in-memory note fixtures using English words and curated Khmer aliases."""
    source_notes = notes if notes is not None else NOTES
    lowered = query.lower()
    latin_words = set(_LATIN_WORD_RE.findall(lowered))
    has_khmer = _contains_khmer(query)
    has_latin = _contains_latin(query)

    matches: list[str] = []
    for topic, localized in source_notes.items():
        aliases = TOPIC_ALIASES.get(topic, (topic,))
        matched = False
        for alias in aliases:
            if _contains_khmer(alias):
                if alias in query:
                    matched = True
                    break
            elif alias in latin_words:
                matched = True
                break
        if not matched:
            continue

        en_text = localized.get("en", "")
        km_text = localized.get("km", "")
        if has_khmer and not has_latin and km_text:
            body = km_text
        elif has_khmer and has_latin and en_text and km_text:
            body = f"{en_text} ({km_text})"
        else:
            body = en_text or km_text
        matches.append(_bounded(f"[notes/{topic}] {body}"))

    return "\n".join(matches) or MISSING_EVIDENCE_RESPONSE

from __future__ import annotations

import re
from dataclasses import dataclass

_KHMER_RE = re.compile(r"[\u1780-\u17ff]")

_EMOTION_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tired", re.compile(r"\b(?:tired|exhausted|drained|sleepy|burn(?:ed|t)\s*out)\b|ហត់|អស់កម្លាំង", re.IGNORECASE)),
    ("stressed", re.compile(r"\b(?:stressed|overwhelmed|anxious|pressure|rough day|hard day)\b|តានតឹង|ពិបាកចិត្ត", re.IGNORECASE)),
    ("discouraged", re.compile(r"\b(?:frustrated|stuck|sad|upset|down)\b|ធុញថប់|សោកសៅ", re.IGNORECASE)),
    ("positive", re.compile(r"\b(?:excited|happy|relieved|great day|proud)\b|សប្បាយចិត្ត", re.IGNORECASE)),
)

_LISTEN_ONLY_RE = re.compile(
    r"\b(?:just want to talk|just venting|don't need advice|no advice|just listen|no tasks?)\b|"
    r"គ្រាន់តែចង់និយាយ|គ្រាន់តែចង់បញ្ចេញ",
    re.IGNORECASE,
)

_ADVICE_RE = re.compile(
    r"\b(?:what should i do|any advice|help me decide|how should i|suggest|recommend)\b|"
    r"គួរធ្វើដូចម្តេច|ជួយណែនាំ",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EmotionalAssessment:
    """Ephemeral turn-level emotional assessment. Never persisted to storage."""

    cue: str | None
    mode: str  # "listening" | "advice" | "neutral"
    language: str  # "en" | "km" | "mixed"
    acknowledgement: str


def detect_language(text: str) -> str:
    has_km = bool(_KHMER_RE.search(text))
    has_en = bool(re.search(r"[A-Za-z]", text))
    if has_km and has_en:
        return "mixed"
    if has_km:
        return "km"
    return "en"


def assess_emotion(text: str, *, preferred_language: str = "en") -> EmotionalAssessment:
    detected_lang = detect_language(text)
    reply_lang = detected_lang if detected_lang in {"en", "km"} else preferred_language

    matched_cue: str | None = None
    for label, pattern in _EMOTION_CUES:
        if pattern.search(text):
            matched_cue = label
            break

    if _LISTEN_ONLY_RE.search(text):
        mode = "listening"
    elif _ADVICE_RE.search(text):
        mode = "advice"
    elif matched_cue in {"tired", "stressed", "discouraged"}:
        mode = "listening"
    else:
        mode = "neutral"

    acknowledgement = _build_acknowledgement(matched_cue, mode=mode, lang=reply_lang)
    return EmotionalAssessment(
        cue=matched_cue,
        mode=mode,
        language=detected_lang,
        acknowledgement=acknowledgement,
    )


def _build_acknowledgement(cue: str | None, *, mode: str, lang: str) -> str:
    if cue is None:
        return ""
    if lang == "km":
        if cue == "tired":
            return "ស្តាប់ទៅអ្នកហត់ណាស់ សូមសម្រាកផង។"
        if cue in {"stressed", "discouraged"}:
            return "ខ្ញុំយល់ថាថ្ងៃនេះតានតឹងសម្រាប់អ្នក។ ខ្ញុំនៅទីនេះដើម្បីស្តាប់។"
        if cue == "positive":
            return "រីករាយណាស់ដែលបានឮដំណឹងល្អនេះ។"
        return ""

    if cue == "tired":
        return "It sounds like you're tired—take care of yourself."
    if cue == "stressed":
        return "That sounds stressful—take a breath, I'm here to help at your pace."
    if cue == "discouraged":
        return "That sounds frustrating—I'm here to listen."
    if cue == "positive":
        return "Glad to hear things are going well."
    return ""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    from unified_llm import (
        LLMClient,
        Message,
        Provider,
        ProviderCapabilities,
        ProviderRequest,
        ProviderResponse,
        Usage,
    )
except ModuleNotFoundError:
    SDK_SRC = Path(__file__).resolve().parents[3] / "packages" / "unified_llm" / "src"
    if str(SDK_SRC) not in sys.path:
        sys.path.insert(0, str(SDK_SRC))
    from unified_llm import (
        LLMClient,
        Message,
        Provider,
        ProviderCapabilities,
        ProviderRequest,
        ProviderResponse,
        Usage,
    )

from mitt_ai.models import DraftOutcome, TaskDraft

PHNOM_PENH_TZ = ZoneInfo("Asia/Phnom_Penh")

_ACTION_RE = re.compile(
    r"\b(?:need to|have to|must|should|remind me to|plan to)\s+([^.?!]+)",
    re.IGNORECASE,
)
_VENT_ONLY_PATTERNS = (
    re.compile(r"\bjust want to talk\b", re.IGNORECASE),
    re.compile(r"\bjust venting\b", re.IGNORECASE),
    re.compile(r"\bno tasks?\b", re.IGNORECASE),
)
_TIRED_RE = re.compile(r"\b(?:tired|exhausted|drained|rough day)\b", re.IGNORECASE)


class OfflineMittProvider:
    """Deterministic offline test double for MITT AI task drafting."""

    provider_name = "mitt-offline-test-double"
    capabilities = ProviderCapabilities(
        supports_tools=False,
        supports_parallel_tool_calls=False,
        supports_json_mode=True,
    )

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        payload = json.loads(request.messages[-1].content or "{}")
        user_text: str = payload["user_text"]
        local_date = date.fromisoformat(payload["local_date"])

        if any(p.search(user_text) for p in _VENT_ONLY_PATTERNS):
            body = {
                "acknowledgement": "It sounds like you've had a heavy day—I'm here to listen.",
                "proposed_task": None,
            }
            return ProviderResponse(
                provider=self.provider_name,
                model=request.model,
                finish_reason="stop",
                request_id="mitt-draft-1",
                usage=Usage.unknown(),
                text=json.dumps(body),
            )

        match = _ACTION_RE.search(user_text)
        if not match:
            ack = (
                "It sounds like you're tired—take care of yourself. I'm here if you just want to talk."
                if _TIRED_RE.search(user_text)
                else "Thanks for sharing. Let me know if you want to draft a task."
            )
            return ProviderResponse(
                provider=self.provider_name,
                model=request.model,
                finish_reason="stop",
                request_id="mitt-draft-2",
                usage=Usage.unknown(),
                text=json.dumps({"acknowledgement": ack, "proposed_task": None}),
            )

        raw_action = match.group(1).strip().rstrip(".?!")
        title = raw_action[0].upper() + raw_action[1:] if raw_action else raw_action

        due_date: str | None = None
        if re.search(r"\btomorrow\b", user_text, re.IGNORECASE):
            due_date = (local_date + timedelta(days=1)).isoformat()
        elif re.search(r"\btoday\b", user_text, re.IGNORECASE):
            due_date = local_date.isoformat()

        ack = (
            "It sounds like you're tired—take it easy."
            if _TIRED_RE.search(user_text)
            else "Got it."
        )
        draft_body: dict[str, object] = {
            "acknowledgement": ack,
            "proposed_task": {
                "title": title,
                "due_date": due_date,
                "due_time": None,
                "priority": None,
            },
        }
        return ProviderResponse(
            provider=self.provider_name,
            model=request.model,
            finish_reason="stop",
            request_id="mitt-draft-3",
            usage=Usage.unknown(),
            text=json.dumps(draft_body),
        )


def draft_task(
    user_text: str,
    *,
    now_fn: Callable[[], datetime] | None = None,
    provider: Provider | None = None,
    model: str = "mitt-offline-test-double-v1",
) -> DraftOutcome:
    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError("Input message must not be empty.")

    now_local = (now_fn() if now_fn is not None else datetime.now(PHNOM_PENH_TZ)).astimezone(
        PHNOM_PENH_TZ
    )
    client = LLMClient(provider or OfflineMittProvider())
    req = ProviderRequest(
        model=model,
        messages=(
            Message(
                role="system",
                content=(
                    "Extract a draft-only task when the user mentions an action item. "
                    "Never invent time or priority. Never persist emotions. "
                    "Return proposed_task=null if the user only wants to talk."
                ),
            ),
            Message(
                role="user",
                content=json.dumps(
                    {
                        "user_text": user_text.strip(),
                        "local_date": now_local.date().isoformat(),
                        "timezone": "Asia/Phnom_Penh",
                    },
                    ensure_ascii=False,
                ),
            ),
        ),
        require_json=True,
        max_output_tokens=256,
    )
    resp = client.complete(req)
    parsed = json.loads(resp.text or "{}")
    ack = str(parsed.get("acknowledgement", "")).strip()
    raw_task = parsed.get("proposed_task")
    if not isinstance(raw_task, dict):
        return DraftOutcome(
            reply_text=ack or "I'm here to listen.",
            proposed_task=None,
            requires_confirmation=False,
            saved=False,
        )

    draft = TaskDraft(
        title=str(raw_task["title"]).strip(),
        due_date=raw_task.get("due_date"),
        due_time=None,
        priority=None,
        draft_only=True,
    )
    date_part = f" on {draft.due_date}" if draft.due_date else ""
    reply = (
        f'{ack} I drafted a task: "{draft.title}"{date_part} '
        "(no time or priority set). Would you like me to save this task?"
    ).strip()
    return DraftOutcome(
        reply_text=reply,
        proposed_task=draft,
        requires_confirmation=True,
        saved=False,
    )

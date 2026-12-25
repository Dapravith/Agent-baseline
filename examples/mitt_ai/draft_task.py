"""MITT AI local draft-only task example.

Demonstrates applying the bounded agent + unified_llm design to a personal
assistant flow without creating any real task or persisting inferred emotions.

Future write-path requirements (NOT implemented in this draft-only example):
1. User-scoped approval: verify authenticated user_id owns the pending draft.
2. Exact-action binding: bind approval token to SHA-256 of canonical action payload
   (title, due_date, due_time, priority) so edits invalidate prior approval.
3. Short expiry: expire pending approval tokens (e.g., 5 minutes).
4. Idempotency: require a client/action idempotency key so retries never duplicate tasks.
5. Audit evidence: log actor, action hash, approval timestamp, and outcome without raw PII.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
import sys
from typing import Callable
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
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "packages" / "unified_llm" / "src"))
    from unified_llm import (
        LLMClient,
        Message,
        Provider,
        ProviderCapabilities,
        ProviderRequest,
        ProviderResponse,
        Usage,
    )

PHNOM_PENH_TZ = ZoneInfo("Asia/Phnom_Penh")

_ACTION_PATTERNS = (
    re.compile(r"\b(?:need to|have to|must|should|remind me to|plan to)\s+([^.?!]+)", re.IGNORECASE),
)
_VENT_ONLY_PATTERNS = (
    re.compile(r"\bjust want to talk\b", re.IGNORECASE),
    re.compile(r"\bjust venting\b", re.IGNORECASE),
    re.compile(r"\bno tasks?\b", re.IGNORECASE),
)
_TIRED_RE = re.compile(r"\b(?:tired|exhausted|drained|rough day)\b", re.IGNORECASE)


@dataclass(frozen=True)
class TaskDraft:
    title: str
    due_date: str | None = None
    due_time: str | None = None
    priority: str | None = None
    draft_only: bool = True


@dataclass(frozen=True)
class MittDraftResponse:
    reply_text: str
    proposed_task: TaskDraft | None
    requires_confirmation: bool
    saved: bool = False


class OfflineMittDraftProvider:
    """Deterministic offline test double for MITT AI draft-only task extraction."""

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
            result = {
                "acknowledgement": "It sounds like you've had a heavy day—I'm here to listen.",
                "proposed_task": None,
            }
            return ProviderResponse(
                provider=self.provider_name,
                model=request.model,
                finish_reason="stop",
                request_id="mitt-offline-1",
                usage=Usage.unknown(),
                text=json.dumps(result),
            )

        action_match = None
        for pattern in _ACTION_PATTERNS:
            action_match = pattern.search(user_text)
            if action_match:
                break

        if not action_match:
            ack = (
                "It sounds like you're tired—take care of yourself. I'm here if you just want to talk."
                if _TIRED_RE.search(user_text)
                else "Thanks for sharing. Let me know if you want to turn anything into a task."
            )
            return ProviderResponse(
                provider=self.provider_name,
                model=request.model,
                finish_reason="stop",
                request_id="mitt-offline-2",
                usage=Usage.unknown(),
                text=json.dumps({"acknowledgement": ack, "proposed_task": None}),
            )

        raw_action = action_match.group(1).strip().rstrip(".?!")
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
        result = {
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
            request_id="mitt-offline-3",
            usage=Usage.unknown(),
            text=json.dumps(result),
        )


def draft_task_from_message(
    user_text: str,
    *,
    now_fn: Callable[[], datetime] | None = None,
    provider: Provider | None = None,
    model: str = "mitt-offline-test-double-v1",
) -> MittDraftResponse:
    """Draft a task locally without saving or persisting inferred emotions."""
    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError("Input message must not be empty.")

    current_dt = (now_fn() if now_fn is not None else datetime.now(PHNOM_PENH_TZ)).astimezone(
        PHNOM_PENH_TZ
    )
    local_date_str = current_dt.date().isoformat()

    client = LLMClient(provider or OfflineMittDraftProvider())
    req = ProviderRequest(
        model=model,
        messages=(
            Message(
                role="system",
                content=(
                    "Extract a draft-only task if the user states a clear action item. "
                    "Never invent time or priority. Never persist emotions. "
                    "If the user only wants to talk, return proposed_task as null."
                ),
            ),
            Message(
                role="user",
                content=json.dumps(
                    {
                        "user_text": user_text.strip(),
                        "local_date": local_date_str,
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
        return MittDraftResponse(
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
        f"{ack} I drafted a task: \"{draft.title}\"{date_part} "
        f"(no time or priority set). Would you like me to save this task?"
    ).strip()
    return MittDraftResponse(
        reply_text=reply,
        proposed_task=draft,
        requires_confirmation=True,
        saved=False,
    )


if __name__ == "__main__":
    sample = " ".join(sys.argv[1:]) or "I'm tired. Tomorrow I need to review BPC payment integration."
    fixed_clock = lambda: datetime(2026, 12, 25, 9, 0, tzinfo=PHNOM_PENH_TZ)
    outcome = draft_task_from_message(sample, now_fn=fixed_clock)
    print(outcome.reply_text)
    if outcome.proposed_task is not None:
        print(
            json.dumps(
                {
                    "draft_only": outcome.proposed_task.draft_only,
                    "saved": outcome.saved,
                    "title": outcome.proposed_task.title,
                    "due_date": outcome.proposed_task.due_date,
                    "due_time": outcome.proposed_task.due_time,
                    "priority": outcome.proposed_task.priority,
                },
                indent=2,
            )
        )

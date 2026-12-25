from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class IntentType(StrEnum):
    CREATE_TASK = "create_task"
    LIST_TASKS = "list_tasks"
    COMPLETE_TASK = "complete_task"
    DAILY_PLANNING = "daily_planning"
    CREATE_REMINDER = "create_reminder"
    SAVE_MEMORY = "save_memory"
    LIST_MEMORY = "list_memory"
    FORGET_MEMORY = "forget_memory"
    PROFILE_UPDATE = "profile_update"
    EMOTIONAL_LISTENING = "emotional_listening"
    ADVICE_REQUEST = "advice_request"
    GENERAL_CHAT = "general_chat"


@dataclass(frozen=True)
class AgentActionButton:
    label: str
    callback_data: str


@dataclass(frozen=True)
class AgentResult:
    run_id: str
    intent: IntentType
    reply_text: str
    requires_confirmation: bool = False
    confirmation_id: str | None = None
    buttons: tuple[AgentActionButton, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

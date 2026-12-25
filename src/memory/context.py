from __future__ import annotations

from memory.store import MemoryRepository
from unified_llm import Message


class ContextBuilder:
    """Constructs a fresh, bounded message list with exactly one system instruction."""

    def __init__(self, *, system_prompt: str, max_history_messages: int = 10) -> None:
        self.system_prompt = system_prompt
        self.max_history_messages = max_history_messages

    def build(
        self,
        question: str,
        *,
        memory: MemoryRepository,
        session_id: str = "default",
        tenant_id: str = "default",
        user_id: str = "local-user",
    ) -> list[Message]:
        messages: list[Message] = [Message(role="system", content=self.system_prompt)]
        history = memory.load(session_id, tenant_id=tenant_id, user_id=user_id)
        if self.max_history_messages > 0:
            history = history[-self.max_history_messages :]
        else:
            history = []
        for item in history:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                messages.append(Message(role=role, content=content))
        messages.append(Message(role="user", content=question))
        return messages

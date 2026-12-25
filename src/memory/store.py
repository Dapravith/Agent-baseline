from __future__ import annotations

from copy import deepcopy
from time import monotonic
from typing import Callable, Protocol


class MemoryRepository(Protocol):
    def load(
        self,
        session_id: str = "default",
        *,
        tenant_id: str = "default",
        user_id: str = "local-user",
    ) -> list[dict[str, str]]: ...

    def record_exchange(
        self,
        user_text: str,
        assistant_text: str,
        *,
        session_id: str = "default",
        tenant_id: str = "default",
        user_id: str = "local-user",
    ) -> None: ...

    def delete_user_data(self, *, tenant_id: str = "default", user_id: str) -> int: ...


class MemoryStore:
    """Process-local, tenant/user/session-scoped memory store with TTL and deletion."""

    def __init__(
        self,
        *,
        max_messages: int = 10,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if max_messages < 0:
            raise ValueError("max_messages must be non-negative.")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive when set.")
        self.max_messages = max_messages
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._namespaces: dict[tuple[str, str, str], tuple[float, list[dict[str, str]]]] = {}

    def _is_expired(self, updated_at: float) -> bool:
        if self.ttl_seconds is None:
            return False
        return (self._clock() - updated_at) > self.ttl_seconds

    def load(
        self,
        session_id: str = "default",
        *,
        tenant_id: str = "default",
        user_id: str = "local-user",
    ) -> list[dict[str, str]]:
        key = (tenant_id, user_id, session_id)
        entry = self._namespaces.get(key)
        if entry is None:
            return []
        updated_at, history = entry
        if self._is_expired(updated_at):
            self._namespaces.pop(key, None)
            return []
        if self.max_messages == 0:
            return []
        return deepcopy(history[-self.max_messages :])

    def save(
        self,
        messages: list[dict[str, str]],
        session_id: str = "default",
        *,
        tenant_id: str = "default",
        user_id: str = "local-user",
    ) -> None:
        filtered = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in {"user", "assistant"} and isinstance(m.get("content"), str)
        ]
        if self.max_messages > 0:
            filtered = filtered[-self.max_messages :]
        else:
            filtered = []
        self._namespaces[(tenant_id, user_id, session_id)] = (self._clock(), deepcopy(filtered))

    def record_exchange(
        self,
        user_text: str,
        assistant_text: str,
        *,
        session_id: str = "default",
        tenant_id: str = "default",
        user_id: str = "local-user",
    ) -> None:
        history = self.load(session_id, tenant_id=tenant_id, user_id=user_id)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": assistant_text})
        if self.max_messages > 0:
            history = history[-self.max_messages :]
        else:
            history = []
        self._namespaces[(tenant_id, user_id, session_id)] = (self._clock(), history)

    def delete_user_data(self, *, tenant_id: str = "default", user_id: str) -> int:
        to_delete = [
            key
            for key in self._namespaces
            if key[0] == tenant_id and key[1] == user_id
        ]
        for key in to_delete:
            self._namespaces.pop(key, None)
        return len(to_delete)

    def clear(
        self,
        session_id: str | None = None,
        *,
        tenant_id: str = "default",
        user_id: str = "local-user",
    ) -> None:
        if session_id is None:
            self._namespaces.clear()
        else:
            self._namespaces.pop((tenant_id, user_id, session_id), None)

    def sessions(self) -> tuple[str, ...]:
        return tuple(key[2] for key in self._namespaces)

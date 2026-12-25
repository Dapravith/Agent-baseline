from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ProfileSnapshot:
    user_id: str
    display_name: str
    preferred_language: str
    timezone: str
    quiet_hours_start: str
    quiet_hours_end: str
    memory_consent: bool


class ScopedTTLCache[T]:
    """Thread-safe bounded in-process TTL cache scoped by (user_id, permission_scope).

    Used strictly for stable profile/preference snapshots; never caches mutable
    task or reminder lists across requests.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 60.0,
        max_entries: int = 1024,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._store: dict[tuple[str, str], tuple[float, T]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, user_id: str, scope: str = "profile") -> T | None:
        key = (user_id, scope)
        now = self._clock()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self.hits += 1
            return value

    def set(self, user_id: str, value: T, scope: str = "profile") -> None:
        key = (user_id, scope)
        expires_at = self._clock() + self.ttl_seconds
        with self._lock:
            if len(self._store) >= self.max_entries and key not in self._store:
                oldest_key = next(iter(self._store))
                self._store.pop(oldest_key, None)
            self._store[key] = (expires_at, value)

    def invalidate_user(self, user_id: str, scope: str | None = None) -> int:
        with self._lock:
            keys = [
                k
                for k in self._store
                if k[0] == user_id and (scope is None or k[1] == scope)
            ]
            for k in keys:
                self._store.pop(k, None)
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

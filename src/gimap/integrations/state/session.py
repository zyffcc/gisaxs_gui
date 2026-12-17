"""SessionRepository 的内存与本地 JSON 实现。"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .user_store import atomic_write_json


class InMemorySessionRepository:
    def __init__(self, initial: dict[str, Any] | None = None):
        self._state = deepcopy(initial)

    def load(self) -> dict[str, Any] | None:
        return deepcopy(self._state)

    def save(self, state: dict[str, Any]) -> None:
        self._state = deepcopy(state)

    def clear(self) -> None:
        self._state = None


class JsonSessionRepository:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> dict[str, Any] | None:
        if not self.path.is_file():
            return None
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Session JSON must contain an object.")
        return payload

    def load_quietly(self) -> dict[str, Any] | None:
        """``load``, with ``None`` for a file that cannot be read."""
        try:
            return self.load()
        except (OSError, ValueError):
            return None

    def save(self, state: dict[str, Any]) -> None:
        """Written to a temporary file that then replaces the session: a crash while writing leaves the last one."""
        atomic_write_json(self.path, state)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

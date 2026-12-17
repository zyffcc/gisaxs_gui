"""When a new frame of a run's folder is completely written, so that no frame is read on its first rows only.

* An EDF whose header announces its size is taken at the first look that sees it whole (``complete``).
* Any other file is taken once it has the same size and modification time at two looks in a row.
* An EDF that says it is incomplete is taken once it has not changed for ``INCOMPLETE_REST_S``: it is damaged, and
  reading it says so, while waiting for it would hold its place for ever.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

INCOMPLETE_REST_S = 5.0
"""How long an EDF that says it is incomplete must stay unchanged before it is taken all the same."""


@dataclass(frozen=True)
class FolderEntry:
    """One frame file seen at a look at the folder."""

    path: str
    stamp: tuple[int, int]
    """(bytes, modification time in ns)."""
    complete: bool | None = None
    """What the file says itself: ``True`` whole, ``False`` still being written, ``None`` not known (two looks)."""


class FrameWatch:
    """The new frames of a folder, once they are completely written (``take``)."""

    def __init__(self, known: Iterable[str] = ()):
        self._known = set(known)
        self._last: dict[str, tuple[tuple[int, int], float]] = {}
        """Each new frame not taken yet: its stamp at the look before, and since when it has had it."""

    @property
    def known(self) -> frozenset[str]:
        """Every frame taken (or there when the watch began): a look need not report them again."""
        return frozenset(self._known)

    @property
    def unsettled(self) -> int:
        """New frames seen that are still being written."""
        return len(self._last)

    def take(self, entries: Iterable[FolderEntry], now: float | None = None, *, ordered: bool = False) -> list[str]:
        """The frames of this look that are completely written and were not taken before, in the look's order."""
        now = time.monotonic() if now is None else float(now)
        # Before the first pulse is located, do not let an incomplete earlier
        # reference slip behind an already complete sample in acquisition order.
        blocked = False
        seen, taken = set(), []
        for entry in entries:
            seen.add(entry.path)
            if entry.path in self._known:
                continue
            before = self._last.get(entry.path)
            same = before is not None and before[0] == entry.stamp
            since = before[1] if same else now
            if entry.complete is True:
                whole = True
            elif entry.complete is None:
                whole = same and entry.stamp[0] > 0
            else:
                whole = same and now - since >= INCOMPLETE_REST_S
            if not whole or blocked:
                blocked = ordered
                self._last[entry.path] = (entry.stamp, since)
                continue
            self._known.add(entry.path)
            self._last.pop(entry.path, None)
            taken.append(entry.path)
        for gone in [path for path in self._last if path not in seen]:  # deleted or renamed before it was whole
            del self._last[gone]
        return taken


__all__ = ["FolderEntry", "FrameWatch", "INCOMPLETE_REST_S"]

"""Time stamps as detectors write them, and the events file of a run (spray pulses, a shutter, a temperature step).

An events file is a CSV table with a header line and one event per line. Its time column is the first whose name is
``utc``, ``time``, ``timestamp``, ``datetime`` or ``date`` (any case), holding ISO times (``2027-01-20T14:00:08.55``,
with or without a time zone); an optional ``label`` (or ``event``, ``pulse``, ``name``) column names the event, else
it is numbered. A time without a zone is local time, like the time stamps of most detector headers and the
modification times of files.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Optional

TIME_COLUMNS = ("utc", "time", "timestamp", "datetime", "date")
LABEL_COLUMNS = ("label", "event", "pulse", "name")
NO_TIME_COLUMN = "{name} has no time column (utc, time, timestamp, datetime or date) with ISO times."
NO_EVENTS = "{name} holds no event with a time."

_STAMP = re.compile(
    r"(?P<moment>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?)(?:[.,](?P<fraction>\d+))?\s*"
    r"(?P<zone>Z|[+-]\d{2}(?::?\d{2})?)?")


def stamp_seconds(stamp: str) -> Optional[float]:
    """Seconds of an ISO time stamp, also as detectors write it: “+0200” for “+02:00” (the P03 Lambda), “Z”, a
    space for the “T”, a fraction of any length (Python 3.10 reads only 3 or 6 digits and “+HH:MM”)."""
    return _text_seconds(str(stamp or "").strip())


@lru_cache(maxsize=1 << 16)
def _text_seconds(text: str) -> Optional[float]:
    """``stamp_seconds`` of a stripped text, kept (a map made whole again reads the time stamps of all its rows)."""
    found = _STAMP.fullmatch(text)
    if found is not None:
        zone = found["zone"] or ""
        zone = "+00:00" if zone == "Z" else (zone if len(zone) != 5 else f"{zone[:3]}:{zone[3:]}")
        zone = f"{zone}:00" if len(zone) == 3 else zone
        fraction = f".{found['fraction'][:6].ljust(6, '0')}" if found["fraction"] else ""
        text = found["moment"].replace(" ", "T") + fraction + zone
    try:
        return datetime.fromisoformat(text).timestamp() if text else None
    except ValueError:
        return None


@dataclass(frozen=True)
class Event:
    label: str
    seconds: float
    """Seconds since the epoch (a time without a zone taken as local time)."""
    text: str
    """The time as the file writes it."""


def read_events(path: Path) -> tuple[Event, ...]:
    """The events of a CSV file, in time order (``ValueError`` with the reason when there are none)."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(NO_EVENTS.format(name=path.name))
    header = [cell.strip().casefold() for cell in rows[0]]
    time_index = next((header.index(name) for name in TIME_COLUMNS if name in header), None)
    if time_index is None:
        raise ValueError(NO_TIME_COLUMN.format(name=path.name))
    label_index = next((header.index(name) for name in LABEL_COLUMNS if name in header), None)
    events = []
    for number, row in enumerate(rows[1:], start=1):
        if len(row) <= time_index:
            continue
        seconds = stamp_seconds(row[time_index].strip())
        if seconds is None:
            continue
        label = row[label_index].strip() if label_index is not None and len(row) > label_index else ""
        events.append(Event(label or str(number), float(seconds), row[time_index].strip()))
    if not events:
        raise ValueError(NO_EVENTS.format(name=path.name))
    return tuple(sorted(events, key=lambda event: event.seconds))


__all__ = ["Event", "LABEL_COLUMNS", "NO_EVENTS", "NO_TIME_COLUMN", "TIME_COLUMNS", "read_events", "stamp_seconds"]

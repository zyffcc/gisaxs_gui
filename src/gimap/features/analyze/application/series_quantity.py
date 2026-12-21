"""A logged quantity of the run — a stage temperature, a potential — matched to the rows of a series map.

The log is a CSV table (``shared/quantity_log.py``): a clock column and one or more columns of numbers. Its clock is
matched to each row's time as follows:

- ISO times (``utc``, ``time``, ``timestamp`` …): the row's absolute time, from the absolute time of the map's first
  row (its header time stamp or file time, as for the events of a run) plus the row's seconds since it;
- seconds (``time_s``, ``elapsed_s`` …): the row's seconds since the map's first row;
- ``frame``: the row's frame number.

The clock offset (the log's clock minus the detector's, in seconds) is taken off the log's times. A row between two
samples gets their linear interpolation; a row outside the log, in a gap of it, or without a time gets none.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.gimap.shared.quantity_log import (
    ABSOLUTE, ELAPSED, FRAME, NO_CLOCK, NO_QUANTITY, NO_SAMPLES, Matched, QuantityLog, SeveralScans, gap_limit,
    match_quantity, monotonic, read_quantity_log,
)

from .series_events import first_row_time

NO_FRAME_TIME = "the frames carry no time"
NO_FIRST_TIME = "the map's first row has no absolute time (time stamp or file time)"
ROWS_NOT_FRAMES = ("it has no clock and {rows} rows for {frames} frames: its rows are taken as frames in their order "
                   "only when the counts agree")


def row_clock(series, log: QuantityLog) -> tuple[Optional[np.ndarray], str]:
    """Each row's time on the log's clock, or ``(None, why not)``."""
    if getattr(log, "by_order", False):
        listed = (getattr(series, "built_with", None) or {}).get("listed") or series.rows
        if len(log.times) != int(listed):
            return None, ROWS_NOT_FRAMES
    if log.clock == FRAME:
        return np.asarray(series.numbers, dtype=float), ""
    times = getattr(series, "times", None)
    if times is None:
        return None, NO_FRAME_TIME
    times = np.asarray(times, dtype=float)
    if log.clock == ELAPSED:
        return times, ""
    origin = first_row_time(series)
    if origin is None:
        return None, NO_FIRST_TIME
    return origin + times, ""


@dataclass(frozen=True)
class RowQuantity:
    """A logged quantity on the rows of a map."""
    name: str
    """The column."""
    unit: str
    log: QuantityLog
    offset_s: float
    matched: Matched
    why_none: str = ""
    """Why no row has a value at all (no time on the log's clock), else empty."""
    why_template: str = ""
    """``why_none`` before its values were put in (``why_values``), for the interface language."""
    why_values: tuple = ()

    @property
    def values(self) -> np.ndarray:
        return self.matched.values

    @property
    def label(self) -> str:
        """The axis title: the column's name as the log writes it (with its unit when it gives one)."""
        return self.name

    @property
    def direction(self) -> Optional[int]:
        """``1``: never falls, ``-1``: never rises, ``None``: goes back and forth (or barely changes)."""
        return monotonic(self.values)

    def record(self) -> dict:
        """What an export says of it: the file, the column and its unit, the clock and offset, what was matched."""
        matched = self.matched
        return {"file": self.log.name, "column": self.name, "unit": self.unit, "clock": self.log.clock,
                **({"scan_in_file": self.log.scan + 1} if getattr(self.log, "scan", None) is not None else {}),
                **({"matched_by": "row n of the log is frame n (no clock; as many rows as frames)"}
                   if getattr(self.log, "by_order", False) else {}),
                "clock_column": self.log.clock_column, "clock_offset_s": float(self.offset_s),
                "interpolation": "linear between the two samples around each row; none outside the log or across a "
                                 f"gap longer than {gap_limit(self.log.times, self.log.clock):.6g}"
                                 + ("" if self.log.clock == FRAME else " s"),
                "rows": int(matched.values.size), "matched": matched.matched, "before_log": matched.before,
                "after_log": matched.after, "in_gap": matched.gap, "without_time": matched.untimed,
                **({"why_none": self.why_none} if self.why_none else {})}


def row_quantity(series, log: QuantityLog, name: str, *, offset_s: float = 0.0) -> RowQuantity:
    """Quantity ``name`` of ``log`` at every row of ``series``."""
    clock, why = row_clock(series, log)
    values: tuple = ()
    if why == ROWS_NOT_FRAMES:
        listed = (getattr(series, "built_with", None) or {}).get("listed") or series.rows
        values = (("rows", len(log.times)), ("frames", int(listed)))
    if clock is None:
        matched = Matched(np.full(series.rows, np.nan), untimed=int(series.rows))
    else:
        matched = match_quantity(log, name, clock, offset_s=offset_s)
    return RowQuantity(name, log.units.get(name, ""), log, float(offset_s), matched, why.format(**dict(values)),
                       why if values else "", values)


SCAN_SUFFIXES = (".fio", ".spec")
"""Beamline scan files: never a detector frame; read as the run's log (``read_quantity_log``)."""


TIME_STEP_NAME = "a constant time step of {step} s per frame"
"""The log of ``time_step_log``, named where a log file's name stands."""


def time_step_log(step_s: float, frames: int) -> QuantityLog:
    """The log of a run taken at a constant interval, for frames without a clock of their own: frame ``n`` of the
    list (from 1) at ``t = (n − 1) · step_s``, as ``time (s)`` and ``time (min)`` (Physics and Methods 11.1). A row of
    summed frames takes the time of its first frame."""
    if not (math.isfinite(step_s) and step_s > 0):
        raise ValueError("the time step is a positive number of seconds")
    numbers = np.arange(1, max(int(frames), 2) + 1, dtype=float)
    seconds = (numbers - 1.0) * float(step_s)
    return QuantityLog(TIME_STEP_NAME.format(step=f"{float(step_s):g}"), FRAME, "frame", numbers,
                       {"time (s)": seconds, "time (min)": seconds / 60.0}, {"time (s)": "s", "time (min)": "min"})


def is_scan_file(path) -> bool:
    return Path(str(path)).suffix.casefold() in SCAN_SUFFIXES


def scan_file_beside(frames: Sequence) -> Optional[Path]:
    """The scan file of the run beside ``frames`` (all in one folder): the only ``.fio`` or ``.spec`` file there, or
    the only one whose name begins as the frames' names do (their common start, without the trailing digits and
    separators); else ``None`` — no file is guessed among several."""
    folders = {Path(str(path)).parent for path in frames}
    if len(folders) != 1:
        return None
    folder = folders.pop()
    try:
        scans = sorted(entry for entry in folder.iterdir() if entry.is_file() and is_scan_file(entry))
    except OSError:
        return None
    if len(scans) == 1:
        return scans[0]
    start = os.path.commonprefix([Path(str(path)).stem for path in frames]).rstrip("0123456789_-. ")
    named = [scan for scan in scans if start and scan.stem.startswith(start)]
    return named[0] if len(named) == 1 else None


__all__ = ["ABSOLUTE", "ELAPSED", "FRAME", "NO_CLOCK", "NO_FIRST_TIME", "NO_FRAME_TIME", "NO_QUANTITY", "NO_SAMPLES",
           "ROWS_NOT_FRAMES", "SeveralScans", "TIME_STEP_NAME", "time_step_log",
           "QuantityLog", "RowQuantity", "SCAN_SUFFIXES", "is_scan_file", "read_quantity_log", "row_clock",
           "row_quantity", "scan_file_beside"]

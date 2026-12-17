"""A logged quantity of a run — a stage temperature, a potential, a humidity — read from a CSV log and matched to frames.

A quantity log is a CSV table with a header line and one sample per line. Its clock is the first column named

- ``utc``, ``time``, ``timestamp``, ``datetime`` or ``date`` with ISO times (``2027-01-20T14:00:08.55``, with or
  without a time zone): absolute times, matched to the frames' time stamps;
- ``time_s``, ``elapsed_s``, ``seconds``, ``t_s`` or ``t (s)``: seconds from the first row of the series map (the
  first frame it takes);
- ``frame``: frame numbers (1 for the first frame).

Every other column that holds numbers is a quantity. Its unit is the text in brackets at the end of its name
(``temperature (°C)``, ``T [K]``), or the part after the last underscore when that is a unit (``temperature_C``,
``potential_mV``).

A frame's value is the linear interpolation between the two samples around its time. A frame before the first or after
the last sample has none (no extrapolation), nor has a frame in a gap of the log longer than ``gap_limit`` (a logger
that stopped): such frames are left without a value (NaN) and counted as not matched. A clock offset (the log's clock
minus the detector's, in seconds) is taken off the log's times first.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .events import TIME_COLUMNS, stamp_seconds

ABSOLUTE, ELAPSED, FRAME = "absolute", "elapsed", "frame"
ELAPSED_COLUMNS = ("time_s", "elapsed_s", "seconds", "t_s", "t (s)", "time (s)", "elapsed (s)")
FRAME_COLUMNS = ("frame", "frame_number", "frame number")
GAP_STEPS = 3.0
"""A gap of the log longer than this many median steps is not interpolated across …"""
GAP_SECONDS = 60.0
"""… nor any gap longer than this (s): only gaps beyond both limits are."""
UNITS = {"c": "°C", "degc": "°C", "°c": "°C", "k": "K", "v": "V", "mv": "mV", "a": "A", "ma": "mA", "ua": "µA",
         "µa": "µA", "s": "s", "min": "min", "h": "h", "pa": "Pa", "kpa": "kPa", "mbar": "mbar", "bar": "bar",
         "pct": "%", "percent": "%", "rh": "%", "nm": "nm", "um": "µm", "mm": "mm", "deg": "°", "w": "W",
         "mw": "mW", "hz": "Hz", "sccm": "sccm"}

NO_CLOCK = ("{name} has no clock column: utc, time, timestamp, datetime or date (ISO times), time_s or elapsed_s "
            "(seconds from the map's first row), or frame.")
NO_QUANTITY = "{name} has no column of numbers besides its clock."
NO_SAMPLES = "{name} holds no sample with a time."


@dataclass(frozen=True)
class QuantityLog:
    name: str
    """The file name."""
    clock: str
    """``ABSOLUTE`` (seconds since the epoch), ``ELAPSED`` (seconds from the map's first row) or ``FRAME``."""
    clock_column: str
    times: np.ndarray
    """The samples' clock values, ascending."""
    quantities: dict = field(default_factory=dict)
    """Column name → values at ``times`` (NaN where a cell holds no number)."""
    units: dict = field(default_factory=dict)
    """Column name → unit (``""`` when its name gives none)."""

    def names(self) -> tuple[str, ...]:
        return tuple(self.quantities)


def unit_of(column: str) -> str:
    """The unit a column's name gives: ``temperature (°C)`` → ``°C``, ``T [K]`` → ``K``, ``temperature_C`` → ``°C``."""
    found = re.search(r"[(\[]\s*([^()\[\]]+?)\s*[)\]]\s*$", column)
    if found:
        return found.group(1)
    tail = column.rsplit("_", 1)
    if len(tail) == 2:
        return UNITS.get(tail[1].strip().casefold(), "")
    return ""


def _number(text: str) -> float:
    try:
        return float(text.strip().replace(",", "."))
    except ValueError:
        return float("nan")


def read_quantity_log(path) -> QuantityLog:
    """The log of a CSV file, its samples in clock order (``ValueError`` with the reason when it has no clock, no
    quantity or no sample)."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = [row for row in csv.reader(handle, dialect) if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(NO_SAMPLES.format(name=path.name))
    header = [cell.strip() for cell in rows[0]]
    folded = [cell.casefold() for cell in header]
    clock = index = None
    for kind, names in ((ABSOLUTE, TIME_COLUMNS), (ELAPSED, ELAPSED_COLUMNS), (FRAME, FRAME_COLUMNS)):
        index = next((folded.index(name) for name in names if name in folded), None)
        if index is not None:
            clock = kind
            break
    if clock is None:
        raise ValueError(NO_CLOCK.format(name=path.name))
    times, cells = [], []
    for row in rows[1:]:
        if len(row) <= index:
            continue
        text = row[index].strip()
        value = stamp_seconds(text) if clock == ABSOLUTE else _number(text)
        if value is None or not np.isfinite(value):
            continue
        times.append(float(value))
        cells.append(row)
    if not times:
        raise ValueError(NO_SAMPLES.format(name=path.name))
    order = np.argsort(np.asarray(times), kind="stable")
    quantities, units = {}, {}
    for column, name in enumerate(header):
        if column == index or not name:
            continue
        values = np.asarray([_number(row[column]) if len(row) > column else np.nan for row in cells])[order]
        if np.isfinite(values).any():
            quantities[name] = values
            units[name] = unit_of(name)
    if not quantities:
        raise ValueError(NO_QUANTITY.format(name=path.name))
    return QuantityLog(path.name, clock, header[index], np.asarray(times, dtype=float)[order], quantities, units)


def gap_limit(times: np.ndarray, clock: str) -> float:
    """The longest step between two samples that is interpolated across: ``GAP_STEPS`` median steps, and for a clock in
    seconds at least ``GAP_SECONDS``."""
    steps = np.diff(np.asarray(times, dtype=float))
    steps = steps[steps > 0]
    median = float(np.median(steps)) if steps.size else 0.0
    limit = GAP_STEPS * median
    return max(limit, GAP_SECONDS) if clock != FRAME else limit


@dataclass(frozen=True)
class Matched:
    """A quantity at each frame, and why the frames without a value have none."""
    values: np.ndarray
    """NaN: no value."""
    before: int = 0
    """Frames before the log's first sample."""
    after: int = 0
    """Frames after its last sample."""
    gap: int = 0
    """Frames in a gap of the log (a logger that stopped): not interpolated across."""
    untimed: int = 0
    """Frames without a time on the log's clock."""

    @property
    def matched(self) -> int:
        return int(np.isfinite(self.values).sum())


def match_quantity(log: QuantityLog, name: str, frame_clock, *, offset_s: float = 0.0) -> Matched:
    """The value of quantity ``name`` at each frame (NaN: no value — outside the log, in a gap, or a frame without
    a time). ``frame_clock``: each frame's time on the log's clock (seconds since the epoch, seconds from the first
    row, or frame numbers); ``offset_s``: the log's clock minus the detector's (not for a frame clock)."""
    values = np.asarray(log.quantities[name], dtype=float)
    keep = np.isfinite(values)
    times = np.asarray(log.times, dtype=float)[keep] - (0.0 if log.clock == FRAME else float(offset_s))
    values = values[keep]
    clock = np.asarray(frame_clock, dtype=float)
    result = np.full(clock.shape, np.nan)
    before = after = gap = untimed = 0
    if times.size == 0:
        return Matched(result, untimed=int(clock.size))
    limit = gap_limit(times, log.clock)
    for row, moment in enumerate(clock):
        if not np.isfinite(moment):
            untimed += 1
            continue
        if moment < times[0]:
            before += 1
            continue
        if moment > times[-1]:
            after += 1
            continue
        index = int(np.searchsorted(times, moment, side="left"))
        if times[index] == moment:
            result[row] = values[index]
            continue
        span = times[index] - times[index - 1]
        if span > limit:
            gap += 1
            continue
        weight = (moment - times[index - 1]) / span
        result[row] = values[index - 1] + weight * (values[index] - values[index - 1])
    return Matched(result, before, after, gap, untimed)


def monotonic(values) -> Optional[int]:
    """``1`` when the matched values never fall, ``-1`` when they never rise (and change at all), else ``None``:
    a quantity that can be an axis of the map (a ramp), or one that goes back (a heating and cooling cycle)."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2:
        return None
    steps = np.diff(finite)
    if np.all(steps >= 0) and np.any(steps > 0):
        return 1
    if np.all(steps <= 0) and np.any(steps < 0):
        return -1
    return None


__all__ = ["ABSOLUTE", "ELAPSED", "FRAME", "GAP_SECONDS", "GAP_STEPS", "NO_CLOCK", "NO_QUANTITY", "NO_SAMPLES",
           "Matched", "QuantityLog", "gap_limit", "match_quantity", "monotonic", "read_quantity_log", "unit_of"]

"""A logged quantity of a run — a stage temperature, a potential, a humidity — read from a CSV log and matched to frames.

A quantity log is a CSV table with a header line and one sample per line. Its clock is the first column named

- ``utc``, ``time``, ``timestamp``, ``datetime`` or ``date`` with ISO times (``2027-01-20T14:00:08.55``, with or
  without a time zone): absolute times, matched to the frames' time stamps;
- ``time_s``, ``elapsed_s``, ``seconds``, ``t_s`` or ``t (s)``: seconds from the first row of the series map (the
  first frame it takes);
- ``frame``: frame numbers (1 for the first frame).

A scan file of the beamline is read too (``scan_files``): a DESY FIO file or one scan of a SPEC file. Its clock is a
column of seconds since 1970 (FIO ``timestamp``, ``time`` or ``epoch`` above 10⁸; SPEC ``Epoch`` plus ``#E``), else
such a column of seconds from the start of the scan that never falls (elapsed), else a column of point numbers
(``frame``, ``point``, ``pt``, ``point_nb``; from 0 or 1), else the order of its rows: row n is frame n, and only when
the log has as many rows as the series has frames (``by_order``).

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
from .scan_files import ScanTable, looks_like_spec, read_fio, read_spec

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
SCAN_EPOCH_COLUMNS = ("timestamp", "time", "epoch", "unix_time")
"""Columns of a scan file that count seconds since 1970 (values above ``EPOCH_LEAST``)."""
EPOCH_LEAST = 1e8
SCAN_POINT_COLUMNS = ("frame", "point", "pt", "pt_no", "point_nb", "point_no", "#")
BY_ORDER = "row order"
"""``clock_column`` of a scan file matched to frames by the order of its rows."""


class SeveralScans(ValueError):
    """A SPEC file of several scans: which one is the run's (``scans``: its ``ScanTable``s)."""

    def __init__(self, name: str, scans: tuple):
        super().__init__(f"{name} holds {len(scans)} scans: choose one.")
        self.scans = scans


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
    by_order: bool = False
    """A scan file without a clock: its row n is frame n (``clock`` is ``FRAME``), when the counts agree."""
    scan: Optional[int] = None
    """The scan of a SPEC file it is: its place in the file, from 0 (``ScanTable.index``)."""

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


def scan_log(table: ScanTable) -> QuantityLog:
    """The log of a scan file's table: its clock as the module says, every other column a quantity."""
    folded = {name.casefold(): name for name in table.columns}
    clock, column, times = FRAME, BY_ORDER, np.arange(1, table.points + 1, dtype=float)
    named = [folded[name] for name in SCAN_EPOCH_COLUMNS if name in folded]
    found = next((name for name in named if np.nanmin(table.columns[name]) > EPOCH_LEAST), None)
    elapsed = next((name for name in named if np.nanmin(table.columns[name]) >= 0
                    and np.all(np.diff(table.columns[name][np.isfinite(table.columns[name])]) >= 0)), None)
    if found is not None:
        clock, column, times = ABSOLUTE, found, table.columns[found]
    elif table.epoch is not None and "epoch" in folded:  # (SPEC: seconds since the #E epoch)
        clock, column, times = ABSOLUTE, folded["epoch"], table.epoch + table.columns[folded["epoch"]]
    elif elapsed is not None:
        clock, column, times = ELAPSED, elapsed, table.columns[elapsed]
    else:
        point = next((folded[name] for name in SCAN_POINT_COLUMNS if name in folded), None)
        if point is not None:
            values = table.columns[point]
            clock, column, times = FRAME, point, values + (1.0 if np.nanmin(values) == 0 else 0.0)
    keep = np.isfinite(times)
    order = np.argsort(times[keep], kind="stable")
    quantities = {name: values[keep][order] for name, values in table.columns.items()
                  if name != column and np.isfinite(values).any()}
    if not quantities:
        raise ValueError(NO_QUANTITY.format(name=table.name))
    return QuantityLog(table.name, clock, column, np.asarray(times[keep], dtype=float)[order], quantities,
                       {name: unit_of(name) for name in quantities}, by_order=column == BY_ORDER, scan=table.index)


def read_quantity_log(path, scan: Optional[int] = None) -> QuantityLog:
    """The log of a CSV file, its samples in clock order (``ValueError`` with the reason when it has no clock, no
    quantity or no sample); of a FIO file; of the scan of a SPEC file at place ``scan`` from 0 (``SeveralScans`` when
    it has several and none is named)."""
    path = Path(path)
    if path.suffix.casefold() == ".fio":
        return scan_log(read_fio(path))
    if path.suffix.casefold() == ".spec" or (path.suffix.casefold() != ".csv" and looks_like_spec(path)):
        scans = read_spec(path)
        chosen = [table for table in scans if table.index == scan] if scan is not None else list(scans)
        if len(chosen) != 1:
            raise SeveralScans(path.name, scans)
        return scan_log(chosen[0])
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


__all__ = ["ABSOLUTE", "BY_ORDER", "ELAPSED", "FRAME", "GAP_SECONDS", "GAP_STEPS", "NO_CLOCK", "NO_QUANTITY",
           "NO_SAMPLES", "Matched", "QuantityLog", "SeveralScans", "gap_limit", "match_quantity", "monotonic",
           "read_quantity_log", "scan_log", "unit_of"]

"""A monitor column of the run's log — an ion chamber or diode before the sample, the ring current — that every
frame is divided by (Physics and Methods 11.15).

The column is matched to the rows of the Series map as a logged quantity is (``series_quantity.py``: the log's clock,
its point column, or its rows in order). Each frame is then divided by its value over the median of the matched
values above zero (``Normalisation`` with the monitor ``log``; ``AnalysisRequest.log_monitor`` carries the table), so
frames keep about the counts they had. A frame whose value is below ``DARK_SHARE`` of the median — a counter reads 0
while the shutter is closed — is not divided (a ratio of noise: probably no beam), nor a frame without a value; both
are left out with the reason.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .series_quantity import RowQuantity, row_quantity

DARK_SHARE = 0.05
LEAST_MATCHED = 0.5
"""The share of the rows that must have a value for the frames to be divided by the column."""
TWICE_CV = 0.75
TWICE_R = 0.7
"""A monitor that counts over the exposure: its value over the exposure varies less than this share of its own
variation, and it follows the exposure with a correlation above this."""
_MONITOR_LIKE = re.compile(r"(?:^|[^a-z])(?:i_?0|ion|mon|flux|curr|ring|diode)|beam_?curr", re.IGNORECASE)
"""Log columns named like a monitor: an ion chamber (i0, ion1), a monitor or diode, a flux, the ring or beam current."""

HEADER_SPREAD = 0.10
"""A header monitor whose (largest − smallest) / median over the rows exceeds this is said beside the map when the
frames are not divided by a monitor (Physics and Methods 11.15): the beam's changes would read as the sample's."""

NO_ROWS = "Build the Series map first: the monitor is matched to its frames"
NOT_POSITIVE = "{column} cannot be a monitor: {n} of its values at the frames are negative"
NO_BEAM_AT_ALL = "{column} cannot be a monitor: it is zero at most frames"
TOO_FEW = ("Only {n} of {total} frames have a value of {column}: the frames are not divided by it (check Log clock − "
           "detector clock)")
NO_MATCH = "{column} cannot be matched to the frames"


@dataclass(frozen=True)
class HeaderSpread:
    """A header monitor that changes over the rows of a map: its name, its smallest and largest value and the
    spread (largest − smallest) / median. ``per_second``: it counts over each exposure (``follows_exposure``), so
    these are of its rate, value / exposure time."""

    name: str
    low: float
    high: float
    spread: float
    per_second: bool = False


def _positive(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def header_monitor_spread(labels, limit: float = HEADER_SPREAD, name: Optional[str] = None) -> Optional[HeaderSpread]:
    """The header monitor (``RowLabel.monitors``; ``name``: that one only) that changes most over ``labels``, when it
    is held by at least half of them with positive values and changes by more than ``limit``; else ``None``. A
    monitor that counts over each exposure, the exposures differing, is judged by its rate: its counts change with
    the exposure alone."""
    pairs: dict[str, list[tuple[float, Optional[float]]]] = {}
    labels = list(labels)
    for label in labels:
        exposure = _positive(getattr(label, "exposure_s", None))
        for key, value in getattr(label, "monitors", ()) or ():
            if _positive(value) is not None and (name is None or str(key) == name):
                pairs.setdefault(str(key), []).append((float(value), exposure))
    found = None
    for key, seen in pairs.items():
        if len(seen) < max(2, LEAST_MATCHED * len(labels)):
            continue
        values = np.array([m for m, _t in seen])
        timed = [(m, t) for m, t in seen if t is not None]
        per_second = len(timed) == len(seen) and follows_exposure(*(np.array(c) for c in zip(*timed)))
        if per_second:
            values = np.array([m / t for m, t in timed])
        spread = float((values.max() - values.min()) / np.median(values))
        if spread > limit and (found is None or spread > found.spread):
            found = HeaderSpread(key, float(values.min()), float(values.max()), spread, per_second)
    return found


class MonitorRefused(ValueError):
    """Why the frames are not divided by a column: a template and its values (``quantity``: the column matched, when
    it could not be matched at all — its reason is said as for a logged quantity)."""

    def __init__(self, template: str, quantity: Optional[RowQuantity] = None, **values):
        super().__init__(template.format(**values))
        self.template, self.values, self.quantity = template, values, quantity


@dataclass(frozen=True, eq=False)
class MonitorTable:
    """The value of a log column at every frame of a Series map. A request carries it whole
    (``AnalysisRequest.log_monitor``): each frame takes its own value, whatever list or task it is analysed in."""

    column: str
    file: str
    unit: str
    median: float
    values: tuple[tuple[str, int, float], ...]
    """``(source, frame_index, value)`` of every row matched; ``0``: below ``DARK_SHARE`` of the median."""
    matched: int
    total: int
    dark: tuple[int, ...] = ()
    """The rows (as the frame axis counts them) whose value is below ``DARK_SHARE`` of the median."""
    record: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def name(self) -> str:
        """How the normalisation calls it: “i0 of scan_00012.fio”."""
        return f"{self.column} of {self.file}"

    def value_of(self, path, frame_index: int) -> Optional[float]:
        """The value at a frame (``None``: none; ``0``: below ``DARK_SHARE`` of the median)."""
        found = self.__dict__.get("_lookup")
        if found is None:
            found = {(_path_key(source), int(index)): value for source, index, value in self.values}
            object.__setattr__(self, "_lookup", found)
        return found.get((_path_key(path), int(frame_index)))

    def frames_value(self, path, frame_index: int, summed=()) -> Optional[float]:
        """The monitor of a frame and the frames summed with it: the sum of their values; their row's value times
        their number when only the first has one (a row of a map built with Sum N); ``0`` when any has no beam."""
        first = self.value_of(path, frame_index)
        if first is None:
            return None
        others = [self.value_of(other, index) for other, index in summed]
        if first == 0 or any(value == 0 for value in others):
            return 0.0
        if all(value is not None for value in others):
            return first + sum(others)
        return first * (1 + len(others))

    def for_request(self, request) -> "MonitorTable":
        """The entries of a request's frames alone: a job sent to a worker process carries no more."""
        frames = ((request.path, request.frame_index), *request.summed_frames)
        entries = tuple((str(path), int(index), value) for path, index in frames
                        if (value := self.value_of(path, index)) is not None)
        return MonitorTable(self.column, self.file, self.unit, self.median, entries, self.matched, self.total)


def _path_key(path) -> str:
    """A frame's file as the table knows it (the same file written with other separators, or on Windows in other
    letters, is the same)."""
    return os.path.normcase(os.path.normpath(str(path)))


def job_request(request):
    """``request`` with the entries of its own frames of a monitor of the log (``None``: it carries none)."""
    table = getattr(request, "log_monitor", None)
    return request if table is None else replace(request, log_monitor=table.for_request(request))


AXIS_LEAST_CHANGE = 0.05
"""A log column changes along the run when its span is at least this share of its typical size (the median of its
magnitudes): a ramp of temperature, potential or pressure does; a monitor drifts by a few per mille."""
_TIME_LIKE = re.compile(r"(?:^|[^a-z])(?:time|elapsed|epoch|sec|seconds)(?:$|[^a-z])|^t_?s$", re.IGNORECASE)
"""Log columns named like a clock: ``time_s``, ``elapsed``, ``epoch``."""
_INDEX_LIKE = re.compile(r"^(?:pt_?no|point(?:_?n[bo]|s)?|index|idx|nr|no|step|frame(?:_?n(?:o|um|umber))?|scan_?point)$",
                         re.IGNORECASE)
"""Log columns named like the number of a point: ``Pt_No``, ``point``, ``index``."""
_EXPOSURE_LIKE = re.compile(r"expo|exp_?time|count_?time|acq|integ|dwell", re.IGNORECASE)
"""Log columns named like an exposure: never a clock, also when stepped up during the run (``[1, 1, 2, 2]``)."""


def _counts_points(name, values) -> bool:
    """A column that numbers the points: named so, or whole numbers from 0 or 1 rising by one (a setpoint ramp of one
    degree a frame starts elsewhere)."""
    if _INDEX_LIKE.match(str(name).strip()):
        return True
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return (values.size >= 3 and values[0] in (0.0, 1.0) and bool(np.all(values == np.round(values)))
            and bool(np.all(np.diff(values) == 1)))


def _changes(values) -> bool:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return False
    span = float(values.max() - values.min())
    size = float(np.median(np.abs(values)))
    return span > 0 and (size == 0 or span >= AXIS_LEAST_CHANGE * size)


def axis_column(log) -> Optional[str]:
    """The column of ``log`` the frame axis starts with: the first, in the file's order, not named like a monitor or a
    clock, and not numbering the points, that changes along the run (a stage temperature, a potential); else a clock
    column that grows; else none — the frames keep their numbers and the person chooses. A monitor first in the file
    (the ring current of a beamline scan file) or a point number is thus not the axis of the map."""
    names = [name for name in log.names()
             if not _MONITOR_LIKE.search(str(name)) and not _counts_points(name, log.quantities[name])]
    for name in names:
        if not _TIME_LIKE.search(str(name)) and _changes(log.quantities[name]):
            return name
    for name in names:
        values = np.asarray(log.quantities[name], dtype=float)
        values = values[np.isfinite(values)]
        if _TIME_LIKE.search(str(name)) and _changes(values) and np.all(np.diff(values) >= 0):
            return name
    return None


def _clock_or_index(name, values) -> bool:
    """A clock (named like one and rising: ``time_s``, ``elapsed``) or a point counter (``pt_no``, ``frame``): never
    something a frame's intensity is divided by. An exposure time, named like a clock but not rising, can be."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    rising = finite.size > 1 and _changes(finite) and bool(np.all(np.diff(finite) >= 0))
    clock = bool(_TIME_LIKE.search(str(name))) and not _EXPOSURE_LIKE.search(str(name)) and rising
    return bool(_INDEX_LIKE.search(str(name).strip())) or clock


def monitor_columns(log) -> list[str]:
    """The columns of ``log`` that can be monitors (some value above zero, not a clock or a point counter), those
    named like one first."""
    names = [name for name in log.names()
             if np.any(np.asarray(log.quantities[name], dtype=float) > 0)
             and not _clock_or_index(name, log.quantities[name])]
    return sorted(names, key=lambda name: not _MONITOR_LIKE.search(str(name)))


def monitor_table(series, log, column: str, *, offset_s: float = 0.0) -> MonitorTable:
    """``column`` of ``log`` at the rows of ``series``; ``MonitorRefused`` when the frames cannot be divided by it."""
    if series is None or not series.facts or not all(getattr(fact, "source", "") for fact in series.facts):
        raise MonitorRefused(NO_ROWS)
    found = row_quantity(series, log, column, offset_s=offset_s)
    if found.why_none:
        raise MonitorRefused(NO_MATCH, quantity=found, column=column)
    values = np.asarray(found.values, dtype=float)
    finite = np.isfinite(values)
    negative = int(np.count_nonzero(values[finite] < 0))
    if negative:
        raise MonitorRefused(NOT_POSITIVE, column=column, n=negative)
    matched, total = int(finite.sum()), int(values.size)
    if matched < LEAST_MATCHED * total or matched == 0:
        raise MonitorRefused(TOO_FEW, column=column, n=matched, total=total)
    lit = values[finite & (values > 0)]  # (a counter reads 0 while the shutter is closed: a frame without beam)
    if lit.size * 2 < matched or lit.size == 0:
        raise MonitorRefused(NO_BEAM_AT_ALL, column=column)
    median = float(np.median(lit))
    entries, dark = [], []
    for row, fact in enumerate(series.facts):
        if not finite[row]:
            continue
        value = float(values[row])
        if value < DARK_SHARE * median:
            dark.append(int(series.numbers[row]))
            value = 0.0
        entries.append((str(fact.source), int(fact.frame_index), value))
    record = {**found.record(), "median": median,
              "divided_by": "the value at the frame over the median of the values at the frames",
              "without_beam_below": f"{DARK_SHARE:.0%} of the median: not divided", "frames_without_beam": dark}
    return MonitorTable(column, log.name, found.unit, median, tuple(entries), matched, total, tuple(dark), record)


def follows_exposure(m: np.ndarray, t: np.ndarray) -> bool:
    """Whether monitor values ``m`` count over the exposure times ``t`` (positive, one per frame): they follow ``t``
    and vary less once divided by it. Only when the exposures differ (by more than 1 %)."""
    m, t = np.asarray(m, dtype=float), np.asarray(t, dtype=float)
    if m.size < 3 or not t.max() > 1.01 * t.min() or not np.std(m) > 0:  # (a steady ring current: nothing to tell)
        return False

    def spread(values):
        return float(np.std(values) / np.mean(values))

    correlated = float(np.corrcoef(m, t)[0, 1]) > TWICE_R
    return correlated and spread(m / t) < TWICE_CV * spread(m)


def counts_over_exposure(table: MonitorTable, series) -> bool:
    """Whether the column counts over each frame's exposure (``follows_exposure``): dividing by it and by the
    exposure divides by the exposure twice."""
    exposures = {(_path_key(fact.source), int(fact.frame_index)): getattr(fact, "exposure_s", None)
                 for fact in series.facts}
    pairs = [(value, exposures.get((_path_key(source), index))) for source, index, value in table.values if value > 0]
    pairs = [(m, float(t)) for m, t in pairs if t is not None and math.isfinite(float(t)) and float(t) > 0]
    if len(pairs) < 3:
        return False
    return follows_exposure(*(np.array(column, dtype=float) for column in zip(*pairs)))


__all__ = ["DARK_SHARE", "HEADER_SPREAD", "HeaderSpread", "LEAST_MATCHED", "MonitorRefused", "MonitorTable",
           "NOT_POSITIVE", "NO_BEAM_AT_ALL", "NO_MATCH", "NO_ROWS",
           "TOO_FEW", "AXIS_LEAST_CHANGE", "axis_column", "counts_over_exposure", "job_request", "monitor_columns",
           "follows_exposure", "header_monitor_spread", "monitor_table"]

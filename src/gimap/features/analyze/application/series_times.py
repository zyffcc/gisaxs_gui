"""The times of the rows of a Series map (``series_times``), also of rows that arrive one after another (``RowTimes``).

Read from all its rows at every drawing, the times of a live map of 50 000 rows took 0.08 s of a busy computer, and
0.3 s once the time stamps read before no longer fitted in the cache of ``stamp_seconds`` (a file time of its own for
every frame: about 60 000 rows, 1.7 hours at 10 frames a second), longer with every row more. ``RowTimes`` reads the
time stamps of a row once, when it arrives, and keeps what each way of reading the times found of the rows so far;
which way is used still depends on all the rows. ``series_times`` is ``RowTimes`` of all the rows: a map made whole
and a map grown have the same times, value for value.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from src.gimap.shared.events import stamp_seconds as _seconds

from ..domain.series_map import RowFacts

FILE_TIME_AGREEMENT_S = 1.5
"""How far the files' modification times may stray from their header time stamps (whole seconds, plus writing)."""

_NOT_SEEN = object()


class _PerFrame:
    """Whether values are times of the frames: every row has one, they differ between the rows of one source (a
    file's start time, the same for each of its frames, is no time of a frame) and never run backwards. Read on
    from the row it stopped at, when asked; once not, never again (rows only come after)."""

    def __init__(self) -> None:
        self.holds, self._read, self._last = True, 0, {}

    def through(self, facts: Sequence[RowFacts], values: Sequence) -> bool:
        if not self.holds:
            return False
        last = self._last
        for row in range(self._read, len(values)):
            value = values[row]
            if value is None:
                break
            key = facts[row].source.casefold()
            before = last.get(key, _NOT_SEEN)
            if before is not _NOT_SEEN and not value > before:
                break
            if row and not float(value) - float(values[row - 1]) >= 0:
                break
            last[key] = value
        else:
            self._read = len(values)
            return True
        self.holds, self._last = False, {}
        return False


class _FileTimes:
    """Seconds since the first row from the files' modification times, when every row is a file of its own with a
    header time stamp of whole seconds that two rows share somewhere (frames faster than the stamps), and the files'
    times agree with advancing stamps. Equal stamps alone cannot distinguish acquisition from copying.
    Reject write intervals shorter than both exposures, allowing for microsecond timestamp rounding."""

    def __init__(self) -> None:
        self.holds, self._tie, self._written = True, False, []
        self._advanced, self._exposure = False, None
        self._low, self._high, self._stamp = float("inf"), float("-inf"), None

    def extend(self, facts: Sequence[RowFacts], stamps: Sequence[Optional[float]]) -> None:
        if not self.holds or not facts:
            return
        if any(fact.frame_time_s is not None or fact.frame_count > 1 for fact in facts):
            self.holds, self._written = False, []
            return
        files = [_seconds(fact.file_time) for fact in facts]
        if any(value is None for value in [*files, *stamps]):
            self.holds, self._written = False, []
            return
        written, stamped = np.asarray(files, dtype=float), np.asarray(stamps, dtype=float)
        exposures = [fact.exposure_s or 0.0 for fact in facts]
        if self._written:  # (the rows before: their last file time and stamp)
            written, stamped = np.r_[self._written[-1], written], np.r_[self._stamp, stamped]
            exposures.insert(0, self._exposure)
        self._exposure = exposures[-1]
        gaps, ticks = np.diff(written), np.diff(stamped)
        minimum = np.minimum(exposures[1:], exposures[:-1])
        if np.any(gaps <= 0) or np.any(ticks < 0) or np.any(gaps + 1e-6 < minimum):
            self.holds, self._written = False, []
            return
        self._tie = self._tie or bool(np.any(ticks == 0))
        self._advanced = self._advanced or bool(np.any(ticks > 0))
        offsets = np.asarray(files, dtype=float) - np.asarray(stamps, dtype=float)
        self._low, self._high = min(self._low, float(offsets.min())), max(self._high, float(offsets.max()))
        self._written.extend(files)
        self._stamp = stamps[-1]

    def times(self) -> Optional[np.ndarray]:
        if not (self.holds and self._tie and self._advanced) or float(self._high - self._low) > FILE_TIME_AGREEMENT_S:
            return None
        written = np.asarray(self._written, dtype=float)
        times = written - written[0]
        return times if times[-1] > 0 else None


class RowTimes:
    """``series_times`` of rows whose facts arrive one after another (``extend``): see the module docstring."""

    def __init__(self, facts: Sequence[RowFacts] = ()) -> None:
        self._facts: list[RowFacts] = []
        self._starts: list[Optional[float]] = []
        self._frame_times: list = []
        self._indices: list[int] = []
        self._row_periods: list = []
        self._files = _FileTimes()
        self._per_frame = (_PerFrame(), _PerFrame())
        self._read = 0
        """Rows read for the frame numbers × exposure (only when the times are not of the frames: ``_read_on``)."""
        self._exposures: set = set()
        self._periods: set = set()
        self._several_frames = False
        self._sources: set = set()
        self._starts_missing = False
        self.extend(facts)

    def __len__(self) -> int:
        return len(self._facts)

    def extend(self, facts: Sequence[RowFacts]) -> None:
        facts = list(facts)
        starts = [_seconds(fact.timestamp) for fact in facts]
        self._facts.extend(facts)
        self._starts.extend(starts)
        self._frame_times.extend([fact.frame_time_s for fact in facts])
        self._indices.extend([fact.frame_index for fact in facts])
        self._row_periods.extend([_positive(getattr(fact, "frame_period_s", None)) for fact in facts])
        self._files.extend(facts, starts)

    def _read_on(self) -> None:
        """The exposures, multi-frame sources, sources and missing start times of the rows not read yet."""
        facts, starts = self._facts[self._read:], self._starts[self._read:]
        self._read = len(self._facts)
        if len(self._exposures) < 2:  # (two: never one again)
            self._exposures.update(fact.exposure_s for fact in facts)
        if len(self._periods) < 2:
            self._periods.update(getattr(fact, "frame_period_s", None) for fact in facts)
        self._several_frames = self._several_frames or any(fact.frame_count > 1 for fact in facts)
        if len(self._sources) < 2:
            self._sources.update(fact.source.casefold() for fact in facts)
        self._starts_missing = self._starts_missing or any(start is None for start in starts)

    def times(self) -> tuple[Optional[np.ndarray], str]:
        """``(seconds since the first row, where they come from)``, or ``(None, "")`` when the frames carry no
        time. In this order: a time of each frame (a per-frame dataset, or time stamps that differ between the
        rows of a source and never run backwards: ``timestamps``), else — for multi-frame sources with one frame
        period stated by the files (exposure + read-out) — frame number × period (``frame_period``, one source) or
        the start time of each file + frame number × period (``start_frame_period``, several; also when each
        file states a period of its own), else with one
        exposure time frame number × exposure (``exposure``, ``start_exposure``), a lower bound: the read-out
        between frames is not in the file."""
        if len(self._facts) < 2:
            return None, ""
        files = self._files.times()
        if files is not None:
            return files, "file_times"
        for per_frame, values in zip(self._per_frame, (self._frame_times, self._starts)):
            if per_frame.through(self._facts, values):
                times = np.asarray(values, dtype=float) - float(values[0])
                if times[-1] > 0:
                    return times, "timestamps"
        self._read_on()
        if not self._several_frames:
            return None, ""
        step, way = _one_step(self._periods), "frame_period"
        indices = np.asarray(self._indices)
        stated = sum(period is not None for period in self._row_periods)
        if step is None and stated:  # some file states its period, not all the same one (the exposure: known wrong)
            if stated < len(self._row_periods) or len(self._sources) == 1 or self._starts_missing:
                return None, ""
            step = np.asarray(self._row_periods, dtype=float)
        elif step is None:
            step, way = _one_step(self._exposures), "exposure"
        if step is None:
            return None, ""
        if len(self._sources) == 1:
            return np.asarray((indices - self._indices[0]) * step, dtype=float), way
        if self._starts_missing:
            return None, ""
        times = np.asarray(np.asarray(self._starts, dtype=float) + indices * step, dtype=float)
        times -= times[0]
        if np.all(np.diff(times) >= 0) and times[-1] > 0:
            return times, "start_" + way
        return None, ""


def _one_step(values: set) -> Optional[float]:
    """The one value all rows share, when it is a positive number (an exposure, a frame period); else ``None``."""
    return _positive(next(iter(values))) if len(values) == 1 else None


def _positive(value) -> Optional[float]:
    """``value`` as a positive finite number, else ``None``."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def series_times(facts: Sequence[RowFacts]) -> tuple[Optional[np.ndarray], str]:
    """The times of the rows of a map (``RowTimes.times``)."""
    return RowTimes(facts).times()


__all__ = ["FILE_TIME_AGREEMENT_S", "RowTimes", "series_times"]

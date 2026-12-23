"""Several series side by side: one common q grid, one space of the main changes, and per series its
odd frames, its own stages, how fast it changed and where it ended.

* The curves are compared in shape (log10 I, each frame's mean level removed) on the q range every
  series covers; the grid is the first series' points there, the others interpolated (never extrapolated).
* Odd frames are found per series (``shared/series_stages``) and left out of the components.
* The largest step of each series between two kept frames says whether it changed suddenly or gradually.
* End state: the mean shape of the last frames, start state of the first ones; two series differ by the
  RMS of the difference of their end (or start) states, as a percentage of intensity. Three or more series are grouped (Ward) where the merge
  distances jump, so “alike” and “different” are read from the data, not from a fixed threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from src.gimap.shared.series_interpolation import interpolate_curve
from src.gimap.shared.series_stages import (
    Comparable,
    OddFrame,
    SeriesStages,
    Step,
    comparable,
    find_stages,
    largest_step,
    odd_frames,
    principal,
    progress,
    with_dim,
    with_steps,
)

from src.gimap.shared.series_stages.comparable import BATCH_LOG_ROUNDOFF, SINGLE_LOG_ROUNDOFF
from src.gimap.shared.series_stages.peak_ridge import peak_path

END_FRAMES = 10
"""Frames averaged for each state of a series, at most (``STATE_SHARE``)."""
STATE_SHARE = 5
"""Each state of a series averages a fifth of its kept frames (at least one, at most the frames asked for): the start
and the end of a short series, not its first and second half, so that series that start alike are alike at the start
(a sample's one frame is its two states)."""
SPLIT_RATIO = 2.0
"""Groups are split where a merge distance is at least this many times the one before …"""
SPLIT_FLOOR = 2.0
"""… and the two most different series (the largest distance over all pairs, %) differ by at least this
percentage; below it every series is one group."""

# Why a comparison cannot be made: the English of each error (``str(exc)``), from these templates so that the
# page can say it in the interface language (exact keys, or a template whose values it fills in again).
NO_SERIES = "Add a series first."
NO_DATA = "{name} has no data."
NO_COMMON_RANGE = "The series share no common q range."
DIFFERENT_AXES = "The series have different x axes: {axes}"
EMPTY_RANGE = "{name} has no data with positive intensity in this range. Widen it or check the missing channels."
COMPARE_ERRORS = (NO_SERIES, NO_DATA, NO_COMMON_RANGE, DIFFERENT_AXES, EMPTY_RANGE)


@dataclass(frozen=True)
class SeriesData:
    name: str
    x: np.ndarray
    image: np.ndarray
    """``(frames, len(x))`` intensities, NaN where a frame has no data."""
    labels: tuple
    x_label: str = "q (Å⁻¹)"
    source: str = ""
    """Where it came from: “Analyze” or the folder of its curve files."""
    paths: tuple = ()
    """The curve files (to read them again for a project)."""

    batch_table: bool = False
    """An Analyze table keeps eight significant digits even when loaded as float64."""

    file_sha256: tuple[str, ...] = ()
    """Hashes of the bytes actually parsed, aligned with paths, in frame order."""
    file_q_units: tuple[str | None, ...] = ()
    """Original q units by file, None where the header did not state one."""
    missing_q_unit: Optional[str] = None
    """Explicit choice for files without units, before any interpolation."""
    unit_read_failed: bool = False
    """Keep the original data for a retry, but it no longer matches a verified set of files."""

    file_points: tuple[int, ...] = ()
    """Finite input pairs before interpolation, in frame order."""
    mixed_separators: tuple[bool, ...] = ()
    """Legacy text files read with mixed separators, in frame order."""
    missing_rows: tuple[int, ...] = ()
    """Frames whose file could not be read when a project was opened: empty (NaN) rows, kept so that the other
    frames keep their numbers."""
    changed_rows: tuple[int, ...] = ()
    """Frames whose file differs from the checksum saved in the project (read as it is now)."""
    times: Optional[tuple] = None
    """Seconds since the first frame, one per frame (NaN: not known); ``None``: the series carries no time."""
    time_from: str = ""
    """Where ``times`` come from: ``timestamps`` or ``exposure`` (Analyze's map), ``results database``, or
    ``entered: … s per frame`` (typed in Compare)."""
    observation: Optional[dict] = None
    """What a curve file Analyze wrote says of itself (its ``# observation:`` line: ``intensity_unit``,
    ``background_subtracted`` …), from the first file of the series; ``None`` when the file says nothing."""

    @property
    def unstated_units(self) -> int:
        """Files read that state no q unit (a missing file is not counted)."""
        return sum(1 for row, unit in enumerate(self.file_q_units) if unit is None and row not in self.missing_rows)

    @property
    def log_roundoff(self) -> float:
        if self.batch_table:
            return BATCH_LOG_ROUNDOFF
        return SINGLE_LOG_ROUNDOFF if self.image.dtype == np.float32 else 0.0

    @property
    def rows(self) -> int:
        return int(self.image.shape[0])

    def renamed(self, name: str) -> "SeriesData":
        return replace(self, name=name)


@dataclass(frozen=True)
class SeriesResult:
    name: str
    rows: int
    odd: tuple
    """``OddFrame``s (rows of this series)."""
    scores: np.ndarray
    """``(rows, k)``: the frames in the common space of the main changes."""
    stages: Optional[SeriesStages]
    """The series' own stages (on the common grid); ``None`` when it is too short to cut (fewer than
    ``shared/series_stages`` ``SHORTEST`` frames kept)."""
    half_row: Optional[int]
    ninety_row: Optional[int]
    end: np.ndarray
    """Mean shape (compared log I) of the last frames."""
    start: np.ndarray
    """Mean shape of the first frames."""
    end_curve: np.ndarray
    """Mean intensity of the last frames on the common grid."""
    start_frame_numbers: tuple[int, ...]
    end_frame_numbers: tuple[int, ...]
    """One-based positions within this series, before odd frames were excluded."""
    step: Optional[Step] = None
    """Its largest step between two kept frames, and whether it was sudden (``shared/series_stages/steps.py``)."""
    drift: Optional[tuple] = None
    """``(first, last, widths)``: the first and last centre of its strongest peak in the compared range, and the
    widths between, when that peak drifts steadily (``PeakRidge.steady_move``): stages may then mark where the drift
    passes a fixed q, not a change of course."""
    peak_moving: bool = False
    """Its strongest peak drifts and still moves by the last frames (``PeakRidge.drifts``, not ``levelled``, or
    ``steady_move``): no 90 % frame (the shape along the main change can level off while the peak still moves)."""

    @property
    def overlap_frame_numbers(self) -> tuple[int, ...]:
        end = set(self.end_frame_numbers)
        return tuple(i for i in self.start_frame_numbers if i in end)

    @property
    def change_percent(self) -> float:
        """How far this series' end state is from its own start state, in percent of intensity: the measure of
        ``Comparison.distance`` (Physics and Methods (11.58)) between its two states."""
        return float(_apart(np.array([self.start, self.end]))[0, 1])


@dataclass(frozen=True)
class Comparison:
    q: np.ndarray
    """The common grid (every point; ``compared`` says which were compared)."""
    compared: np.ndarray
    x_label: str
    explained: np.ndarray
    results: tuple
    distance: np.ndarray
    """``(n, n)``: how far the end states are apart, in percent of intensity (RMS, shape)."""
    start_distance: np.ndarray
    """``(n, n)``: the same for the start states."""
    groups: tuple
    """1-based group of every series."""
    end_frames: int
    """The most frames per state that were asked for."""
    shape_only: bool
    excluded_x: tuple = ()
    requested_range: Optional[tuple] = None

    @property
    def names(self) -> list[str]:
        return [result.name for result in self.results]

    def group_text(self) -> str:
        """“A, B, D alike; C different”: the label of the groups in the table and the record
        (English; the page writes its own words from ``groups``). Empty below three series."""
        if len(self.results) < 3:
            return ""
        members: dict[int, list[str]] = {}
        for name, group in zip(self.names, self.groups):
            members.setdefault(group, []).append(name)
        if len(members) == 1:
            return "No clear groups. Check pairwise differences between end states."
        return "; ".join(", ".join(names) + (" alike" if len(names) > 1 else " different")
                         for names in members.values())


def common_grid(series: Sequence[SeriesData]) -> np.ndarray:
    """The first series' x where every series has data."""
    lows, highs = [], []
    for item in series:
        finite = np.isfinite(item.x) & np.isfinite(item.image).any(axis=0)
        if not finite.any():
            raise ValueError(NO_DATA.format(name=item.name))
        lows.append(float(np.min(item.x[finite])))
        highs.append(float(np.max(item.x[finite])))
    low, high = max(lows), min(highs)
    x = series[0].x
    grid = x[(x >= low) & (x <= high)]
    if grid.size < 3:
        raise ValueError(NO_COMMON_RANGE)
    return np.sort(grid)


def on_grid(item: SeriesData, grid: np.ndarray) -> np.ndarray:
    """Every frame of ``item`` interpolated onto ``grid`` (NaN outside its data)."""
    out = np.full((item.rows, grid.size), np.nan)
    for row, values in enumerate(item.image):
        out[row] = interpolate_curve(grid, item.x, values)
    return out


def _block(data: Comparable, rows: slice, item: SeriesData) -> Comparable:
    return Comparable(x=data.x[rows], q=data.q, level=data.level[rows], columns=data.columns,
                      shape_only=data.shape_only, log_roundoff=item.log_roundoff)


def _groups(end: np.ndarray, distance: np.ndarray) -> tuple:
    n = len(end)
    if n < 3:
        return (1,) * n
    from scipy.cluster.hierarchy import fcluster, linkage

    tree = linkage(end, method="ward")
    heights = np.sort(tree[:, 2])
    ratios = heights[1:] / np.maximum(heights[:-1], 1e-12)
    jump = int(np.argmax(ratios))
    if ratios[jump] < SPLIT_RATIO or float(np.max(distance)) < SPLIT_FLOOR:
        return (1,) * n
    threshold = 0.5 * (heights[jump] + heights[jump + 1])
    labels = fcluster(tree, t=threshold, criterion="distance")
    order: dict[int, int] = {}
    return tuple(order.setdefault(int(label), len(order) + 1) for label in labels)  # groups in series order


def compare(series: Sequence[SeriesData], *, q_range: Optional[Sequence[float]] = None, shape_only: bool = True,
            end_frames: int = END_FRAMES) -> Comparison:
    if not series:
        raise ValueError(NO_SERIES)
    labels = {item.x_label for item in series}
    if len(labels) > 1:
        raise ValueError(DIFFERENT_AXES.format(axes=", ".join(sorted(labels))))
    grid = common_grid(series)
    images = [on_grid(item, grid) for item in series]
    stacked = np.vstack(images)
    selected = np.ones(grid.size, dtype=bool)
    if q_range is not None:
        low, high = sorted(q_range)
        selected = (grid >= low) & (grid <= high)
    # The pooled 95% rule alone can fill an entire smaller sample from a larger one.
    for item, image in zip(series, images):
        present = np.any(np.isfinite(image) & (image > 0), axis=0)
        if selected.any() and not present[selected].any():
            raise ValueError(EMPTY_RANGE.format(name=item.name))
        stacked[:, ~present] = np.nan
    data = comparable(grid, stacked, q_range=q_range, shape_only=shape_only)
    selected[data.columns] = False
    excluded = tuple(grid[selected].tolist())
    cuts = np.cumsum([0] + [item.rows for item in series])
    odd_by_series, kept = [], []
    for index in range(len(series)):
        rows = slice(int(cuts[index]), int(cuts[index + 1]))
        found: tuple[OddFrame, ...] = with_steps(with_dim(
            odd_frames(_block(data, rows, series[index])), np.asarray(images[index], dtype=float)[:, data.columns],
            shape_too=True), data.level[rows])  # (a frame dimmer or brighter than both its neighbours alone)
        odd_by_series.append(found)
        bad = {frame.row for frame in found}
        if len(bad) == series[index].rows:
            raise ValueError(NO_DATA.format(name=series[index].name))
        kept += [int(cuts[index]) + row for row in range(series[index].rows) if row not in bad]
    parts = principal(data.x, kept)
    if int(end_frames) < 1:
        raise ValueError("Choose at least one frame per state.")
    results, ends, starts = [], [], []
    for index, item in enumerate(series):
        rows = slice(int(cuts[index]), int(cuts[index + 1]))
        bad = {frame.row for frame in odd_by_series[index]}
        own = np.array([row for row in range(item.rows) if row not in bad], dtype=int)
        scores = parts.scores[rows]
        half, ninety = progress(scores[own, 0], own)
        drift, moving = _peak_course(data.q, np.asarray(images[index], dtype=float)[own][:, data.columns])
        ninety = None if moving else ninety
        count = state_count(own.size, int(end_frames))
        first, last = own[:count], own[-count:]
        step = largest_step(scores[own], own, start=scores[first].mean(axis=0), end=scores[last].mean(axis=0))
        block = _block(data, rows, item)
        end, start = block.x[last].mean(axis=0), block.x[first].mean(axis=0)
        ends.append(end)
        starts.append(start)
        try:
            stages = find_stages(grid, images[index], data=block) if item.rows >= 3 else None
        except (ValueError, KeyError):  # too short to cut: ValueError below SHORTEST kept frames (KeyError: a net)
            stages = None  # this series without stages; the others are still compared
        end_values = images[index][last]
        counts = np.isfinite(end_values).sum(axis=0)
        end_curve = np.divide(np.nansum(end_values, axis=0), counts, out=np.full_like(grid, np.nan, dtype=float),
                              where=counts > 0)
        results.append(SeriesResult(name=item.name, rows=item.rows, odd=odd_by_series[index], scores=scores, stages=stages,
                                    half_row=half, ninety_row=ninety, end=end, start=start, end_curve=end_curve,
                                    start_frame_numbers=tuple(int(i) + 1 for i in first),
                                    end_frame_numbers=tuple(int(i) + 1 for i in last), step=step, drift=drift,
                                    peak_moving=moving))
    results = _oriented(results)
    ends, starts = np.array(ends), np.array(starts)
    distance, start_distance = _apart(ends), _apart(starts)
    return Comparison(q=grid, compared=data.q, excluded_x=excluded, requested_range=tuple(q_range) if q_range is not None else None,
                      x_label=series[0].x_label, explained=parts.explained,
                      results=tuple(results), distance=distance, start_distance=start_distance,
                      groups=_groups(ends, distance), end_frames=int(end_frames), shape_only=shape_only)


def _peak_course(x: np.ndarray, image: np.ndarray) -> tuple[Optional[tuple], bool]:
    """``(drift, moving)`` of a series' strongest peak in the compared range (its kept frames, ``image``): ``drift``
    as ``SeriesResult.drift``, ``moving`` as ``SeriesResult.peak_moving`` (only for a peak still followed in the last
    frames: one that faded says nothing about them). ``(None, False)`` without a peak or with fewer than 6 kept
    frames."""
    if image.shape[0] < 6:
        return None, False
    path = peak_path(x, image)
    if path is None:
        return None, False
    steady = path.steady_move()
    kept = path.position[path.followed()]
    drift = (float(kept[0]), float(kept[-1]), float(path.span())) if steady else None
    moving = path.followed_to_the_end() and (steady or (path.drifts() and not path.levelled()))
    return drift, moving


def state_count(kept: int, most: int = END_FRAMES) -> int:
    """The frames each state of a series of ``kept`` frames averages: a fifth of them (``STATE_SHARE``), at least
    one and at most ``most``; a sample's one frame is its two states."""
    return min(int(most), max(1, int(kept) // STATE_SHARE))


def _apart(states: np.ndarray) -> np.ndarray:
    """Percent of intensity between every two states (RMS of their log10 difference)."""
    rms = np.sqrt(np.mean((states[:, None, :] - states[None, :, :]) ** 2, axis=2))
    return 100.0 * (10 ** rms - 1.0)


def _oriented(results: list) -> list:
    """Every component turned so that, over all series, it rises from the first frames to the last."""
    from dataclasses import replace

    change = np.zeros(results[0].scores.shape[1])
    for result in results:
        odd = {frame.row for frame in result.odd}
        rows = [row for row in range(result.rows) if row not in odd]
        edge = max(1, min(10, len(rows) // 4))
        change += result.scores[rows[-edge:]].mean(axis=0) - result.scores[rows[:edge]].mean(axis=0)
    sign = np.where(change < 0, -1.0, 1.0)
    if np.all(sign > 0):
        return results
    turned = []
    for result in results:
        rows = [row for row in range(result.rows) if row not in {frame.row for frame in result.odd}]
        half, ninety = progress(result.scores[rows, 0] * sign[0], np.asarray(rows))
        ninety = None if result.peak_moving else ninety
        turned.append(replace(result, scores=result.scores * sign, half_row=half, ninety_row=ninety))
    return turned


__all__ = ["COMPARE_ERRORS", "DIFFERENT_AXES", "END_FRAMES", "NO_COMMON_RANGE", "NO_DATA", "NO_SERIES", "STATE_SHARE",
           "Comparison", "SeriesData", "SeriesResult", "common_grid", "compare", "on_grid", "state_count"]

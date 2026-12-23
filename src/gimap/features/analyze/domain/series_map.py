"""Intensity against frame and x: the curves of a series stacked into one image.

Rows are frames (or groups of summed frames) in list order, columns a common x grid. Nothing is
invented between the points (``stack_curves``): frames of one geometry and cut share their grid, or
differ only in the detector columns left out, and keep every value as measured (both halves of a cut
on |x| keep both points where their |x| coincide); curves on other grids are put on one even grid with
their own step, never beyond a curve's ends and never across a hole of it (a detector gap), where the
cells stay NaN. A trace in a hole or beyond the ends has no value either (``SeriesMap.trace``).

The x of a curve is not evenly spaced (one point per valid detector column, merged bins at low q, holes
at gaps), an image is: ``display_grid`` gives the picture of a map on an even grid, for drawing only.
A signed cut (qy on both sides of the beam) can be stacked as one half, both, or their mean
(``fold_signed``, ``VIEWS``).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Optional, Sequence

import numpy as np

from src.gimap.shared.signed_cut import HOLE_STEPS, local_steps, mean_of_halves

from .peak_ridge import FoundPeak, PeakRidge, follow_peak, strongest_peak

VIEW_BOTH, VIEW_POSITIVE, VIEW_NEGATIVE, VIEW_FOLDED, VIEW_MEAN = "both", "positive", "negative", "folded", "mean"
VIEWS = (VIEW_BOTH, VIEW_POSITIVE, VIEW_NEGATIVE, VIEW_FOLDED, VIEW_MEAN)
"""How a signed cut is stacked: as measured (both signs), the x > 0 half, the x < 0 half on |x|, every point of
both halves on |x|, or the mean of the halves (``shared/signed_cut.mean_of_halves``: never across a hole)."""
DISPLAY_COLUMNS = 8192
"""The most columns the picture of a map gets (``display_grid``)."""
UNION_GROWTH = 1.5
"""Curves share one grid when all their x together are at most this many times the longest curve's."""
MOMENT_WIDTH = 2.3548
"""Standard deviation → the FWHM a Gaussian of that deviation has."""


@dataclass(frozen=True)
class RowFacts:
    """What one row of a map is made of (the frame axis, the exports and the marks of a short sum use it)."""

    number: int
    """The frame as the frame axis counts it, from 1: the frame in its file for one multi-frame source, its
    place among all the listed frames otherwise."""
    source: str = ""
    """The file of the frame (the first module file of a set, the master of a chunked series)."""
    frame_index: int = 0
    frame_count: int = 1
    summed: int = 1
    """Frames summed into the row (1: a single frame)."""
    group: int = 1
    """Frames a row sums when its group is complete (the Sum N in force)."""
    timestamp: str = ""
    exposure_s: Optional[float] = None
    frame_time_s: Optional[float] = None
    frame_period_s: Optional[float] = None
    """The time from one frame to the next that the file states (a detector's frame period), or ``None``."""
    incidence_deg: Optional[float] = None
    """The nominal αi of the frame (grazing incidence), or ``None``."""
    yoneda: Optional[tuple] = None
    """``(row, exit angle in °)`` of the frame's Yoneda band (GISAXS), or ``None``."""
    held_rows: Optional[tuple] = None
    """The edges of a horizontal cut held for every frame of the series, or ``None``."""
    specular: Optional[tuple] = None
    """``(αi in °, detector row)`` of the specular reflection when it lies in the frame's horizontal cut, or
    ``None``."""
    incidence_estimate: Optional[tuple] = None
    """``(αi in °, error, feature)`` measured in the frame and not applied, or ``None``."""
    file_time: str = ""
    """When the frame's file was last written (ISO, local time), or empty."""
    header_checks: tuple = ()
    saturated: tuple = ()
    """``(x, pixels)`` of the bins of the row's curve that average saturated pixels (x on the map's axis)."""

    @property
    def incomplete(self) -> bool:
        """Fewer frames than the other rows sum: the last group of a series whose length is no multiple of N."""
        return self.summed < self.group


@dataclass(frozen=True)
class SeriesMap:
    x: np.ndarray
    """Common x grid of every row (the unit is in ``x_label``)."""
    image: np.ndarray
    """``(rows, len(x))`` intensities; NaN where a frame has no data."""
    labels: tuple[str, ...]
    """What each row is (file, frame number, summed frames)."""
    x_label: str
    curve: str
    """Key of the curve stacked (``radial``, ``horizontal``, ...)."""
    refs: tuple = field(default=())
    """What opens each row again (``(path, frame_index)``), in row order."""
    title: str = ""
    """The English title of the curve stacked (“I(χ), q = 0.981–1.011 Å⁻¹”); empty: only the key is known."""
    view: str = VIEW_BOTH
    """The halves of a signed cut the rows hold (``VIEWS``); ``both``: the x as measured."""
    facts: tuple = field(default=())
    """``RowFacts`` of every row, in row order (empty: nothing is known but the labels)."""
    times: Optional[np.ndarray] = None
    """Seconds since the first row, or ``None`` when the frames carry no time."""
    time_from: str = ""
    """Where ``times`` come from: ``timestamps`` (of the frames), ``file_times``, ``frame_period`` or
    ``exposure`` (frame × the file's frame period or exposure time; ``start_…`` with the start time of each file)."""
    built_with: dict = field(default_factory=dict, compare=False)
    """What the map was built with, for its exports: the list, the cut of the series, the settings record."""

    @property
    def rows(self) -> int:
        return int(self.image.shape[0])

    @cached_property
    def numbers(self) -> tuple[int, ...]:
        """The frame number of every row (``RowFacts.number``; the row counted from 1 when nothing is known). Made
        once per map (the frame axis, the picked row and the trace each ask for it at every drawing)."""
        if len(self.facts) == self.rows:
            return tuple(int(fact.number) for fact in self.facts)
        return tuple(range(1, self.rows + 1))

    @cached_property
    def short_rows(self) -> np.ndarray:
        """Per row: it sums fewer frames than the others (``RowFacts.incomplete``); all ``False`` when nothing is
        known. Made once per map (its marks and the trace ask at every drawing)."""
        short = (np.fromiter((fact.incomplete for fact in self.facts), dtype=bool, count=self.rows)
                 if len(self.facts) == self.rows else np.zeros(self.rows, dtype=bool))
        short.setflags(write=False)  # (shared by whoever asks)
        return short

    def number(self, row: int) -> int:
        return self.numbers[int(np.clip(row, 0, self.rows - 1))]

    def display(self) -> tuple[np.ndarray, float, float]:
        """``(picture, left, width)`` of the map on an even x grid (``display_grid``)."""
        return display_grid(self.x, self.image)

    def profile(self, row: int) -> np.ndarray:
        """The curve of one row on the common grid."""
        return self.image[int(np.clip(row, 0, self.rows - 1))]

    def most_changing_x(self) -> float:
        """The x where the last quarter of the rows differs most from the first, in units of its noise.

        The noise of a column is taken from its second differences along the frames (a steady rise or
        fall cancels in them), so it can be told from a trend also in a series of a few frames, where the
        scatter inside a quarter of one or two rows says nothing; below four rows: the square root of the
        level. No column counts as quieter than the usual one, so a bright but steady background does
        not win over a weak line that grows or fades, and a column that happens to scatter little does
        not win over a real change.
        """
        change, scale = self._change_scores()
        score = np.abs(change / scale)
        score = np.where(np.isfinite(score), score, -np.inf)
        return float(self.x[int(np.argmax(score))]) if np.isfinite(score).any() else float(self.x[self.x.size // 2])

    def _change_scores(self) -> tuple[np.ndarray, np.ndarray]:
        """Per x: ``(change, noise)``, the mean of the last quarter of the rows minus that of the first (positive
        where the series grows, NaN without data) and the noise it is measured in (``most_changing_x``)."""
        image = self.image.astype(float)
        quarter = max(1, self.rows // 4)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, left out
            change = np.nanmean(image[-quarter:], axis=0) - np.nanmean(image[:quarter], axis=0)
            if self.rows >= 4:
                noise = 1.4826 * np.nanmedian(np.abs(np.diff(image, n=2, axis=0)), axis=0) / math.sqrt(6.0)
            else:
                noise = np.sqrt(np.abs(np.nanmean(image, axis=0)))
            usual = noise[np.isfinite(noise) & (noise > 0)]
            return change, np.maximum(noise, float(np.median(usual)) if usual.size else 1.0)

    def default_window(self, points: int = 11) -> tuple[float, float]:
        """An x window of ``points`` grid points where the series changes most (``most_changing_x``), centred on the
        peak there: the highest local maximum within two half-widths of the last quarter of the rows where the series
        grows, of the first quarter where it fades (a phase that appears, or one seen only at the first, shallow
        incidence angles of a scan). The largest change in units of the noise often lies on a flank, where the change
        is smooth (at the centre of a peak that grows or fades unevenly the frames scatter more). A peak that grows,
        fades or moves there lies inside the window with background on both sides, enough for ``track_peak`` (a
        background line through two points at each edge); the flank of a stronger neighbour is no maximum, and without
        one nearby the window stays on the largest change."""
        side = self.beyond_centre()
        if side is not None:
            return side.default_window(points)
        x = np.asarray(self.x, dtype=float)
        if x.size < 2:
            return float(x[0]) - 0.01, float(x[0]) + 0.01
        half = max(2, points // 2)
        index = int(np.argmin(np.abs(x - self.most_changing_x())))
        near = slice(max(0, index - 2 * half), min(x.size, index + 2 * half + 1))
        quarter = max(1, self.rows // 4)
        change = self._change_scores()[0][index]
        rows = self.image[:quarter] if np.isfinite(change) and change < 0 else self.image[-quarter:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, left out
            profile = np.nanmean(rows[:, near].astype(float), axis=0)
        inner = [i for i in range(1, profile.size - 1) if np.isfinite(profile[i - 1:i + 2]).all()
                 and profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1]]
        if inner:
            index = near.start + max(inner, key=lambda i: profile[i])
        low, high = max(0, index - half), min(x.size - 1, index + half)
        return float(x[low]), float(x[high])

    def beyond_centre(self) -> Optional["SeriesMap"]:
        """A signed cut (``has_both_signs``) as the x > 0 half from the first minimum beyond its central peak, where
        a default window and the strongest peak are looked for: the specular reflection and the tail of the beam at
        x = 0 are no peak a window or a d is about, and a window across x = 0 averages the two halves into a spacing
        of nothing (as Fit Peaks opens a cut along qy). The minimum is that of the first or the last quarter of the
        rows, whichever lies nearer x = 0 (a mean over all rows blurs a side peak that moves into the central
        peak's flank); a quarter whose curve only falls (no side peak yet) gives none, and with none from either the
        half starts at x > 0. ``None`` for any other map, or when fewer than seven points are left."""
        from scipy.ndimage import gaussian_filter1d

        x = np.asarray(self.x, dtype=float)
        if not has_both_signs(x):
            return None
        positive = np.flatnonzero(np.isfinite(x) & (x > 0))
        quarter = max(1, self.rows // 4)
        starts = []
        for rows in (self.image[:quarter], self.image[-quarter:]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, left out
                profile = np.nanmean(rows[:, positive].astype(float), axis=0)
            known = np.flatnonzero(np.isfinite(profile))
            if known.size < 7:
                continue
            filled = np.interp(np.arange(profile.size), known, profile[known])
            smooth = gaussian_filter1d(filled, max(2.0, profile.size / 60.0))
            rising = np.flatnonzero(np.diff(smooth) > 0)
            if rising.size and rising[0] < positive.size - 7:  # (a quarter that only falls has no minimum to give)
                starts.append(int(rising[0]))
            else:
                starts.append(None)
        if not starts:
            return None
        found = [start for start in starts if start is not None]
        columns = positive[min(found) if found else 0:]
        return replace(self, x=x[columns], image=self.image[:, columns]) if columns.size >= 7 else None

    def first_peak_window(self, points: int = 11) -> tuple[float, float]:
        """``early_peak_window``, or ``default_window`` when there is none."""
        return self.early_peak_window(points) or self.default_window(points)

    def early_peak_window(self, points: int = 11) -> Optional[tuple[float, float]]:
        """An x window of ``points`` grid points on the strongest peak of the first quarter of the rows (its height
        above a running median over four windows): the peak a position, d or Δd/d₀ trace is about — Δd/d₀ is taken
        against the first frame with a peak — where the window of the largest change may hold a peak that appears
        later. ``None`` when the first rows have no data, or when no row of the first quarter holds a peak in that
        window (``peak_rows``: an amorphous film or noise first, the crystalline peak later). A signed cut is looked
        at beyond its central peak (``beyond_centre``)."""
        side = self.beyond_centre()
        if side is not None:
            return side.early_peak_window(points)
        x = np.asarray(self.x, dtype=float)
        half = max(2, points // 2)
        if x.size < 2 * half + 1:
            return None
        quarter = max(1, self.rows // 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, left out
            early = np.nanmean(self.image[:quarter].astype(float), axis=0)
        broad = strongest_peak(early, keep_from_ends=half)
        if broad is not None and broad.width > 2 * half + 1:  # wider than the window: a running median follows it
            window = self._broad_window(broad)
            return window if peak_rows(self, track_peak(self, *window))[:quarter].any() else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, left out
            reach = 4 * half
            background = np.array([np.nanmedian(early[max(0, i - reach):i + reach + 1]) for i in range(x.size)])
        above = early - background
        inside = np.isfinite(above)
        inside[:half] = inside[-half:] = False  # a peak with background on both sides, as in ``default_window``
        if not inside.any():
            return None
        index = int(np.flatnonzero(inside)[np.argmax(above[inside])])
        window = float(x[index - half]), float(x[index + half])
        return window if peak_rows(self, track_peak(self, *window))[:quarter].any() else None

    def _broad_window(self, broad: FoundPeak) -> tuple[float, float]:
        """The window of a peak wider than the default one: about its whole path (``follow_peak``), one width beyond
        it on either side, within the map's x."""
        x = np.asarray(self.x, dtype=float)
        ridge = follow_peak(self.image, x, broad)
        window = ridge.window() if ridge is not None else None
        if window is None:
            points = np.arange(x.size, dtype=float)
            window = (float(np.interp(broad.centre - broad.width, points, x)),
                      float(np.interp(broad.centre + broad.width, points, x)))
        return max(window[0], float(np.nanmin(x))), min(window[1], float(np.nanmax(x)))

    def peak_path(self) -> Optional[PeakRidge]:
        """The path through the frames of the strongest peak of the first quarter of the rows (``follow_peak``; a
        signed cut beyond its central peak, ``beyond_centre``), ``None`` without one."""
        side = self.beyond_centre()
        if side is not None:
            return side.peak_path()
        quarter = max(1, self.rows // 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, left out
            early = np.nanmean(self.image[:quarter].astype(float), axis=0)
        found = strongest_peak(early, keep_from_ends=2)
        return None if found is None else follow_peak(self.image, self.x, found)

    def trace_columns(self, x_value: float, half_width: Optional[float] = None) -> tuple[np.ndarray, str]:
        """``(columns, how)``: the columns a trace over ``x_value ± half_width`` (default: one grid step) averages.
        ``how`` is ``window`` (the points inside it), ``nearest`` (a window narrower than the points around it,
        inside the data and not in a hole of x — merged bins at low q: the nearest point) or ``none`` (the window
        lies in a hole of x — a detector gap — or beyond the ends of the map: nothing was measured there)."""
        x = np.asarray(self.x, dtype=float)
        step = float(np.nanmedian(np.abs(np.diff(x)))) if x.size > 1 else 0.0
        half = max(float(half_width) if half_width is not None else step, 0.5 * step)
        window = np.abs(x - float(x_value)) <= half
        if window.any():
            return window, "window"
        after = int(np.searchsorted(x, float(x_value)))
        if after == 0 or after >= x.size or _holes(x)[after - 1]:
            return window, "none"
        window[after - 1 if float(x_value) - x[after - 1] <= x[after] - float(x_value) else after] = True
        return window, "nearest"

    def trace(self, x_value: float, half_width: Optional[float] = None) -> np.ndarray:
        """Mean intensity per row over ``x_value ± half_width`` (default: one grid step); NaN in every row when
        nothing was measured there (``trace_columns``: a detector gap, beyond the ends) — no value is made up."""
        window, how = self.trace_columns(x_value, half_width)
        if how == "none":
            return np.full(self.rows, np.nan)
        with np.errstate(all="ignore"):
            cells = self.image[:, window]
            counts = np.isfinite(cells).sum(axis=1)
            total = np.nansum(cells, axis=1)
            return np.where(counts > 0, total / np.maximum(counts, 1), np.nan)


@dataclass(frozen=True)
class PeakTrack:
    """A peak followed through the rows of a series map inside one x window (NaN: no peak there)."""

    window: tuple[float, float]
    position: np.ndarray
    """Centroid of the intensity above the local background (x unit of the map)."""
    fwhm: np.ndarray
    """The moment width: 2.355 × the standard deviation of that intensity inside the window — the FWHM of
    a Gaussian peak that lies well inside it. It grows with the window (tails, a sloping wing), so it is
    not the FWHM of a fitted profile (Batch Export ▸ peak fit gives that one, with its error)."""
    area: np.ndarray
    """Intensity above the background integrated over x (trapezoids on the x the row has; intensity × x unit)."""
    height: np.ndarray
    """Largest value above the background."""
    valid_points: np.ndarray
    """Number of finite intensities per row in the requested window."""

    MIN_POINTS = 5
    edge_points: int

    def table(self) -> list[tuple[str, np.ndarray]]:
        return [("position", self.position), ("fwhm", self.fwhm), ("area", self.area), ("height", self.height)]


def saturated_rows(series: SeriesMap, low: float, high: float) -> list[int]:
    """The rows whose curve averages saturated pixels inside ``[low, high]`` (``RowFacts.saturated``)."""
    low, high = sorted((float(low), float(high)))
    folded = not np.any(np.asarray(series.x, dtype=float) < 0)  # (a half drawn on |x|: either side's pixels)
    return [row for row, fact in enumerate(series.facts)
            if any(low <= (abs(x) if folded else x) <= high and count > 0
                   for x, count in getattr(fact, "saturated", ()) or ())]


def track_peak(series: SeriesMap, low: float, high: float) -> PeakTrack:
    """Centroid, width, area and height of the peak in ``[low, high]`` for every row.

    The background is the straight line through the mean of the first and of the last ``edge``
    finite points of the row in the window, ``edge = max(1, min(3, n // 5))`` with ``n`` the points
    of the window: one point for windows of 5–9 points, two for 10–14, three from 15. A sloping
    background therefore does not move the centroid. A window with fewer than five points, a row
    with fewer than five finite values in it, or a row with nothing above the background gives NaN.
    """
    low, high = sorted((float(low), float(high)))
    window = (series.x >= low) & (series.x <= high)
    x = series.x[window]
    rows = series.rows
    position, fwhm, area, height = (np.full(rows, np.nan) for _ in range(4))
    counts = np.zeros(rows, dtype=int)
    edge = max(1, min(3, x.size // 5))
    result = PeakTrack((low, high), position, fwhm, area, height, counts, edge)
    if x.size < PeakTrack.MIN_POINTS:
        counts[:] = np.isfinite(series.image[:, window]).sum(axis=1)
        return result
    for row in range(rows):
        y = series.image[row, window].astype(float)
        finite = np.isfinite(y)
        counts[row] = finite.sum()
        if counts[row] < PeakTrack.MIN_POINTS:
            continue
        xs, ys = x[finite], y[finite]
        net = _above_line(xs, ys, edge)
        positive = np.clip(net, 0.0, None)
        total = float(positive.sum())
        if total <= 0:
            continue
        centre = float((xs * positive).sum() / total)
        spread = float(np.sqrt(max(((xs - centre) ** 2 * positive).sum() / total, 0.0)))
        position[row], fwhm[row] = centre, MOMENT_WIDTH * spread
        area[row] = float(np.sum(0.5 * (net[1:] + net[:-1]) * np.diff(xs)))  # the x of a map is not evenly spaced
        height[row] = float(net.max())
    return result


def _above_line(xs: np.ndarray, ys: np.ndarray, edge: int) -> np.ndarray:
    """``ys`` above the straight line through the mean of the first and of the last ``edge`` points."""
    left_x, left_y = float(np.mean(xs[:edge])), float(np.mean(ys[:edge]))
    right_x, right_y = float(np.mean(xs[-edge:])), float(np.mean(ys[-edge:]))
    slope = (right_y - left_y) / (right_x - left_x) if right_x > left_x else 0.0
    return ys - (left_y + slope * (xs - left_x))


PEAK_STANDS = 5.0
"""A peak stands out of the window when its height above the straight background is at least this many times the
noise of the window's columns along the frames."""


def _column_noise(image: np.ndarray) -> np.ndarray:
    """Per column, the noise along the rows: 1.4826 · median |second difference| / √6 (a steady trend cancels)."""
    image = np.asarray(image, dtype=float)
    if image.shape[0] < 3 or image.shape[1] == 0:
        return np.zeros(image.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # (a column without values)
        return 1.4826 * np.nanmedian(np.abs(np.diff(image, n=2, axis=0)), axis=0) / math.sqrt(6.0)


def _median_noise(columns: np.ndarray) -> float:
    columns = np.asarray(columns, dtype=float)
    columns = columns[np.isfinite(columns) & (columns > 0)]
    return float(np.median(columns)) if columns.size else math.inf


def peak_rows(series: SeriesMap, track: PeakTrack) -> np.ndarray:
    """Per row, whether its window holds a peak: its largest value above the straight background (``track_peak``)
    lies inside the window, not among the ``edge`` points at either end that the background is drawn through (a peak
    beyond the window shows only its tail there), and is at least ``PEAK_STANDS`` times the noise.

    The noise of a column is 1.4826 · median |second difference along the frames| / √6 (a steady trend cancels; a
    peak that moves slowly or jumps once leaves it as it is). The noise used is the smallest of three medians of it:
    over the window's columns, over its ``edge`` columns at each end, and over the columns beside the window (within
    3 window widths). A peak that grows or falls steeply (an αi scan through the Yoneda band, a fast crystallisation)
    changes faster than a straight line along the frames and raises the noise of its own columns; the smallest
    leaves a row without a peak shown rather than a real one hidden.

    Rows with fewer than ``MIN_POINTS`` values in the window hold none; with fewer than 3 rows, or no noise to
    measure, every row that has the points holds one (nothing to compare with). The centroid of a row without a peak
    is the centroid of noise: a position, d or Δd/d₀ trace leaves it out."""
    low, high = track.window
    window = (series.x >= low) & (series.x <= high)
    x = series.x[window]
    enough = np.asarray(track.valid_points) >= PeakTrack.MIN_POINTS
    if x.size < PeakTrack.MIN_POINTS:
        return np.zeros(series.rows, dtype=bool)
    image = np.asarray(series.image[:, window], dtype=float)
    if series.rows < 3:
        return enough
    columns = _column_noise(image)
    edge = track.edge_points
    usual = columns[np.isfinite(columns) & (columns > 0)]
    if not usual.size:
        return enough
    sides = np.concatenate([columns[:edge], columns[-edge:]])
    around = _column_noise(series.image[:, (np.abs(series.x - 0.5 * (low + high)) <= 3.5 * (high - low)) & ~window])
    least = PEAK_STANDS * min(_median_noise(usual), _median_noise(sides), _median_noise(around))
    holds = np.zeros(series.rows, dtype=bool)
    for row in np.flatnonzero(enough):
        finite = np.isfinite(image[row])
        net = _above_line(x[finite], image[row][finite], edge)
        top = int(np.argmax(net))
        holds[row] = bool(edge <= top < net.size - edge and net[top] >= least)
    return holds


def rows_without_peak(series: SeriesMap, track: PeakTrack, skip=()) -> tuple[int, ...]:
    """The rows whose window holds no peak (``peak_rows``), said only when the window holds one in other rows: when
    at least max(3, 10 %) of the rows counted hold a peak and at least max(2, 10 %) do not; else ``()``. Rows with
    fewer than ``MIN_POINTS`` values in the window, and the rows of ``skip`` (frames without beam), are not counted.
    """
    if series.rows < 3:
        return ()
    holds = peak_rows(series, track)
    skipped = {int(row) for row in skip}
    counted = [row for row in range(series.rows)
               if row not in skipped and track.valid_points[row] >= PeakTrack.MIN_POINTS]
    found = sum(1 for row in counted if holds[row])
    missed = [row for row in counted if not holds[row]]
    total = len(counted)
    return tuple(missed) if found >= max(3, 0.1 * total) and len(missed) >= max(2, 0.1 * total) else ()


def _sorted(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x)
    x, y = x[keep], y[keep]
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def _usual_step(x: np.ndarray) -> float:
    widths = np.diff(x)
    widths = widths[widths > 0]
    return float(np.median(widths)) if widths.size else 0.0


def _holes(x: np.ndarray) -> np.ndarray:
    """Per interval of ascending ``x``: wider than ``HOLE_STEPS`` of the steps usual around it — nothing was
    measured in it (a detector gap, the beam stop). A grid whose steps grow along the curve has none."""
    widths = np.diff(x)
    return widths > HOLE_STEPS * local_steps(x) if widths.size else np.zeros(0, dtype=bool)


def _one_grid(curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> Optional[tuple[np.ndarray, list[np.ndarray]]]:
    """``(grid, columns)``: the x of every curve as one grid and, per curve, the column of each of its points —
    when the curves were measured on the same points and differ only in the points they have (frames of one
    geometry and cut whose valid detector columns differ); ``None`` when their points lie between each other's
    (another cut row, another geometry). An x that one curve has more than once (both halves of a signed cut
    on |x|) gets as many columns as the most any curve has there, filled in order: no point overwrites another."""
    steps = [step for step in (_usual_step(x) for x, _y in curves) if step > 0]
    longest = max(x.size for x, _y in curves)
    if not steps or longest < 2:
        return None
    every = np.sort(np.concatenate([x for x, _y in curves]))
    same = 1e-6 * min(steps)
    grid = every[np.concatenate([[True], np.diff(every) > same])]
    if grid.size > 1 and float(np.diff(grid).min()) < 0.5 * min(steps):
        return None
    places = [np.searchsorted(grid, x, side="right") - 1 for x, _y in curves]  # (ascending: the x are sorted)
    repeats = np.ones(grid.size, dtype=int)
    for place in places:
        if place.size:
            repeats = np.maximum(repeats, np.bincount(place, minlength=grid.size))
    if repeats.sum() > UNION_GROWTH * longest:
        return None
    first = np.concatenate([[0], np.cumsum(repeats)[:-1]])
    # The n-th point of a curve at one x goes to the n-th column of that x.
    columns = [first[place] + np.arange(place.size) - np.searchsorted(place, place, side="left") for place in places]
    return np.repeat(grid, repeats), columns


def stack_curves(curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """``(x, image)``: the curves on one grid, one row each (see the module docstring)."""
    x, image, _grid = stack_growing(curves)
    return x, image


def same_points(x, first_x: np.ndarray) -> bool:
    """``x`` has the points of ``first_x`` (float): the same array or equal values (frames of one geometry), checked
    in that order — a live map compares tens of thousands of rows."""
    x = np.asarray(x, dtype=float)
    return x.shape == first_x.shape and (x is first_x or np.array_equal(x, first_x)
                                         or np.allclose(x, first_x, equal_nan=True))


def stack_rows(curves: Sequence[tuple[np.ndarray, np.ndarray]], order: Optional[np.ndarray]) -> np.ndarray:
    """The rows of curves that have the points of the first row of their map (``same_points``): their intensities,
    float32, in the ``order`` of x of that map (``None``: as they are)."""
    image = np.vstack([np.asarray(y, dtype=np.float32) for _x, y in curves])
    return image if order is None else image[:, order]


def stack_growing(curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, Optional[tuple]]:
    """``stack_curves``, and — when every curve has the points of the first — ``(first_x, order)``, with which
    further curves are stacked as rows of the same map (``same_points``, ``stack_rows``); else ``None``."""
    if not curves:
        raise ValueError("No curves to stack.")
    first_x = np.asarray(curves[0][0], dtype=float)
    if all(same_points(x, first_x) for x, _y in curves):
        order = np.argsort(first_x, kind="stable")
        if np.array_equal(order, np.arange(order.size)):  # (in order already: no copy of the whole map)
            return first_x.copy(), stack_rows(curves, None), (first_x, None)
        return first_x[order], stack_rows(curves, order), (first_x, order)
    return (*_stack_other(curves), None)


def _stack_other(curves: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """``stack_curves`` of curves that do not all have the points of the first."""
    sorted_curves = [_sorted(x, y) for x, y in curves]
    if not any(x.size for x, _y in sorted_curves):
        raise ValueError("The curves have no points.")
    found = _one_grid(sorted_curves)
    if found is not None:  # the same points, some left out: every value where it was measured
        grid, columns = found
        image = np.full((len(curves), grid.size), np.nan, dtype=np.float32)
        for row, ((_x, y), column) in enumerate(zip(sorted_curves, columns)):
            image[row, column] = y
        return grid, image
    low = min(float(x[0]) for x, _y in sorted_curves if x.size)
    high = max(float(x[-1]) for x, _y in sorted_curves if x.size)
    steps = [step for step in (_usual_step(x) for x, _y in sorted_curves) if step > 0]
    step = float(np.median(steps)) if steps else 0.0
    count = int((high - low) / step + 1e-9) + 1 if step > 0 else 1
    if 2 <= count <= 8 * DISPLAY_COLUMNS:
        grid = low + step * np.arange(count)  # the curves' own step exactly
    else:
        grid = np.linspace(low, high, max(2, min(count, 8 * DISPLAY_COLUMNS)))
    image = np.full((len(curves), grid.size), np.nan, dtype=np.float32)
    for row, (x, y) in enumerate(sorted_curves):
        if x.size < 2:
            continue
        values = np.interp(grid, x, y, left=np.nan, right=np.nan)
        after = np.clip(np.searchsorted(x, grid), 1, x.size - 1)  # the interval of x each grid point lies in
        values[_holes(x)[after - 1] & (grid > x[after - 1]) & (grid < x[after])] = np.nan
        image[row] = values
    return grid, image


def display_grid(x: np.ndarray, image: np.ndarray, *, max_columns: int = DISPLAY_COLUMNS) -> tuple[np.ndarray, float, float]:
    """``(picture, left, width)``: the map on an even x grid, for drawing only (values and x stay as they are).

    An image has columns of one width, the x of a map has not: drawn column by column, a line sits at the
    wrong x (by 0.06 Å⁻¹ for an I(q) with merged bins at low q). The picture has the usual step of ``x``;
    each of its columns shows the nearest point of ``x``, and the columns inside a hole of ``x`` — further
    from a point than that point stands for — stay NaN, so a detector gap is as wide as it is.
    ``left`` is the x of the picture's left edge and ``width`` the x it spans."""
    columns = display_columns(x, max_columns=max_columns)
    return display_rows(image, columns), columns.left, columns.width


@dataclass(frozen=True)
class DisplayColumns:
    """The columns of the picture of a map (``display_grid``), the same for every row of it."""

    nearest: Optional[np.ndarray]
    """The point of x each column shows; ``None``: x of fewer than two points or no step, the picture is the image."""
    blank: Optional[np.ndarray]
    """The columns inside a hole of x (NaN)."""
    left: float
    width: float


def display_columns(x: np.ndarray, *, max_columns: int = DISPLAY_COLUMNS) -> DisplayColumns:
    """The columns of the picture of a map of this x (``display_grid``)."""
    x = np.asarray(x, dtype=float)
    step = _usual_step(x)
    if x.size < 2 or step <= 0:
        return DisplayColumns(None, None, (float(x[0]) if x.size else 0.0) - 0.5, 1.0)
    span = float(x[-1] - x[0])
    columns = int(round(span / step)) + 1
    if columns > max_columns:
        columns, step = int(max_columns), span / (int(max_columns) - 1)
    centres = x[0] + step * np.arange(columns)
    after = np.clip(np.searchsorted(x, centres), 1, x.size - 1)
    before = after - 1
    nearest = np.where(centres - x[before] <= x[after] - centres, before, after)
    reach = 0.5 * np.maximum(step, local_steps(x)[before])  # how far a point stands for the x around it
    blank = _holes(x)[before] & (np.abs(centres - x[nearest]) > reach)
    return DisplayColumns(nearest, blank, float(x[0] - 0.5 * step), float(columns * step))


def display_rows(image: np.ndarray, columns: DisplayColumns) -> np.ndarray:
    """Rows of a map as rows of its picture (``display_columns``): row by row, so a live map adds only its new rows."""
    image = np.asarray(image)
    if columns.nearest is None:
        return image
    picture = np.array(image[:, columns.nearest], dtype=np.float32)
    picture[:, columns.blank] = np.nan
    return picture


def has_both_signs(x: np.ndarray) -> bool:
    """A signed cut: measured points on both sides of x = 0 (the two halves of I(qy))."""
    x = np.asarray(x, dtype=float)
    finite = x[np.isfinite(x)]
    return finite.size > 1 and float(finite.min()) < 0.0 < float(finite.max())


def fold_signed(x: np.ndarray, y: np.ndarray, view: str) -> tuple[np.ndarray, np.ndarray]:
    """One curve of a signed cut as the halves chosen (``VIEWS``): ``(x, y)`` ascending in x.

    ``both``: as measured. ``positive`` / ``negative``: that half on |x|. ``folded``: every measured point
    of both halves on |x| (two points where both halves have one). ``mean``: the mean of the halves on the
    |x| of the x > 0 half, a point averaged only where the other half has measured points on both sides —
    never across a hole of it, where the one half is taken as measured (``mean_of_halves``). The point at
    x = 0 belongs to no half."""
    if view not in VIEWS:
        raise ValueError(f"Unknown halves {view!r}; expected one of {VIEWS}.")
    x, y = _sorted(x, y)
    if view == VIEW_BOTH:
        return x, y
    measured = np.isfinite(y)
    plus, minus = (x > 0) & measured, (x < 0) & measured
    positive = (x[plus], y[plus])
    negative = (-x[minus][::-1], y[minus][::-1])
    if view == VIEW_POSITIVE:
        return positive
    if view == VIEW_NEGATIVE:
        return negative
    if view == VIEW_FOLDED:
        return _sorted(np.concatenate([positive[0], negative[0]]), np.concatenate([positive[1], negative[1]]))
    mean = mean_of_halves((*positive, None), (*negative, None), grid=VIEW_POSITIVE)
    return np.asarray(mean.q, dtype=float), np.asarray(mean.intensity, dtype=float)


def folded_label(x_label: str) -> str:
    """The axis of a half drawn on |x|: “qy (Å⁻¹)” → “|qy| (Å⁻¹)”."""
    text = str(x_label or "")
    unit = text.rfind(" (")
    name = (text[:unit] if unit >= 0 else text).strip().strip("|") or "x"
    return f"|{name}|" + (text[unit:] if unit >= 0 else "")


def series_map(
    curves: Sequence[tuple[np.ndarray, np.ndarray]], labels: Sequence[str], *, x_label: str, curve: str, refs=(),
    view: str = VIEW_BOTH, **more,
) -> SeriesMap:
    """The curves stacked. A signed cut (``has_both_signs`` in any curve) is folded to ``view`` first, and
    its axis is then |x|; curves of one sign have no halves, their ``view`` stays ``both``. ``more``: the
    further fields of ``SeriesMap`` (``title``, ``facts``, ``times``, ``time_from``, ``built_with``)."""
    curves, x_label, view = halves_of(curves, view, x_label)
    x, image = stack_curves(curves)
    return SeriesMap(x, image, tuple(labels), x_label, curve, tuple(refs), view=view, **more)


def halves_of(curves: Sequence[tuple[np.ndarray, np.ndarray]], view: str, x_label: str) -> tuple[list, str, str]:
    """``(curves, x_label, view)`` as a map stacks them (``series_map``): folded to ``view`` on |x| when any curve is a
    signed cut (``has_both_signs``), else as they are and ``view`` is ``both``."""
    if view != VIEW_BOTH and any(has_both_signs(x) for x, _y in curves):
        return [fold_signed(x, y, view) for x, y in curves], folded_label(x_label), view
    return list(curves), x_label, VIEW_BOTH


__all__ = [
    "DISPLAY_COLUMNS", "DisplayColumns", "MOMENT_WIDTH", "PeakTrack", "RowFacts", "SeriesMap", "VIEWS", "VIEW_BOTH",
    "VIEW_FOLDED", "VIEW_MEAN", "VIEW_NEGATIVE", "VIEW_POSITIVE", "display_columns", "display_grid", "display_rows",
    "fold_signed", "folded_label", "halves_of", "has_both_signs", "same_points", "series_map", "stack_curves",
    "stack_growing", "stack_rows", "peak_rows", "rows_without_peak", "track_peak",
]

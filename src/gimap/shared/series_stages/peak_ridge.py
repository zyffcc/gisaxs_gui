"""The strongest peak of a series map's first frames and its path through the frames.

A small-angle correlation peak spans a large part of the q range (relative widths of 15–40 % are usual) and may move
through it as a film grows. A running median over a few windows follows such a peak instead of the background under
it, so ``SeriesMap.early_peak_window`` finds the peak here by its prominence (the height above the higher of the two
lowest points that separate it from any higher peak, ``scipy.signal.find_peaks``) and its full width at half that
prominence. A peak wider than the default window then gets a window of its own width, about its whole path: the frames
are taken in blocks, and in each block the most prominent peak within 1.5 widths of where it was is the same peak.
The path also says whether the peak moves steadily (``PeakRidge.steady_move``): stage boundaries in a map of I(q) may
then mark where it passes fixed q, not a change of course.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .stages import TRACE_GAP, changes_course, levelled

RIDGE_BLOCKS = 24
"""The frames are followed in this many blocks of consecutive frames (fewer when the map has fewer rows)."""
RIDGE_REACH = 1.5
"""In the next block the peak is the most prominent one within this many widths of where it was."""
RIDGE_STANDS = 5.0
"""A peak of a block's mean curve stands out when its prominence is at least this many times the curve's noise."""
RIDGE_SAME_WIDTH = 3.0
"""A peak of the next block is the same peak only when its width lies within a third and three times the last one:
where a peak fades, the strongest wiggle near it is a point or two wide (a broad peak's width changes far less from
one block to the next)."""
RIDGE_MOVES = 1.0
"""A peak moves (``PeakRidge.moves``) when its path spans at least this many of its widths."""
RIDGE_DRIFTS, RIDGE_SCALES, RIDGE_ORDER, RIDGE_ORDER_BLOCKS = 0.1, 0.15, 0.9, 6
"""A peak drifts (``PeakRidge.drifts``) when it moves, or when its centre goes one way through the blocks (rank
correlation with the block at least ``RIDGE_ORDER`` in magnitude, over at least ``RIDGE_ORDER_BLOCKS`` blocks) by at
least ``RIDGE_SCALES`` of its position and ``RIDGE_DRIFTS`` of its width: a broad correlation peak, as wide as its q,
moves by a sixth of its q in a fraction of its width while the shape of the whole curve scales with it. (A sharp peak
that moves by a sixth of its q moves by many widths.)"""
PAD_RISE_NOISE, PAD_RISE_SHARE, PAD_END_POINTS = 3.0, 0.05, 5
"""The ends of a curve are padded with its lowest value, so that a peak cut by the edge of the detector is measured
from its free side; a peak whose base lies at such an end must still rise above the level at that end (the mean of
its last ``PAD_END_POINTS`` points) by this many times the noise and this share of its prominence: a wiggle on a flat
stretch at the end (a Guinier plateau beside the beam stop) is no peak."""


@dataclass(frozen=True)
class FoundPeak:
    """A peak of one curve, in grid points: its centre (midway between its half-prominence points), its full width
    at half prominence, its prominence and its two half-prominence points."""

    centre: float
    width: float
    prominence: float
    left: float
    right: float


@dataclass(frozen=True)
class PeakRidge:
    """The path of one peak through the blocks of a map (NaN: a block where it was not, or no longer, found)."""

    rows: np.ndarray
    """Middle row of each block."""
    position: np.ndarray
    """The peak's centre in each block (x unit of the map)."""
    fwhm: np.ndarray
    """Its full width at half prominence (x unit)."""

    def followed(self) -> np.ndarray:
        return np.isfinite(self.position) & np.isfinite(self.fwhm)

    def window(self) -> Optional[tuple[float, float]]:
        """From one width before the lowest to one width after the highest centre of the path."""
        kept = self.followed()
        if not kept.any():
            return None
        return (float(np.min(self.position[kept] - self.fwhm[kept])),
                float(np.max(self.position[kept] + self.fwhm[kept])))

    def span(self) -> float:
        """How far the centre moves, in widths (the median width of the path)."""
        kept = self.followed()
        width = float(np.median(self.fwhm[kept])) if kept.sum() >= 2 else 0.0
        return float(np.ptp(self.position[kept]) / width) if width > 0 else 0.0

    def moves(self) -> bool:
        return self.span() >= RIDGE_MOVES

    def drifts(self) -> bool:
        """It moves (``moves``), or moves one way by ``RIDGE_SCALES`` of its position (``RIDGE_ORDER``)."""
        if self.moves():
            return True
        kept = self.followed()
        if kept.sum() < RIDGE_ORDER_BLOCKS or self.span() < RIDGE_DRIFTS:
            return False
        position = self.position[kept]
        middle = float(np.median(np.abs(position)))
        if middle <= 0 or float(np.ptp(position)) < RIDGE_SCALES * middle:
            return False
        return abs(_rank_correlation(self.rows[kept], position)) >= RIDGE_ORDER

    def _courses(self) -> list:
        """The centres, and for a peak on the positive side also 1/centre (a length 2π/q: growth steady in d bows
        in q)."""
        kept = self.followed()
        position = self.position[kept]
        return [position, 1.0 / position] if position.size and float(np.min(position)) > 0 else [position]

    def levelled(self) -> bool:
        """Its centre has stopped moving by the last blocks (``stages.levelled`` of the centres' five-block running
        median from six blocks on, as the progress of a change is smoothed), in q and, for a peak on the positive
        side, in 1/q: a length that grows at one rate slows down in q."""
        kept = self.followed()
        if kept.sum() < 3:
            return False
        courses = self._courses()
        if kept.sum() >= 6:  # (as the progress of a change: shorter paths are taken as they are)
            courses = [np.array([np.median(course[max(0, i - 2):i + 3]) for i in range(course.size)])
                       for course in courses]
        return all(levelled(course, self.rows[kept]) for course in courses)

    def followed_to_the_end(self) -> bool:
        """It is still followed in the last fifth of the blocks (at least the last two): a path that ends earlier
        lost its peak (it faded or left the range), and says nothing about the last frames."""
        followed = self.followed()
        return bool(followed[-max(2, followed.size // 5):].any())

    def steady_move(self, share: float = 0.8) -> bool:
        """The peak was followed through at least ``share`` of the blocks, drifts (``drifts``: by a width or more, or
        one way by a sixth of its position), and its centre keeps one course in q or in 1/q (``changes_course`` with
        the gap of a single trace)."""
        kept = self.followed()
        if kept.sum() < max(6, math.ceil(share * kept.size)) or not self.drifts():
            return False  # (steady in q or in 1/q: a length that grows at one rate bows in q)
        return any(not changes_course(self.rows[kept], course, TRACE_GAP) for course in self._courses())


def _rank_correlation(a, b) -> float:
    """Spearman's rank correlation of two sequences, tied values given their mean rank (0 when either is constant):
    a centre that stays put and steps once at the end is no ordered drift."""
    from scipy.stats import rankdata

    ranks_a, ranks_b = rankdata(np.asarray(a, dtype=float)), rankdata(np.asarray(b, dtype=float))
    if np.ptp(ranks_a) == 0 or np.ptp(ranks_b) == 0:
        return 0.0
    return float(np.corrcoef(ranks_a, ranks_b)[0, 1])


def side_columns(x, image) -> Optional[np.ndarray]:
    """For a signed cut (points on both sides of x = 0): the columns of the x > 0 half from the first minimum beyond
    its central peak, where a default window and the strongest peak are looked for. The specular reflection and the
    tail of the beam at x = 0 are no peak a window or a d is about. The minimum is that of the first or the last
    quarter of the rows, whichever lies nearer x = 0: a mean over all rows blurs a side peak that moves into the
    central peak's flank. A quarter whose curve only falls gives none, and with none from either the half starts at
    x > 0. ``None`` for any other cut, or when fewer than seven points are left."""
    from scipy.ndimage import gaussian_filter1d

    x, image = np.asarray(x, dtype=float), np.asarray(image)
    finite = x[np.isfinite(x)]
    if not (finite.size > 1 and float(finite.min()) < 0.0 < float(finite.max())):
        return None
    positive = np.flatnonzero(np.isfinite(x) & (x > 0))
    quarter = max(1, image.shape[0] // 4)
    starts = []
    for rows in (image[:quarter], image[-quarter:]):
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
    return columns if columns.size >= 7 else None


def peak_path(x, image) -> Optional[PeakRidge]:
    """The path through the rows of the strongest peak of the first quarter of the rows (on the side beyond the
    central peak of a signed cut, ``side_columns``); ``None`` without one."""
    x, image = np.asarray(x, dtype=float), np.asarray(image)
    columns = side_columns(x, image)
    if columns is not None:
        x, image = x[columns], image[:, columns]
    quarter = max(1, image.shape[0] // 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, left out
        early = np.nanmean(image[:quarter].astype(float), axis=0)
    found = strongest_peak(early, keep_from_ends=2)
    return None if found is None else follow_peak(image, x, found)


def strongest_peak(profile, *, keep_from_ends: int = 0, near: Optional[tuple[float, float]] = None
                   ) -> Optional[FoundPeak]:
    """The most prominent peak of ``profile`` (NaN filled across by straight lines), not within ``keep_from_ends``
    points of either end, inside ``near`` (grid points) when given, standing out of the curve's noise by
    ``RIDGE_STANDS``; ``None`` when there is none."""
    from scipy.signal import find_peaks, peak_widths

    values = np.asarray(profile, dtype=float)
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size < 7:
        return None
    first, last = int(finite[0]), int(finite[-1])
    filled = np.interp(np.arange(first, last + 1), finite, values[finite])
    # Both ends padded with the lowest value: a peak whose flank the edge of the detector cuts (a correlation peak
    # that comes in from high q) takes its prominence from its free side, not from the edge high up its flank.
    padded = np.concatenate(([filled.min()], filled, [filled.min()]))
    peaks, found = find_peaks(padded, prominence=0.0)
    steps = np.diff(values, 2)  # (of the data: the straight lines across gaps have no noise)
    steps = steps[np.isfinite(steps)]
    noise = 1.4826 * float(np.median(np.abs(steps))) / math.sqrt(6.0) if steps.size else 0.0
    inside = (peaks >= 2) & (peaks <= padded.size - 3)  # (not an end of the data: no peak whose top lies beyond it)
    for index in np.flatnonzero(inside):  # a base at a padded end: the peak must rise above the data on that side
        point, needed = peaks[index] - 1, max(PAD_RISE_NOISE * noise, PAD_RISE_SHARE * found["prominences"][index])
        end, deep = PAD_END_POINTS, RIDGE_STANDS * noise  # (deep: a trough on that side, the pad not needed)
        if (found["left_bases"][index] == 0 and filled[point] - filled[:point].min() < deep
                and filled[point] - filled[:min(end, point)].mean() < needed):
            inside[index] = False  # (a wiggle on a flat stretch at the end, not a peak cut by the edge)
        if (found["right_bases"][index] == padded.size - 1 and filled[point] - filled[point + 1:].min() < deep
                and filled[point] - filled[max(point + 1, filled.size - end):].mean() < needed):
            inside[index] = False
    peaks, found = peaks[inside], {key: value[inside] for key, value in found.items()}
    if not peaks.size:
        return None
    where = peaks - 1 + first
    keep = (where >= keep_from_ends) & (where <= values.size - 1 - keep_from_ends)
    keep &= (found["prominences"] >= RIDGE_STANDS * noise) & (found["prominences"] > 0)
    if near is not None:
        keep &= (where >= near[0]) & (where <= near[1])
    if not keep.any():
        return None
    best = int(np.flatnonzero(keep)[np.argmax(found["prominences"][keep])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (a peak at the end of the data: its width runs to the end)
        width, _height, left, right = peak_widths(padded, peaks[[best]], rel_height=0.5,
                                                  prominence_data=tuple(found[key][[best]] for key in
                                                                        ("prominences", "left_bases", "right_bases")))
    left, right = float(left[0]) - 1 + first, float(right[0]) - 1 + first
    if not (width[0] > 0):
        return None
    return FoundPeak(0.5 * (left + right), float(width[0]), float(found["prominences"][best]), left, right)


def follow_peak(image, x, start: FoundPeak, blocks: int = RIDGE_BLOCKS) -> Optional[PeakRidge]:
    """The path of ``start`` (a peak of the first frames' mean curve) through ``blocks`` blocks of the rows of
    ``image``: from the first block in which it is found near ``start``, the most prominent peak within
    ``RIDGE_REACH`` widths of where it was, its width within ``1 / RIDGE_SAME_WIDTH`` and ``RIDGE_SAME_WIDTH`` times
    the last one (a narrower or wider one is another peak, or noise where the peak faded; the width carried on is
    kept within half and twice the last); the path ends at the first block with data but without one (a block
    without data, a beam loss, is passed over). ``None`` when no block has it."""
    image = np.asarray(image, dtype=float)
    x = np.asarray(x, dtype=float)
    if image.ndim != 2 or not image.shape[0] or image.shape[1] != x.size or x.size < 7:
        return None
    groups = [group for group in np.array_split(np.arange(image.shape[0]), min(blocks, image.shape[0])) if group.size]
    rows = np.array([float(np.mean(group)) for group in groups])
    position, fwhm = np.full(rows.size, np.nan), np.full(rows.size, np.nan)
    centre, width, started = start.centre, start.width, False
    points = np.arange(x.size, dtype=float)
    for index, group in enumerate(groups):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, filled across
            profile = np.nanmean(image[group], axis=0)
        if np.isfinite(profile).sum() < 7:
            continue  # (no data in this block: the path goes on in the next)
        reach = RIDGE_REACH * width
        found = strongest_peak(profile, near=(centre - reach, centre + reach))
        if found is not None and not width / RIDGE_SAME_WIDTH <= found.width <= RIDGE_SAME_WIDTH * width:
            found = None  # (a peak a third as wide or three times wider is another: noise where it faded)
        if found is None:
            if started:
                break
            continue
        started = True
        width = min(max(found.width, 0.5 * width), 2.0 * width)
        centre = found.centre
        position[index] = float(np.interp(centre, points, x))
        fwhm[index] = float(np.interp(centre + 0.5 * width, points, x) - np.interp(centre - 0.5 * width, points, x))
    return PeakRidge(rows, position, fwhm) if started else None


__all__ = ["FoundPeak", "PAD_END_POINTS", "PAD_RISE_NOISE", "PAD_RISE_SHARE", "PeakRidge", "RIDGE_BLOCKS",
           "RIDGE_DRIFTS", "RIDGE_MOVES", "RIDGE_ORDER", "RIDGE_ORDER_BLOCKS", "RIDGE_REACH", "RIDGE_SAME_WIDTH",
           "RIDGE_SCALES", "RIDGE_STANDS", "follow_peak", "peak_path", "side_columns", "strongest_peak"]

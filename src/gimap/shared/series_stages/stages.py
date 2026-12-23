"""Stages of a series: where along the frames the curves change course.

The scores of the main components are cut into stages, each followed by a straight line in frame
order (optimal segmentation by dynamic programming): a steady drift stays one stage, a boundary is
where the direction or the pace of the change switches. A stage is added only while it explains at
least ``GAIN`` of the change one stage leaves unexplained (real curves are not exactly piecewise
straight, so a noise criterion alone would keep splitting) and more than noise would (a BIC-like
penalty with the noise from second differences, so a still series stays one stage).

A boundary is kept only where the intensity itself changes course: at the q that vary most around it, the
intensity must depart from one straight line in the frames (``steady_across``). A change steady in intensity
bends in log I, and such a bend alone is no stage.

A stage is a description, not a phase: a smooth change is also cut where its pace bends. What
changes between stages (which q grows or falls, relative to the rest of the curve) says whether a
boundary is structural.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from .comparable import Comparable, OddFrame, comparable, odd_frames, principal, with_dim, with_steps

MOST = 8
"""Most stages offered."""
SHORTEST = 5
"""Fewest frames in a stage."""
GAIN = 0.05
"""Share of the one-stage residual each further stage must explain."""
MAX_ROWS = 1500
"""Longer series are averaged in blocks of consecutive frames before they are cut."""
CHANGES_SHOWN = 3
STEADY_GAP = 0.04
"""Smallest departure of the best line with a bend or a step from one straight line that makes a change of course of
the common course, as a share of the change (a pace that changes 1.5 times halfway departs by 0.05, 2.5 times by
0.11, an induction period of a sixth of the series by 0.1; a drift of every peak by half a width by 0.01–0.03) …"""
TRACE_GAP = 0.15
"""… and of the intensity at one q, which bends under a moving peak (up to 0.07 for a drift by one to two widths): a
second process that starts, steps or stops while the first runs on …"""
STEADY_NOISE = 3.0
"""… and in noise levels (a straight trend in noise reaches it in about 2 % of the courses of 12 frames, under 1 %
from 20)."""
STEADY_BINS = 2
"""Bins on each side averaged with a most-changing bin."""
LEVELLED = 0.15
"""The change has levelled off when the slope over its last fifth is below this share of the steepest slope."""


@dataclass(frozen=True)
class StageChange:
    stage: int
    """The later stage (2 = from stage 1 to stage 2)."""
    rises: tuple
    """``(q, percent)`` where the curve grows most relative to the rest of it."""
    falls: tuple

    def text(self) -> str:
        grows = ", ".join(f"{q:.4g} (+{percent:.0f} %)" for q, percent in self.rises)
        drops = ", ".join(f"{q:.4g} ({percent:.0f} %)" for q, percent in self.falls)
        parts = [f"grows most at q {grows}" if grows else "", f"falls most at q {drops}" if drops else ""]
        return f"Stage {self.stage - 1} → {self.stage}: " + "; ".join(part for part in parts if part)


@dataclass(frozen=True)
class SeriesStages:
    q: np.ndarray
    """The q points compared."""
    rows: int
    odd: tuple
    """``OddFrame``s: left out of the components and the cut, still assigned to a stage."""
    explained: np.ndarray
    scores: np.ndarray
    """``(rows, k)``: every frame in the space of the main components."""
    level: np.ndarray
    """Every frame's mean log10 I over the compared q (its overall intensity)."""
    boundaries: dict
    """Number of stages → the rows where stages 2, 3, … begin."""
    unexplained: dict
    """Number of stages → the share of the one-stage residual left."""
    suggested: int
    count: int
    """The number shown: ``suggested`` unless chosen."""
    changes: dict
    """Number of stages → ``StageChange`` per boundary."""
    representatives: dict
    """Number of stages → per stage, the frame nearest to its mean curve."""
    half_row: Optional[int] = None
    """The first frame by which half of the change (main component) has happened."""
    ninety_row: Optional[int] = None
    """The first frame by which 90 % has happened; None while the change has not levelled off."""
    steady: tuple = ()
    """Rows where a boundary was found and left out: the intensity changes at one steady rate across them."""

    @property
    def edges(self) -> tuple:
        return (0, *self.boundaries.get(self.count, ()), self.rows)

    @property
    def odd_rows(self) -> frozenset:
        return frozenset(frame.row for frame in self.odd)

    def stage_of(self, row: int) -> int:
        """1-based stage of a frame."""
        edges = self.edges
        return int(np.searchsorted(np.asarray(edges[1:-1]), int(row), side="right")) + 1

    def ranges(self) -> list[tuple[int, int]]:
        """``(first, last)`` row of every stage."""
        edges = self.edges
        return [(edges[i], edges[i + 1] - 1) for i in range(len(edges) - 1)]

    def stage_changes(self) -> tuple:
        return self.changes.get(self.count, ())

    def stage_representatives(self) -> tuple:
        return self.representatives.get(self.count, ())

    def with_count(self, count: int) -> "SeriesStages":
        if count not in self.boundaries:
            raise ValueError(f"{count} stages were not computed (1–{max(self.boundaries)}).")
        return replace(self, count=int(count))


# -- the cut --------------------------------------------------------------------------------------

def _segment_costs(scores: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``cost[i, j]``: squared residual of straight lines (in ``t``) through rows ``i … j-1``."""
    n = len(scores)

    def cumulative(values):
        return np.concatenate([np.zeros((1,) + values.shape[1:]), np.cumsum(values, axis=0)])

    s1, st, stt = cumulative(np.ones(n)), cumulative(t), cumulative(t * t)
    sx, stx, sxx = cumulative(scores), cumulative(t[:, None] * scores), cumulative(np.sum(scores ** 2, axis=1))
    cost = np.full((n + 1, n + 1), np.inf)
    for i in range(n):
        j = np.arange(i + 1, n + 1)
        m = s1[j] - s1[i]
        spread_t = (stt[j] - stt[i]) - (st[j] - st[i]) ** 2 / m
        total_x = sx[j] - sx[i]
        cross = (stx[j] - stx[i]) - (st[j] - st[i])[:, None] * total_x / m[:, None]
        residual = (sxx[j] - sxx[i]) - np.sum(total_x ** 2, axis=1) / m
        safe = np.where(spread_t > 1e-12, spread_t, 1.0)
        slope_part = np.where(spread_t > 1e-12, np.sum(cross ** 2, axis=1) / safe, 0.0)
        cost[i, j] = np.maximum(residual - slope_part, 0.0)
    return cost


def segment(scores, t=None, *, most: int = MOST, shortest: int = SHORTEST) -> dict:
    """Number of stages → ``(cost, boundaries)`` (boundaries as positions in ``scores``)."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    t = np.arange(n, dtype=float) if t is None else np.asarray(t, dtype=float)
    cost = _segment_costs(scores, t)
    for i in range(n + 1):
        cost[i, i + 1:min(n + 1, i + shortest)] = np.inf
    best = np.full((most + 1, n + 1), np.inf)
    back = np.zeros((most + 1, n + 1), dtype=int)
    best[1] = cost[0]
    for k in range(2, most + 1):
        for j in range(1, n + 1):
            total = best[k - 1, :j] + cost[:j, j]
            i = int(np.argmin(total))
            best[k, j], back[k, j] = total[i], i
    found = {}
    for k in range(1, most + 1):
        if not math.isfinite(best[k, n]):
            break
        bounds, j = [], n
        for level in range(k, 1, -1):
            j = int(back[level, j])
            bounds.append(j)
        found[k] = (float(best[k, n]), tuple(sorted(bounds)))
    return found


def noise_penalty(scores) -> float:
    """What one more stage would explain in a series of pure noise (BIC-like): (2k + 1) log n times the
    noise variance per component, the noise taken from second differences (a straight drift is not noise)."""
    scores = np.asarray(scores, dtype=float)
    n, k = scores.shape
    if n < 4:
        return 0.0
    second = scores[2:] - 2.0 * scores[1:-1] + scores[:-2]
    per_component = float(np.median(np.sum(second ** 2, axis=1))) / 6.0 / k
    return per_component * (2 * k + 1) * math.log(n)


def choose(found: dict, gain: float = GAIN, penalty: float = 0.0) -> int:
    """The number of stages: add one while it explains at least ``gain`` of the one-stage residual and
    more than ``penalty`` (what noise would explain)."""
    total = found[1][0]
    if total <= 0:
        return 1
    chosen = 1
    for k in sorted(found)[1:]:
        if (found[k - 1][0] - found[k][0]) < max(gain * total, penalty):
            break
        chosen = k
    return chosen


# -- what a stage is ------------------------------------------------------------------------------

def _picked(difference: np.ndarray, q: np.ndarray) -> dict:
    """Sign → up to ``CHANGES_SHOWN`` bins of the largest ``sign · difference``, each more than 2 % of the q span
    from the others."""
    spacing = 0.02 * float(np.nanmax(q) - np.nanmin(q))
    picked = {}
    for sign in (1, -1):
        values = np.where(np.isfinite(difference), sign * difference, -np.inf)
        chosen = []
        for index in np.argsort(-values):
            if len(chosen) == CHANGES_SHOWN or values[index] <= 0:
                break
            if all(abs(q[index] - q[other]) > spacing for other in chosen):
                chosen.append(int(index))
        picked[sign] = chosen
    return picked


def _most_varying(variation: np.ndarray, q: np.ndarray) -> list:
    """Up to ``2 · CHANGES_SHOWN`` bins of the largest ``variation``, each more than 2 % of the q span from the
    others."""
    spacing = 0.02 * float(np.nanmax(q) - np.nanmin(q))
    values = np.where(np.isfinite(variation), variation, -np.inf)
    chosen = []
    for index in np.argsort(-values):
        if len(chosen) == 2 * CHANGES_SHOWN or values[index] <= 0:
            break
        if all(abs(q[index] - q[other]) > spacing for other in chosen):
            chosen.append(int(index))
    return chosen


def _stage_mean(log: np.ndarray, first: int, end: int, kept: np.ndarray) -> np.ndarray:
    rows = kept[(kept >= first) & (kept < end)]
    return np.nanmean(log[rows if rows.size else np.arange(first, end)], axis=0)


def _changes(log: np.ndarray, q: np.ndarray, edges: Sequence[int], kept: np.ndarray) -> tuple:
    means = [_stage_mean(log, first, end, kept) for first, end in zip(edges[:-1], edges[1:])]
    changes = []
    for stage in range(1, len(means)):
        difference = means[stage] - means[stage - 1]
        difference = difference - np.nanmean(difference)
        picked = {sign: tuple((float(q[i]), float(100.0 * (10 ** difference[i] - 1.0))) for i in chosen)
                  for sign, chosen in _picked(difference, q).items()}
        changes.append(StageChange(stage=stage + 1, rises=picked[1], falls=picked[-1]))
    return tuple(changes)


# -- a boundary or a steady change ----------------------------------------------------------------

def _least_squares(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    return design @ coefficients


def _trace_noise(t: np.ndarray, y: np.ndarray, rss: float) -> float:
    """The scatter of one frame's value: from the second differences of evenly spaced neighbours (a straight trend
    has none; frames left out as odd leave gaps, which are skipped), else from the two-segment fit's residuals."""
    steps = np.diff(t)
    even = np.isclose(steps[1:], steps[:-1])
    second = (y[2:] - 2.0 * y[1:-1] + y[:-2])[even]
    if second.size >= 3:
        return float(np.median(np.abs(second))) / 0.6745 / math.sqrt(6.0)
    return math.sqrt(rss / max(1, t.size - 3))


def changes_course(t, y, gap: float = STEADY_GAP) -> bool:
    """Whether ``y(t)`` departs from one straight line: the best of two straight segments joined at a frame and a
    line with a step (each part at least three frames) departs from the least-squares line, somewhere, by ``gap`` of
    its range and ``STEADY_NOISE`` noise levels. A jump, a turn, a change of pace or an induction period departs; a
    steady trend, or a flat one, does not. The noise is taken from the data (``_trace_noise``), not from error bars,
    which may be under-estimated."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    good = np.isfinite(t) & np.isfinite(y)
    order = np.argsort(t[good], kind="stable")
    t, y = t[good][order], y[good][order]
    if t.size < 6:
        return True  # too few frames to call it steady
    ones = np.ones_like(t)
    line = _least_squares(np.column_stack([ones, t]), y)
    best, rss = line, math.inf
    designs = [np.maximum(0.0, t - knot) for knot in t[2:-2]]  # a bend at a frame
    designs += [(t >= knot).astype(float) for knot in t[3:-2]]  # a step before a frame (an odd change at mid-series)
    for extra in designs:
        fitted = _least_squares(np.column_stack([ones, t, extra]), y)
        residual = float(np.sum((y - fitted) ** 2))
        if residual < rss:
            best, rss = fitted, residual
    departure, span = float(np.max(np.abs(best - line))), float(np.ptp(best))
    if not departure > 0.0 or not departure > 1e-12 * float(np.max(np.abs(y))) or not span > 0.0:
        return False  # a flat trace keeps its course
    noise = _trace_noise(t, y, rss)
    return departure >= gap * span and departure >= STEADY_NOISE * noise


def common_course(traces: np.ndarray) -> np.ndarray:
    """The score of the first principal component of ``traces`` (frames × traces, each minus its mean): the course
    all of them follow when one process changes the curve. Linear mixing keeps a steady process straight in it, and a
    drift of the peaks to first order. The traces are not scaled: they are intensities relative to the frame's
    geometric mean, in which a weak peak that grows several times changes as much as a strong one that fades by a
    fifth; scaled to equal spread, the traces of slow, small changes outweighed it (a weak phase with a late start
    or a change of pace was missed), and scaled by their noise, the flanks of drifting peaks split a steady drift."""
    centred = traces - traces.mean(axis=0)
    left, values, _ = np.linalg.svd(centred, full_matrices=False)
    return left[:, 0] * values[0]


def steady_across(x: np.ndarray, q: np.ndarray, edges: Sequence[int], index: int, kept: np.ndarray,
                  level: Optional[np.ndarray] = None) -> bool:
    """Whether the intensity changes at one steady rate across the boundary ``edges[index]``: at the
    ``2 · CHANGES_SHOWN`` bins that vary most over the kept frames of both stages (each averaged with
    ``STEADY_BINS`` neighbours on each side; the variation, not the difference of the stage means, so that a
    change that turns back is seen), neither their common course (``common_course``, gap ``STEADY_GAP``) nor one
    of them (gap ``TRACE_GAP``) changes course (``changes_course``). ``x``: log10 of the intensity (minus each
    frame's mean level), so ``10 ** x`` is the intensity relative to its geometric mean. With ``level`` (each
    frame's mean log10 intensity) the same test is also made on the absolute intensities when the frames' mean
    intensity keeps one course itself (no jump of the beam): a ring that grows at a steady rate while a halo fades
    changes the frames' level, and relative to it the ring's intensity bends although nothing in the sample changes
    its course."""
    first, at, end = edges[index - 1], edges[index], edges[index + 1]
    rows = kept[(kept >= first) & (kept < end)]
    if rows.size < 6:
        return False
    variation = np.nanstd(x[rows], axis=0)
    bins = _most_varying(variation, q)
    if not bins:
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        shape = 10.0 ** x[rows]
    traces = np.column_stack([np.nanmean(shape[:, max(0, centre - STEADY_BINS):centre + STEADY_BINS + 1], axis=1)
                              for centre in bins])
    if _keeps_course(rows, traces):
        return True
    levels = None if level is None else np.asarray(level, dtype=float)[rows]
    if levels is None or not np.all(np.isfinite(levels)):
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.nanmean(10.0 ** (x[rows] + levels[:, None]), axis=1)  # (each frame's mean intensity: linear in a mix)
        if not np.all(np.isfinite(mean)) or changes_course(rows, mean, STEADY_GAP):
            return False  # (a jump of the beam, or a change of pace of the whole curve)
        return _keeps_course(rows, traces * 10.0 ** levels[:, None])


def _keeps_course(rows: np.ndarray, traces: np.ndarray) -> bool:
    """Neither one trace (gap ``TRACE_GAP``) nor their common course (``STEADY_GAP``) changes course."""
    if any(changes_course(rows, trace, TRACE_GAP) for trace in traces.T):
        return False
    finite = np.all(np.isfinite(traces), axis=1)
    return finite.sum() >= 6 and not changes_course(rows[finite], common_course(traces[finite]))


def _scaled_level(level: np.ndarray, scale) -> np.ndarray:
    """Each frame's mean log10 intensity, per unit exposure where ``scale`` (1 / exposure) is given."""
    level = np.asarray(level, dtype=float)
    if scale is None:
        return level
    with np.errstate(divide="ignore", invalid="ignore"):
        return level + np.log10(np.asarray(scale, dtype=float))


def _representatives(x: np.ndarray, edges: Sequence[int], kept: np.ndarray) -> tuple:
    rows = []
    for first, end in zip(edges[:-1], edges[1:]):
        members = kept[(kept >= first) & (kept < end)]
        if not members.size:
            members = np.arange(first, end)
        mean = x[members].mean(axis=0)
        rows.append(int(members[np.argmin(np.sum((x[members] - mean) ** 2, axis=1))]))
    return tuple(rows)


def oriented(parts, rows):
    """Components turned so that each rises from the first frames to the last (their sign is arbitrary)."""
    rows = np.asarray(rows, dtype=int)
    if rows.size < 2:
        return parts
    edge = max(1, min(10, rows.size // 4))
    change = parts.scores[rows[-edge:]].mean(axis=0) - parts.scores[rows[:edge]].mean(axis=0)
    sign = np.where(change < 0, -1.0, 1.0)
    return replace(parts, scores=parts.scores * sign, loadings=parts.loadings * sign[:, None])


def levelled(smooth, rows) -> bool:
    """Whether a change has levelled off: the slope of a straight line over its last fifth (at least 3 values)
    is below ``LEVELLED`` of the steepest such slope along it."""
    smooth, rows = np.asarray(smooth, dtype=float), np.asarray(rows, dtype=float)
    width = max(3, smooth.size // 5)
    slopes = [abs(np.polyfit(rows[i:i + width], smooth[i:i + width], 1)[0]) for i in range(smooth.size - width + 1)]
    steepest = max(slopes)
    return steepest > 0 and slopes[-1] < LEVELLED * steepest


def progress(values, rows) -> tuple[Optional[int], Optional[int]]:
    """The rows by which half and 90 % of the change of ``values`` (in row order) have happened; the 90 % row only
    once the change has levelled off (``levelled``): before, the change still goes on."""
    values, rows = np.asarray(values, dtype=float), np.asarray(rows)
    if values.size < 6:
        return None, None
    smooth = np.array([np.median(values[max(0, i - 2):i + 3]) for i in range(values.size)])
    start = np.median(smooth[:max(1, min(5, smooth.size // 5))])
    end = np.median(smooth[-max(1, min(10, smooth.size // 5)):])
    if abs(end - start) < 1e-12:
        return None, None
    share = (smooth - start) / (end - start)
    found = []
    for limit in (0.5, 0.9):
        reached = np.flatnonzero(share >= limit)
        found.append(int(rows[reached[0]]) if reached.size else None)
    return found[0], found[1] if levelled(smooth, rows) else None


# -- all of it ------------------------------------------------------------------------------------

def find_stages(q, image, *, q_range: Optional[Sequence[float]] = None, shape_only: bool = True,
                most: int = MOST, shortest: int = SHORTEST, gain: float = GAIN,
                data: Optional[Comparable] = None, scale=None) -> SeriesStages:
    """Odd frames, main components, stages (1 … ``most``) and what changes, for a series of curves. ``scale``: a
    factor per row for the intensity frames with nearly none are found by (``dim_frames``; 1 / exposure)."""
    image = np.asarray(image)
    if image.shape[0] < 3:
        raise ValueError("At least three frames are needed to find stages.")
    data = data or comparable(q, image, q_range=q_range, shape_only=shape_only)
    image = np.asarray(image, dtype=float)
    odd: tuple[OddFrame, ...] = with_steps(with_dim(odd_frames(data), image[:, data.columns], scale), data.level,
                                           scale)  # (a frame dimmer or brighter than both its neighbours alone)
    odd_rows = {frame.row for frame in odd}
    kept = np.array([row for row in range(image.shape[0]) if row not in odd_rows], dtype=int)
    if kept.size < 3:
        raise ValueError(f"At least {shortest} frames besides the odd ones are needed to find stages.")
    parts = principal(data.x, kept)
    parts = oriented(parts, kept)
    block = max(1, math.ceil(kept.size / MAX_ROWS))
    starts = kept[::block]
    scores = np.array([parts.scores[kept[i:i + block]].mean(axis=0) for i in range(0, kept.size, block)])
    found = segment(scores, starts.astype(float), most=most, shortest=max(1, math.ceil(shortest / block)))
    if 1 not in found:  # fewer frames than one stage needs (3 or 4, or more with odd frames left out)
        raise ValueError(f"At least {shortest} frames besides the odd ones are needed to find stages." if odd
                         else f"At least {shortest} frames are needed to find stages.")
    suggested = choose(found, gain, noise_penalty(scores))
    with np.errstate(invalid="ignore", divide="ignore"):
        log = np.where(image > 0, np.log10(image), np.nan)[:, data.columns]
    boundaries, changes, representatives = {}, {}, {}
    total = found[1][0]
    for count, (_cost, bounds) in found.items():
        rows = tuple(int(starts[b]) for b in bounds)
        boundaries[count] = rows
        edges = (0, *rows, image.shape[0])
        changes[count] = _changes(log, data.q, edges, kept)
        representatives[count] = _representatives(data.x, edges, kept)
    steady = set()
    while suggested > 1:  # a boundary where the intensity keeps one steady rate is no stage
        edges = (0, *boundaries[suggested], image.shape[0])
        flat = {edges[i] for i in range(1, len(edges) - 1)
                if steady_across(data.x, data.q, edges, i, kept, _scaled_level(data.level, scale))}
        if not flat:
            break
        steady |= flat
        suggested -= 1
    half, ninety = progress(parts.scores[kept, 0], kept) if suggested > 1 else (None, None)
    return SeriesStages(
        q=data.q, rows=int(image.shape[0]), odd=odd, explained=parts.explained, scores=parts.scores, level=data.level,
        boundaries=boundaries, unexplained={k: (c / total if total > 0 else 0.0) for k, (c, _b) in found.items()},
        suggested=suggested, count=suggested, changes=changes, representatives=representatives,
        half_row=half, ninety_row=ninety, steady=tuple(sorted(steady)),
    )


__all__ = [
    "GAIN", "MOST", "SHORTEST", "SeriesStages", "StageChange", "changes_course", "choose", "find_stages", "levelled",
    "noise_penalty", "oriented", "progress", "segment", "steady_across",
]

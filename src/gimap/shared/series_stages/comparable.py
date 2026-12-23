"""Curves of a series made comparable, the frames that do not belong, and the main directions of change.

* ``comparable``: log10 I on the bins measured in (nearly) every frame, optionally with each frame's
  mean level removed — an overall intensity change (beam, thickness, exposure) is then not a new
  structure; the level is kept separately.
* ``odd_frames``: a frame compared with the frames before it and with those after it (the median of
  ``NEIGHBOURS`` on each side), before any principal components (an odd frame would otherwise become a
  component of its own). It is odd when it matches neither side, by far more than the series moves from
  frame to frame there — a frame right after a sudden change matches the frames that follow, and a fast
  but steady change moves its neighbours too. Two measures, either one suffices:

  - over the whole curve (RMS): a frame that is different everywhere;
  - in the few bins (``NARROW_BINS``) where it differs from both sides *in the same direction*: a spike.
    Over the whole curve a spike is diluted — a hot column 25× too bright in 1 % of the bins is 1.4 in
    log10 there but only ~0.14 RMS, under 4× a typical step of a noisy series — so it needs its own
    measure. The same direction keeps real changes out: a steady change differs in opposite directions
    from the frames before and after, a step matches the frames on one side.

  A difference concentrated in a few bins is the detector (a flickering hot spot, a hot column, a module
  edge) rather than the sample. An odd frame does not vote for its neighbours: the search is repeated
  without it, so two or three glitched frames in a row, or two at the end of the series, are all found
  (before, only the middle or the outermost one); four or more alike are a state of their own (at the
  ends: from three). At an end only one side can be compared, so a change in the first or last one or
  two frames cannot be told from an artefact: it is reported as odd, with its reason, as before.
* ``principal``: principal components of the rows kept, every row projected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

# Two log10 intensities, each centred on a row mean. Each of the four
# terms can contribute half a float32 epsilon of relative rounding.
SINGLE_LOG_ROUNDOFF = 2 * np.finfo(np.float32).eps / np.log(10.0)
BATCH_LOG_ROUNDOFF = 2e-7 / np.log(10.0)  # eight significant decimal digits

COVERAGE = 0.95
"""A bin is compared when this share of the frames has data there."""
ODD_RATIO = 5.0
"""An odd frame differs from both sides this many times more than the series moves per frame there …"""
ODD_FLOOR = 5.0
"""… and this many times more than a typical step between frames (not just noise in a still series)."""
SPIKE_RATIO = 8.0
"""… or, in its few most different bins, from both sides in the same direction this many times more than
those bins move per frame there. Higher than ``ODD_RATIO`` because these bins are the largest of the frame:
in noise alone they reach ~3.5× (measured on Gaussian and few-count Poisson series of 5–3200 frames), where
the whole curve stays under 1×. A spike of 10× in 1 % of the bins moves the whole curve by about one step, so
one too small to be found here hardly bends the components."""
NEIGHBOURS = 3
"""Frames on each side a frame is compared with."""
NARROW_BINS = 0.01
"""Share of the bins that holds the difference of a detector artefact …"""
NARROW_SHARE = 0.8
"""… and how much of the difference it holds."""
PASSES = 3
"""The search for odd frames is repeated at most this often, each time without the odd frames found."""
ROBUST = 1.4826
"""Median of |x| → standard deviation for normally distributed x."""
DIM_SHARE = 0.05
"""A frame, or a run of frames, darker than this share of the series' median intensity …"""
DIM_STEP = 5.0
"""… and this many times darker (its median frame) than the frames on either side of it had no beam (a shutter
closed, a beam partly or wholly lost): a sample that grows from nothing brightens by small steps and is not caught."""
DIM_REASON = "{percent} % of the series' median intensity: probably no beam (shutter closed or beam lost)"
STEP = math.log10(1.5)
"""A frame whose overall intensity (mean log10 I) departs by more than this (a factor 1.5) from the mean of the frames
on either side of it, while those two agree within half that departure, is odd for its intensity alone: growth
brightens or dims a series by small steps, a beam drop, an attenuator or a shorter exposure in one frame."""
STEP_REASON = ("{percent} % of the intensity of the frames beside it, with their shape: a shorter exposure, an "
               "attenuator or a drop of the beam; check the frame's exposure time and the beam monitor")
STEP_REASON_BRIGHTER = ("{percent} % of the intensity of the frames beside it, with their shape: a longer exposure, an "
                        "attenuator taken out or a stronger beam; check the frame's exposure time and the beam monitor")


def step_reason(step: float) -> str:
    """The template of the reason of a frame odd for its intensity alone: dimmer or brighter than its neighbours."""
    return STEP_REASON_BRIGHTER if step > 1.0 else STEP_REASON


@dataclass(frozen=True)
class Comparable:
    x: np.ndarray
    """``(rows, bins)``: log10 I, each row's mean removed when ``shape_only``."""
    q: np.ndarray
    """The bins compared."""
    level: np.ndarray
    """Each row's mean log10 I over those bins (its overall intensity)."""
    columns: np.ndarray
    """Indices of the compared bins in the original grid."""
    shape_only: bool
    log_roundoff: float = 0.0


@dataclass(frozen=True)
class OddFrame:
    row: int
    z: Optional[float]
    """How far it is from both sides, in units of the series' movement per frame there (over the whole curve, or
    for a spike in its few most different bins)."""
    q: Optional[float]
    """Where it differs most (the median q of its largest differences)."""
    narrow: bool
    """The difference sits in a few bins: probably the detector, not the sample."""
    dim: Optional[float] = None
    """Its intensity as a share of the series' median, when it is odd for having nearly none (``dim_frames``)."""
    step: Optional[float] = None
    """Its intensity as a share of the frames beside it, when it is odd for its intensity alone (``step_frames``)."""

    @property
    def reason(self) -> str:
        if self.dim is not None:
            return DIM_REASON.format(percent=dim_percent(self.dim))
        if self.step is not None:
            return step_reason(self.step).format(percent=step_percent(self.step))
        if self.q is None:
            return "no finite positive intensity in the compared range"
        if self.narrow:
            return f"differs only near q {self.q:.4g}: probably the detector, not the sample"
        return f"differs from the frames before and after it ({self.z:.0f}× their step), most near q {self.q:.4g}"


@dataclass(frozen=True)
class Components:
    scores: np.ndarray
    """``(rows, k)``: every row in the space of the components (odd rows projected too)."""
    loadings: np.ndarray
    centre: np.ndarray
    explained: np.ndarray
    """Share of the variance (of the rows kept) of every component, largest first."""


def comparable(q, image, *, q_range: Optional[Sequence[float]] = None, coverage: float = COVERAGE,
               shape_only: bool = True) -> Comparable:
    """``image``: ``(rows, len(q))`` intensities (NaN where a frame has no data)."""
    q = np.asarray(q, dtype=float)
    single_precision = np.asarray(image).dtype == np.float32
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or image.shape[1] != q.size:
        raise ValueError("The curves must share one q grid: (frames, points).")
    with np.errstate(invalid="ignore", divide="ignore"):
        log = np.where(np.isfinite(image) & (image > 0), np.log10(image), np.nan)
    inside = np.isfinite(q)
    if q_range is not None:
        low, high = sorted(float(value) for value in q_range)
        inside &= (q >= low) & (q <= high)
    measured = np.isfinite(log)
    # A frame without any data in the range (a blank frame, a file missing) says nothing about which bins are
    # measured: the share is taken over the other frames.
    rows = measured[:, inside].any(axis=1)
    share = measured[rows].mean(axis=0) if rows.any() else np.zeros(q.size)
    keep = inside & (share >= coverage)
    if keep.sum() < 3:
        raise ValueError("Fewer than three q points have data in nearly every frame: widen the q range.")
    columns = np.flatnonzero(keep)
    log = log[:, columns]
    # A missing bin can be filled from other curves. An entirely empty row has no measured shape.
    empty = ~np.isfinite(log).any(axis=1)
    fill = np.nanmedian(log, axis=0)
    log = np.where(np.isfinite(log), log, fill)
    log[empty] = np.nan
    level = log.mean(axis=1)
    x = log - level[:, None] if shape_only else log
    return Comparable(x=x, q=q[columns], level=level, columns=columns, shape_only=shape_only,
                      log_roundoff=SINGLE_LOG_ROUNDOFF if single_precision else 0.0)


def _rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _same_direction(sides: list) -> np.ndarray:
    """The part of a frame's difference that it has from both sides in the same direction (at an end of the
    series, from its one side): zero where it lies between the frames before and after, as in a steady change."""
    if len(sides) == 1:
        return sides[0]
    before, after = sides
    return np.where(before * after > 0, np.sign(before) * np.minimum(np.abs(before), np.abs(after)), 0.0)


def _where(difference: np.ndarray, q: np.ndarray, count: int) -> tuple[np.ndarray, float, bool]:
    """The ``count`` bins holding most of ``difference``, their median q, and whether they hold nearly all of it."""
    energy = difference ** 2
    top = np.argsort(-energy)[:count]
    share = float(energy[top].sum() / max(energy.sum(), 1e-300))
    return top, float(np.median(q[top])), share > NARROW_SHARE


def _odd_once(x: np.ndarray, q: np.ndarray, *, ratio: float, floor: float, neighbours: int,
              spike: float, roundoff: float) -> list[OddFrame]:
    """One look at every row of ``x`` (rows: positions in ``x``)."""
    rows = x.shape[0]
    jumps = np.abs(np.diff(x, axis=0))  # (rows - 1, bins): every step at every bin
    steps = np.sqrt(np.mean(jumps ** 2, axis=1))
    typical = max(float(np.median(steps)), 1e-12)
    usual = ROBUST * np.median(jumps, axis=0)  # every bin's typical step over the series (robust to a few spikes)
    count = max(3, int(round(NARROW_BINS * x.shape[1])))
    found = []
    for row in range(rows):
        sides = [x[row] - np.median(x[list(side)], axis=0)
                 for side in (range(max(0, row - neighbours), row), range(row + 1, min(rows, row + neighbours + 1)))
                 if len(side)]
        difference = min(sides, key=_rms)
        distance = _rms(difference)
        # the steps near the frame, without the two that touch it
        around = [j for j in range(max(0, row - neighbours - 1), min(rows - 1, row + neighbours + 1)) if j not in (row - 1, row)]
        movement = max(float(np.median(steps[around])) if around else typical, typical)
        if distance / movement > ratio and distance > max(roundoff, floor * typical):  # different over the whole curve
            _top, where, narrow = _where(difference, q, count)
            found.append(OddFrame(row=int(row), z=float(distance / movement), q=where, narrow=narrow))
            continue
        both = _same_direction(sides)
        top, where, narrow = _where(both, q, count)
        moves = _rms(usual[top])  # how far those bins move per frame: over the series, and near the frame
        if around:
            moves = max(moves, float(np.median(np.sqrt(np.mean(jumps[np.ix_(around, top)] ** 2, axis=1)))))
        amplitude = _rms(both[top])
        score = amplitude / max(moves, 1e-12)
        if amplitude > roundoff and score > spike:  # a spike: a few bins far off both sides, the same way
            found.append(OddFrame(row=int(row), z=float(score), q=where, narrow=narrow))
    return found


def odd_frames(data: Comparable, *, ratio: float = ODD_RATIO, floor: float = ODD_FLOOR,
               neighbours: int = NEIGHBOURS, spike: float = SPIKE_RATIO) -> tuple[OddFrame, ...]:
    """Frames that match neither the frames before them nor those after them. An odd frame does not vote: the
    frames that had one among their neighbours are looked at again without it (``PASSES``)."""
    roundoff = data.log_roundoff
    valid = np.isfinite(data.level)
    found = [OddFrame(int(row), None, None, False) for row in np.flatnonzero(~valid)]
    # A missing curve is a break in acquisition. Never test a point against a neighbour across it.
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, end in edges.reshape(-1, 2):
        if end - start >= 4:
            run = _odd_run(data.x[start:end], data.q, ratio, floor, neighbours, spike, roundoff)
            found.extend(replace(frame, row=int(start + frame.row)) for frame in run)
    return tuple(sorted(found, key=lambda frame: frame.row))


def dim_percent(share: float) -> str:
    """``0.004`` → ``0.4``: the share of a dim frame in per cent, two digits."""
    return f"{100.0 * share:.2g}"


def step_percent(share: float) -> str:
    """``0.226`` → ``23``, ``3.0`` → ``300``: a frame's intensity as a share of its neighbours, in per cent (two
    digits below 100, whole numbers above)."""
    value = 100.0 * share
    return f"{value:.2g}" if value < 100 else f"{value:.0f}"


def dim_frames(image, scale=None, *, share: float = DIM_SHARE, step: float = DIM_STEP) -> tuple[OddFrame, ...]:
    """Frames with nearly no intensity: the mean of a row (``image``: rows × bins, NaN where none), times ``scale``
    of the row (1 / exposure when the rows' exposures differ and are not divided out; NaN: not known, the row not
    tested), below ``share`` of the median of the rows, in a run of such rows each frame beside which is at least
    ``step`` times brighter than the run's median frame (a frame half lit as the shutter closes does not hide the
    dark ones after it). Rows without a positive value (a blank frame: a missing or empty file) are left to
    ``odd_frames``."""
    image = np.asarray(image, dtype=float)
    finite = np.isfinite(image)
    counted = finite.sum(axis=1)
    total = np.where(finite, image, 0.0).sum(axis=1)
    bright = np.full(image.shape[0], np.nan)
    np.divide(total, counted, out=bright, where=counted > 0)
    if scale is not None:
        bright = bright * np.asarray(scale, dtype=float)
    known = np.isfinite(bright) & (finite & (image > 0)).any(axis=1)
    if known.sum() < 3:
        return ()
    middle = float(np.median(bright[known]))
    if not middle > 0:  # (a map with a background taken off: no level to compare with)
        return ()
    low = known & (bright < share * middle)
    found = []
    rows = np.flatnonzero(known)
    index = 0
    while index < rows.size:
        if not low[rows[index]]:
            index += 1
            continue
        end = index
        while end + 1 < rows.size and low[rows[end + 1]]:
            end += 1
        run = rows[index:end + 1]
        top = max(float(np.median(bright[run])), 0.0)
        sides = [bright[rows[side]] for side in (index - 1, end + 1) if 0 <= side < rows.size]
        if sides and all(value > 0 and value >= step * top for value in sides):
            found.extend(OddFrame(int(row), None, None, False, dim=float(max(bright[row], 0.0) / middle))
                         for row in run)
        index = end + 1
    return tuple(found)


def with_dim(odd, image, scale=None, *, shape_too: bool = False) -> tuple[OddFrame, ...]:
    """``odd`` (``odd_frames``) and the frames with nearly no intensity of ``image`` (its compared bins), one per
    row, in row order; a dim frame keeps that reason (the clearer one). ``shape_too``: only frames already odd for
    their shape are named dim (without exposure times a dimmer copy of the same curve may be a shorter exposure or an
    attenuator, not a lost beam)."""
    found = {frame.row: frame for frame in odd}
    found.update((frame.row, frame) for frame in dim_frames(image, scale) if not shape_too or frame.row in found)
    return tuple(found[row] for row in sorted(found))


def step_frames(level, scale=None, *, step: float = STEP, skip=()) -> tuple[OddFrame, ...]:
    """Frames odd for their overall intensity alone (``STEP``): ``level`` is every frame's mean log10 I over the
    compared bins (``Comparable.level``), ``scale`` a factor per frame (1 / exposure; NaN: not known) the intensity
    is compared with, ``skip`` rows already odd, which are neither tested nor used as a neighbour."""
    level = np.asarray(level, dtype=float).copy()
    if scale is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            factor = np.log10(np.asarray(scale, dtype=float))
        level = level + np.where(np.isfinite(factor), factor, np.nan)
    skipped = set(int(row) for row in skip)
    found = []
    for row in range(1, level.size - 1):
        if {row - 1, row, row + 1} & skipped or not np.all(np.isfinite(level[row - 1:row + 2])):
            continue
        before, after = level[row - 1], level[row + 1]
        departure = level[row] - 0.5 * (before + after)
        if abs(departure) > step and abs(after - before) < 0.5 * abs(departure):
            found.append(OddFrame(row, None, None, False, step=float(10.0 ** departure)))
    return tuple(found)


def with_steps(odd, level, scale=None) -> tuple[OddFrame, ...]:
    """``odd`` and the frames odd for their intensity alone (``step_frames``), one per row, in row order."""
    found = {frame.row: frame for frame in odd}
    found.update((frame.row, frame) for frame in step_frames(level, scale, skip=found))
    return tuple(found[row] for row in sorted(found))


def _odd_run(x, q, ratio, floor, neighbours, spike, roundoff):
    rows = len(x)
    kept = previous = np.arange(rows)
    found = {}
    recent = None
    for _ in range(PASSES):
        frames = [replace(frame, row=int(kept[frame.row]))
                  for frame in _odd_once(x[kept], q, ratio=ratio, floor=floor, neighbours=neighbours,
                                         spike=spike, roundoff=roundoff)]
        if recent is not None:  # only a frame whose neighbours were left out can have changed
            place = {int(row): index for index, row in enumerate(previous)}
            frames = [frame for frame in frames
                      if any(abs(place[frame.row] - place[row]) <= neighbours for row in recent)]
        if not frames:
            break
        found.update((frame.row, frame) for frame in frames)
        previous, recent = kept, [frame.row for frame in frames]
        kept = np.array([row for row in range(rows) if row not in found], dtype=int)
        if kept.size < 4:
            break
    return found.values()


def principal(x, keep: Optional[Sequence[int]] = None, *, variance: float = 0.95, most: int = 10) -> Components:
    """Components that explain ``variance`` of the rows kept (at most ``most``), every row projected."""
    x = np.asarray(x, dtype=float)
    rows = np.arange(x.shape[0]) if keep is None else np.asarray(keep, dtype=int)
    if rows.size < 2:
        raise ValueError("At least two frames are needed.")
    centre = x[rows].mean(axis=0)
    _u, singular, vt = np.linalg.svd(x[rows] - centre, full_matrices=False)
    power = singular ** 2
    explained = power / power.sum() if power.sum() > 0 else np.zeros_like(power)
    count = int(min(most, np.searchsorted(np.cumsum(explained), variance) + 1, vt.shape[0]))
    loadings = vt[:max(1, count)]
    return Components(scores=(x - centre) @ loadings.T, loadings=loadings, centre=centre, explained=explained)


__all__ = ["COVERAGE", "SPIKE_RATIO", "Comparable", "Components", "OddFrame", "comparable", "odd_frames", "principal"]

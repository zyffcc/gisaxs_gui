"""The shadow of the beam stop and its holder in a frame, traced as one polygon of the user mask.

The shadow is the dark area at the beam: valid pixels whose mean over their valid neighbours (``SMOOTH_PX`` ×
``SMOOTH_PX``; a detector gap does not darken the pixels beside it) lies below a threshold, the 8-connected
components that meet a seed disk of ``SEED_RADIUS_PX`` (about the beam centre; the direct beam seen through a
semi-transparent stop can be bright, and the outline encloses it), grown by ``GROW_PX`` pixels for the half-lit edge
and by half the window, which the mean can lose next to a bright edge. The outline is simplified to within
``SIMPLIFY_PX``. At grazing incidence the caller limits the shadow to the pixels above the sample horizon and seeds it at the
horizon and the specular beam instead: below the horizon the sample's own shadow is as dark as the stop.

The threshold suggested for a frame lies just above the shadow near the seeds. The smoothed values within
``NEAR_SHARE`` of the detector's smaller side of a seed are counted from their darkest level ``I₀`` (the 0.5th
percentile: zero, a pedestal, or below zero after an offset), so that raw counts, pedestal, normalised and offset frames
are treated alike. Otsu's method on log₁₀(max(I − I₀, 0) + f) (``f`` = 10⁻³ × the median of I − I₀, or of its 90th
percentile when the median is 0) splits a dark from a lit group, at the middle of the
range of best splits. The threshold is ``I₀ + max(2 d, s)``, ``d`` the 99th percentile of I − I₀ over the dark pixels
whose whole window is dark and ``s`` the smaller of the 1st percentile of its positive values and f/10, and not above
the split: just above the shadow, since the holder runs out into
a far field weaker than the lit pixels near the beam. It is offered only when the two groups' medians differ by a
factor of ``CONTRAST`` or more and at least ``MIN_INSIDE_PX`` dark pixels have a wholly dark window. At grazing
incidence the dark group must also be about as dark as the sample's own shadow below the horizon (within
``SHADE_NOISE`` times its spread) or far below the lit group (``SHADE_DEPTH``), both measured from that shadow, so that
a pedestal or an offset cancels: behind a stop there is only background, while the weak scattering above the horizon
(the band below the Yoneda band, a dip of the structure factor between correlation peaks) is well above that shadow and
only a few times weaker than the lit pixels. The polygon is an ordinary user-mask edit: the same pixels in every frame
of a series.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

SMOOTH_PX = 3
SEED_RADIUS_PX = 20.0
GROW_PX = 2
SIMPLIFY_PX = 1.0
NEAR_SHARE = 0.15
"""The pixels the suggested threshold is taken from: within this share of the detector's smaller side of a seed."""
CONTRAST = 4.0
MIN_INSIDE_PX = 20
"""Pixels of the dark group whose whole smoothing window is dark: fewer means scattered dark pixels of the noise, not
an area a stop and its holder shadow."""
SHADE_NOISE = 5.0
SHADE_DEPTH = 30.0
"""At grazing incidence, with ``S`` and ``σ_S`` the median and the spread (1.4826 × MAD) of the smoothed valid pixels
below the horizon: a dark group whose smoothed median ``D`` lies more than ``SHADE_NOISE`` σ_S above ``S`` and more than
1/``SHADE_DEPTH`` of the lit group's ``L − S`` above it is weak scattering, not the shadow of a stop (a stop that lets a
few counts through over a sample shadow of none is still far below the scattering beside it)."""
LARGE_SHARE = 0.15
"""A shadow larger than this share of the detector is shown with a warning: it may have joined a dark region that is
not the stop (a weak area between rings, a dark corner)."""

OFF_DETECTOR = "The beam centre is not on the detector: draw the beam stop with Polygon."
NOTHING_DARK = "No dark area at the beam at this threshold: raise it, or draw the beam stop with Polygon."

Seed = tuple[float, float, float]
"""``(x, y, radius)`` of a seed disk, detector coordinates (pixel corners on integers)."""


@dataclass(frozen=True)
class BeamStop:
    polygon: tuple[tuple[float, float], ...] = ()
    """Vertices in detector coordinates (pixel corners on integers); empty when nothing was found."""
    pixels: int = 0
    share: float = 0.0
    """Share of the detector's pixels inside the polygon."""
    reason: str = ""
    """Why nothing was found (``OFF_DETECTOR``, ``NOTHING_DARK``), else empty."""

    @property
    def large(self) -> bool:
        return self.share > LARGE_SHARE


def _smoothed(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    from scipy.ndimage import uniform_filter

    weights = uniform_filter(valid.astype(float), SMOOTH_PX, mode="constant")
    total = uniform_filter(np.where(valid, data, 0.0), SMOOTH_PX, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(valid & (weights > 1e-9), total / weights, np.nan)


def _otsu(values: np.ndarray) -> Optional[float]:
    low, high = float(values.min()), float(values.max())
    if not high > low:
        return None
    counts, edges = np.histogram(values, bins=256, range=(low, high))
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight = np.cumsum(counts).astype(float)
    moment = np.cumsum(counts * centres)
    other = weight[-1] - weight
    denominator = weight * other
    score = np.zeros(counts.size)
    good = denominator > 0
    score[good] = (moment[-1] * weight[good] - moment[good] * weight[-1]) ** 2 / denominator[good]
    # Two well-separated groups give the same score for every split in the empty range between them: take its middle,
    # not its lower end, so that neither group's edge decides.
    best = np.flatnonzero(score >= score.max() * (1.0 - 1e-9))
    return float(0.5 * (edges[best[0] + 1] + edges[best[-1] + 1]))


def _disks(shape: tuple[int, int], seeds: Sequence[Seed], scale: float = 1.0) -> np.ndarray:
    """Pixels whose centre lies in a seed disk (radius × ``scale``)."""
    inside = np.zeros(shape, dtype=bool)
    for x, y, radius in seeds:
        reach = radius * scale
        top, bottom = max(0, int(y - reach) - 1), min(shape[0], int(y + reach) + 2)
        left, right = max(0, int(x - reach) - 1), min(shape[1], int(x + reach) + 2)
        if top >= bottom or left >= right:
            continue
        rows, columns = np.mgrid[top:bottom, left:right]
        inside[top:bottom, left:right] |= np.hypot(columns + 0.5 - x, rows + 0.5 - y) <= reach
    return inside


def seeds_and_region(geometry, grazing: bool, shape: tuple[int, int]) -> tuple[list[Seed], Optional[np.ndarray]]:
    """Where the shadow is looked for in a frame of ``shape`` with this geometry: the seed disks that reach the
    detector, and the pixels it may cover (``None``: all). In transmission the one seed is the beam centre. At
    grazing incidence the shadow is kept above the sample horizon and seeded at the beam centre, where the plane of
    incidence meets the horizon and at the specular beam: a stop that holds the direct beam below the horizon
    reaches the scattering only through its holder."""
    x, y = float(geometry.beam_center_x_px), float(geometry.beam_center_y_px)
    seeds: list[Seed] = [(x, y, SEED_RADIUS_PX)]
    region = None
    if grazing:
        columns = np.arange(shape[1], dtype=float) + 0.5
        horizon = np.array([geometry.horizon_row(float(c)) for c in columns], dtype=float)
        if np.isfinite(horizon).all():
            region = (np.arange(shape[0], dtype=float)[:, None] + 0.5) < horizon[None, :]
            seeds.append((x, float(geometry.horizon_row(x)) - SEED_RADIUS_PX, SEED_RADIUS_PX))
            specular = float(geometry.specular_row())
            if math.isfinite(specular):
                seeds.append((x, specular, SEED_RADIUS_PX))
    near = [(sx, sy, r) for sx, sy, r in seeds
            if -r <= sx <= shape[1] + r and -r <= sy <= shape[0] + r and math.isfinite(sx + sy)]
    return near, region


def _shade(data, valid, allowed) -> Optional[tuple[float, float]]:
    """The median and the spread (1.4826 × MAD) of the smoothed valid pixels outside ``allowed`` (at grazing
    incidence: below the horizon, the sample's own shadow; smoothed as the dark group is); ``None`` in transmission or
    with fewer than 100 such pixels."""
    if allowed is None:
        return None
    data = np.asarray(data, dtype=float)
    below = np.asarray(valid, dtype=bool) & np.isfinite(data) & ~np.asarray(allowed, dtype=bool)
    if np.count_nonzero(below) < 100:
        return None
    smooth = _smoothed(data, below)
    values = smooth[below & np.isfinite(smooth)]
    level = float(np.median(values))
    return level, 1.4826 * float(np.median(np.abs(values - level)))


def _inputs(data, valid, allowed):
    data = np.asarray(data, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(data)
    if allowed is not None:
        valid = valid & np.asarray(allowed, dtype=bool)
    return data, valid


def suggested_threshold(data: np.ndarray, valid: np.ndarray, seeds: Sequence[Seed], *,
                        allowed: Optional[np.ndarray] = None) -> Optional[float]:
    """The level, in the frame's units, just above the shadow near the seeds; ``None`` when there are too few pixels
    there or no dark group ``CONTRAST`` times below the lit one."""
    from scipy.ndimage import binary_erosion

    shade = _shade(data, valid, allowed)
    data, valid = _inputs(data, valid, allowed)
    smooth = _smoothed(data, valid)
    reach = NEAR_SHARE * min(data.shape) / SEED_RADIUS_PX
    near = _disks(data.shape, seeds, reach) & np.isfinite(smooth)
    if np.count_nonzero(near) < 100:
        return None
    values = smooth[near]
    low = float(np.percentile(values, 0.5))  # the darkest level: a pedestal, zero, or below zero after an offset
    above = np.clip(values - low, 0.0, None)
    scale = float(np.percentile(above, 50)) or float(np.percentile(above, 90))  # (a stop covering half the disk)
    floor = 1e-3 * scale  # not a percentile: a stop and holder can cover less than 5 % of the disk
    if not floor > 0:
        return None
    logs = np.log10(above + floor)
    split = _otsu(logs)
    if split is None:
        return None
    dark, lit = logs <= split, logs > split
    if (np.count_nonzero(dark) < 20 or np.count_nonzero(lit) < 20
            or np.median(logs[lit]) - np.median(logs[dark]) < math.log10(CONTRAST)):
        return None
    if shade is not None:  # (differences from the sample's shadow: a pedestal or an offset cancels)
        level, spread = shade
        excess = float(np.median(values[dark])) - level
        if excess > SHADE_NOISE * spread and SHADE_DEPTH * excess > float(np.median(values[lit])) - level:
            return None  # lit by the sample, only weaker than near the beam: no stop shadows it
    # The shadow's own spread, from its inside (pixels whose whole window is dark: a mean across the edge is not the
    # shadow's), not from the lit pixels near the beam: the holder runs out into a far field weaker than those.
    region = np.zeros(data.shape, dtype=bool)
    region[near] = dark
    inside = binary_erosion(region, structure=np.ones((SMOOTH_PX, SMOOTH_PX), bool))
    if np.count_nonzero(inside) < MIN_INSIDE_PX:  # scattered dark pixels of the noise, no area a stop shadows
        return None
    shadow = smooth[inside] - low
    top = max(float(np.percentile(shadow, 99)), 0.0)
    # A shadow of exactly zero counts has no spread: then the threshold is the smallest level the frame resolves,
    # at most a tenth of the floor (the lit pixels near the beam are no measure of the far field).
    positive = above[above > 0]
    step = min(float(np.percentile(positive, 1)), 0.1 * floor) if positive.size else 0.1 * floor
    return float(low + min(max(2.0 * top, step), 10.0 ** split - floor))


def beam_stop(data: np.ndarray, valid: np.ndarray, seeds: Sequence[Seed], threshold: float, *,
              allowed: Optional[np.ndarray] = None) -> BeamStop:
    """The shadow at ``threshold`` (the frame's units) that meets a seed disk, traced as one polygon; ``allowed``:
    the pixels it may cover (``None``: all)."""
    import cv2
    from scipy.ndimage import binary_dilation, label

    data, valid = _inputs(data, valid, allowed)
    if not seeds:
        return BeamStop(reason=OFF_DETECTOR)
    smooth = _smoothed(data, valid)
    dark = valid & (smooth < float(threshold))
    labels, _count = label(dark, structure=np.ones((3, 3), bool))
    touching = np.unique(labels[_disks(data.shape, seeds) & dark])
    touching = touching[touching > 0]
    if not touching.size:
        return BeamStop(reason=NOTHING_DARK)
    shadow = np.isin(labels, touching)
    # The mean is lifted next to a bright edge, which leaves up to half the window of the shadow out; the outline
    # runs through the centres of the edge pixels. Both are added to the promised margin. The frame is padded so that
    # a holder running off the detector is enclosed up to the last column.
    pad = GROW_PX + SMOOTH_PX
    grown = binary_dilation(np.pad(shadow, pad), structure=np.ones((3, 3), bool),
                            iterations=GROW_PX + SMOOTH_PX // 2 + 1)
    if allowed is not None:
        grown &= np.pad(np.asarray(allowed, dtype=bool), pad, mode="edge")
    contours, _hierarchy = cv2.findContours(grown.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return BeamStop(reason=NOTHING_DARK)
    outline = max(contours, key=cv2.contourArea)  # the outer edge only: a bright direct beam inside is enclosed
    simple = cv2.approxPolyDP(outline, SIMPLIFY_PX, True).reshape(-1, 2)
    if len(simple) < 3:
        return BeamStop(reason=NOTHING_DARK)
    polygon = tuple((float(x) + 0.5 - pad, float(y) + 0.5 - pad) for x, y in simple)
    return BeamStop(polygon, *_counted(polygon, data.shape))


def _counted(polygon, shape: tuple[int, int]) -> tuple[int, float]:
    """Pixels whose centre lies inside ``polygon`` (as the user mask paints it), and their share of the detector."""
    from matplotlib.path import Path

    xs, ys = zip(*polygon)
    left, right = max(0, int(math.floor(min(xs)))), min(shape[1], int(math.ceil(max(xs))) + 1)
    top, bottom = max(0, int(math.floor(min(ys)))), min(shape[0], int(math.ceil(max(ys))) + 1)
    rows, columns = np.mgrid[top:bottom, left:right]
    inside = Path(polygon).contains_points(np.column_stack([columns.ravel() + 0.5, rows.ravel() + 0.5]))
    pixels = int(np.count_nonzero(inside))
    return pixels, pixels / float(shape[0] * shape[1])


__all__ = ["BeamStop", "CONTRAST", "GROW_PX", "LARGE_SHARE", "NOTHING_DARK", "OFF_DETECTOR", "SEED_RADIUS_PX", "Seed",
           "beam_stop", "seeds_and_region", "suggested_threshold"]

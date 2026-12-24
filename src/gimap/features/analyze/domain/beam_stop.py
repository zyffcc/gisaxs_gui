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
only a few times weaker than the lit pixels. Where the scattering itself falls to that level (far out along q_y, and
in a strip just above the horizon, where the transmission to the exit angle goes to zero), it is as dark as a stop;
there the dark pixels run along the rows far wider than a stop: at grazing incidence the runs of dark pixels along a
row longer than ``WIDE_SHARE`` of the frame's width (and ``WIDE_PX``) are left out, since GISAXS stops are discs and
rods that cross the rows. A stop at grazing incidence holds the direct or the specular beam, both in the plane of
incidence: dark areas that cover the seeds' column are kept, or with none, those that reach it within ``PLANE_PX``;
the others are the scattering's (the dim strip between the specular rod and a Bragg rod just above the horizon). A
run along a bar at most ``ARM_PX`` thick, with lit pixels above and below it, is kept: the arm that holds a stop from
the side, where the dim far field is a wide area that ends at the horizon. The polygon is an ordinary user-mask edit:
the same pixels in every frame of a series.

A holder of thin wires is darker than the threshold but narrower than the window, so the mean misses it. In
transmission, where every ring is the same all round, a pixel belongs to a thin dark line when, measured from I₀, it
is below ``HOLDER_DEPTH`` of both pixels ``HOLDER_SIDE_PX`` away along its ring (the darker of the two; a ring or the
edge of a shadow is not dark on both sides) and below its ring's median (1-pixel rings about the beam centre) by
``HOLDER_SIGMA`` times the ring's spread (the interquartile range / 1.349, from at least ``HOLDER_RING_MIN`` pixels).
Pieces of a line (such pixels at most 2 px apart) are chained outward along the line's own direction across gaps of up
to ``HOLDER_BRIDGE_PX`` (where the line crosses a sharp ring, whose 1-pixel rings spread widely, or a weak part of the
frame; no line grows past its ends). Chains start from the pieces within ``HOLDER_NEAR_PX`` of the shadow, the largest
first, and a chain that is not kept leaves its pieces to another. A chain is the holder's when its dark pixels run
outward over at least ``HOLDER_REACH`` of the way from its inner end to the detector edge (and ``HOLDER_LENGTH_PX``),
with ``HOLDER_FILL`` to ``HOLDER_WIDTH_PX`` of them per pixel of length (a dead pixel is no line; a line is thin).
With its gaps (across a module gap too) and the gap from its innermost pixel near the shadow to the shadow, it is
grown by ``GROW_PX`` and added to the polygon; a lit area enclosed between lines and the shadow stays outside it (the
polygon goes round it through a cut of no width, the hole's outline simplified to ``HOLE_SIMPLIFY_PX`` only, so that
it cannot cross the outer one). At grazing incidence no line is looked for: the scattering above the horizon is not
the same along a ring.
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
WIDE_SHARE = 0.1
WIDE_PX = 60
"""At grazing incidence, the longest run of dark pixels along a row kept in the shadow: ``WIDE_SHARE`` of the frame's
width, at least ``WIDE_PX`` (a stop 8 mm across is 47 pixels of 172 µm)."""
PLANE_PX = 3
"""At grazing incidence a shadow reaches the column of the seeds (the plane of incidence) to within this."""
ARM_PX = 30
ARM_SHARE = 0.8
"""A longer run is kept when ``ARM_SHARE`` of its pixels lie in a dark bar at most ``ARM_PX`` thick (5 mm of 172 µm
pixels) with lit pixels of the frame just above and below: a holder arm, not the dim far field."""
HOLDER_SIDE_PX = 5
HOLDER_DEPTH = 0.3
HOLDER_SIGMA = 5.0
HOLDER_RING_MIN = 20
HOLDER_BRIDGE_PX = 16
HOLDER_LENGTH_PX = 12.0
HOLDER_REACH = 0.25
HOLDER_WIDTH_PX = 12.0
HOLDER_FILL = 0.4
HOLDER_NEAR_PX = 6
HOLE_SIMPLIFY_PX = 0.25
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
    holder_lines: int = 0
    """Thin dark lines from the shadow outward (a holder of wires) included in the polygon."""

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
    if allowed is not None:  # the scattering's own dark along the rows is no stop (the module's docstring)
        dark = _without_wide_runs(dark, max(WIDE_SHARE * data.shape[1], WIDE_PX), valid)
    labels, _count = label(dark, structure=np.ones((3, 3), bool))
    touching = np.unique(labels[_disks(data.shape, seeds) & dark])
    touching = touching[touching > 0]
    if allowed is not None and touching.size:  # a stop holds a beam in the plane of incidence (the docstring)
        touching = _in_plane(labels, touching, [x for x, _y, _radius in seeds])
    if not touching.size:
        return BeamStop(reason=NOTHING_DARK)
    shadow = np.isin(labels, touching)
    holder, lines = (None, 0) if allowed is not None else _holder_lines(data, valid, shadow, seeds[0][:2])
    if lines:
        return _with_holder(shadow, holder, lines, allowed)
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


def _in_plane(labels: np.ndarray, touching: np.ndarray, columns_px: Sequence[float]) -> np.ndarray:
    """The labels of ``touching`` that cover the column of a seed (the plane of incidence), or with none that does,
    those that reach it within ``PLANE_PX``. A stop covers the column of its beam while the beam centre is off by
    less than its radius; the dim strip beside the specular rod begins a few pixels from it."""
    centres = np.arange(labels.shape[1]) + 0.5
    for reach in (0.5, PLANE_PX):
        plane = np.zeros(labels.shape[1], bool)
        for x in columns_px:
            plane |= np.abs(centres - x) <= reach
        found = np.intersect1d(touching, np.unique(labels[:, plane]))
        if found.size:
            return found
    return found


def _without_wide_runs(dark: np.ndarray, longest: float, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """``dark`` without its runs of pixels along a row longer than ``longest``, except those along a thin bar between
    lit pixels (``_in_arm``; ``valid``: the pixels measured, all when ``None``)."""
    edges = np.diff(np.pad(dark, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    arm = _in_arm(dark, np.ones(dark.shape, bool) if valid is None else np.asarray(valid, bool))
    kept = dark.copy()
    for row in np.flatnonzero(dark.any(axis=1)):
        for start, end in zip(np.flatnonzero(edges[row] == 1), np.flatnonzero(edges[row] == -1)):
            if end - start > longest and np.mean(arm[row, start:end]) < ARM_SHARE:
                kept[row, start:end] = False
    return kept


def _in_arm(dark: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The dark pixels whose run along their column is at most ``ARM_PX`` long and has a measured, lit pixel at both
    ends (not the frame's edge, and not the pixels left out, as the shadow below the horizon is)."""
    rows = dark.shape[0]
    up, down = np.zeros(dark.shape, np.int32), np.zeros(dark.shape, np.int32)
    for row in range(rows):  # how many dark pixels in a row up to this one, and down from it
        up[row] = np.where(dark[row], (up[row - 1] if row else 0) + 1, 0)
        down[rows - 1 - row] = np.where(dark[rows - 1 - row], (down[rows - row] if row else 0) + 1, 0)
    lit = valid & ~dark
    above = np.zeros(dark.shape, bool)  # the pixel just above the run (its top - 1), lit
    below = np.zeros(dark.shape, bool)
    index = np.indices(dark.shape)
    top, bottom = index[0] - up + 1, index[0] + down - 1
    inside = dark & (top > 0) & (bottom < rows - 1)
    above[inside] = lit[top[inside] - 1, index[1][inside]]
    below[inside] = lit[bottom[inside] + 1, index[1][inside]]
    return inside & (up + down - 1 <= ARM_PX) & above & below


def _ring_statistics(data: np.ndarray, valid: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The median and the spread (interquartile range / 1.349) of the valid pixels of each ring (``ring``: its index
    per pixel); NaN for a ring of fewer than ``HOLDER_RING_MIN`` pixels."""
    values, rings = data[valid], ring[valid]
    order = np.lexsort((values, rings))
    values, rings = values[order], rings[order]
    starts = np.flatnonzero(np.r_[True, rings[1:] != rings[:-1]])
    counts = np.diff(np.r_[starts, rings.size])
    size = int(ring.max()) + 1
    median, spread = np.full(size, np.nan), np.full(size, np.nan)
    enough = counts >= HOLDER_RING_MIN
    first, n, index = starts[enough], counts[enough], rings[starts[enough]]
    median[index] = values[first + (n - 1) // 2]
    spread[index] = (values[first + 3 * (n - 1) // 4] - values[first + (n - 1) // 4]) / 1.349
    return median, spread


def _holder_lines(data: np.ndarray, valid: np.ndarray, shadow: np.ndarray,
                  centre: tuple[float, float]) -> tuple[Optional[np.ndarray], int]:
    """The pixels of the thin dark lines that run from ``shadow`` outward (gaps along the radius closed), and their
    number; ``(None, 0)`` without one."""
    from scipy.ndimage import binary_dilation, label

    height, width = data.shape
    rows = np.arange(height, dtype=np.float32)[:, None]
    columns = np.arange(width, dtype=np.float32)[None, :]
    dx, dy = columns + np.float32(0.5 - centre[0]), rows + np.float32(0.5 - centre[1])
    radius = np.hypot(dx, dy)
    unit_x, unit_y = dx / np.maximum(radius, 1e-6), dy / np.maximum(radius, 1e-6)
    ring = radius.astype(np.int32)
    del dx, dy

    def at(rows_from, columns_from, step_x, step_y, steps):
        """The pixels ``steps`` away from each given pixel along (step_x, step_y), and which lie on the detector."""
        c = np.rint(columns_from + steps * step_x).astype(np.int32)
        r = np.rint(rows_from + steps * step_y).astype(np.int32)
        return r, c, (c >= 0) & (c < width) & (r >= 0) & (r < height)

    floor = float(np.percentile(data[valid], 0.5))
    sides = []
    for sign in (1, -1):  # along the ring: the tangent (-unit_y, unit_x)
        r, c, inside = at(rows, columns, -unit_y, unit_x, sign * HOLDER_SIDE_PX)
        side = np.full(data.shape, np.nan, dtype=np.float32)
        side[inside] = np.where(valid[r[inside], c[inside]], data[r[inside], c[inside]], np.nan)
        sides.append(side)
        del r, c, inside
    median, spread = _ring_statistics(data, valid, ring)
    with np.errstate(invalid="ignore"):
        dark = (valid & np.isfinite(sides[0]) & np.isfinite(sides[1]) & (spread[ring] > 0)
                & (data - floor < HOLDER_DEPTH * (np.fmin(*sides) - floor))
                & (median[ring] - data > HOLDER_SIGMA * spread[ring]) & ~shadow)
    del sides
    if not dark.any():
        return None, 0
    # Pieces of a line (2 px apart at most) are chained along their own direction: from a piece that comes near the
    # shadow, the nearest piece ahead of its far end within ``HOLDER_BRIDGE_PX`` is joined, with the gap between them.
    pieces, count = label(binary_dilation(dark, structure=np.ones((3, 3), bool)), structure=np.ones((3, 3), bool))
    points = np.argwhere(dark)  # (row, column) of each dark pixel, grouped by piece in one pass
    ids = pieces[dark]
    order = np.argsort(ids, kind="stable")
    ids, points = ids[order], points[order]
    cuts = np.flatnonzero(np.diff(ids)) + 1
    pixels = {int(group_ids[0]): group for group_ids, group in zip(np.split(ids, cuts), np.split(points, cuts))}
    near = binary_dilation(shadow, structure=np.ones((3, 3), bool), iterations=HOLDER_NEAR_PX)
    holder, lines, used = np.zeros(data.shape, dtype=bool), 0, set()
    starts = sorted(set(int(k) for k in np.unique(pieces[near] if near.any() else [])) - {0},
                    key=lambda k: -len(pixels[k]))  # the largest first: a speck does not start a wire's chain
    for start in starts:
        if start in used:
            continue
        chain, gaps, taken = [pixels[start]], [], {start}  # pieces are kept only by a chain that is a holder line
        while True:
            found = _next_piece(np.vstack(chain), pixels, used | taken, centre)
            if found is None:
                break
            index, end, entry = found
            taken.add(index)
            chain.append(pixels[index])
            gaps.append((end, entry))
        core = np.zeros(data.shape, dtype=bool)
        both = np.vstack(chain)
        core[both[:, 0], both[:, 1]] = True
        line = core.copy()
        close = both[near[both[:, 0], both[:, 1]]]  # within HOLDER_NEAR_PX of the shadow: the end it is joined at
        first = close[int(np.argmin(radius[close[:, 0], close[:, 1]]))] if len(close) else both[0]
        gaps.append((tuple(first), _nearest(shadow, first)))  # and the gap to the shadow (near the stop, a pixel
        for (r0, c0), (r1, c1) in gaps:                       # along the ring lies in it: no dark line is seen)
            steps = int(max(abs(r1 - r0), abs(c1 - c0))) + 1
            rr, cc = np.rint(np.linspace(r0, r1, steps)).astype(int), np.rint(np.linspace(c0, c1, steps)).astype(int)
            line[rr, cc] = True
        reach = radius[core]
        inner, outer = float(reach.min()), float(reach.max())
        far = int(np.argmax(np.where(core, radius, -1.0)))
        to_edge = _to_edge(centre, float(unit_x.flat[far]), float(unit_y.flat[far]), (height, width))
        length, number = outer - inner, int(np.count_nonzero(core))
        if (length >= HOLDER_LENGTH_PX and length >= HOLDER_REACH * max(to_edge - inner, 0.0)
                and HOLDER_FILL * length <= number <= HOLDER_WIDTH_PX * length):
            holder |= line & ~shadow  # (across a module gap too: those pixels are left out anyway, and the line
            lines += 1                # stays one piece with the shadow)
            used |= taken
    return (holder, lines) if lines else (None, 0)


def _nearest(mask: np.ndarray, point) -> tuple[float, float]:
    """The pixel of ``mask`` nearest ``point`` (row, column) within ``HOLDER_NEAR_PX + 2``; ``point`` without one."""
    reach = HOLDER_NEAR_PX + 2
    top, left = max(0, int(point[0]) - reach), max(0, int(point[1]) - reach)
    window = np.argwhere(mask[top:int(point[0]) + reach + 1, left:int(point[1]) + reach + 1])
    if not len(window):
        return float(point[0]), float(point[1])
    window = window + (top, left)
    best = window[int(np.argmin(np.hypot(window[:, 0] - point[0], window[:, 1] - point[1])))]
    return float(best[0]), float(best[1])


def _next_piece(chain: np.ndarray, pixels: dict, used: set, centre: tuple[float, float]):
    """The piece that continues ``chain`` ((row, column) pixels) outward: its far end's direction from the pixels of
    the last ``2 HOLDER_BRIDGE_PX`` of its reach; of the unused pieces of 3 pixels or more with a pixel ahead within
    ``HOLDER_BRIDGE_PX`` and within 1.5 px plus 10 % of that of the line, the one most in line (distance ahead plus 4 ×
    distance aside); (index, far end, entry) or ``None``."""
    radius = np.hypot(chain[:, 1] + 0.5 - centre[0], chain[:, 0] + 0.5 - centre[1])
    end = chain[int(np.argmax(radius))].astype(float)
    tail = chain[radius >= radius.max() - 2 * HOLDER_BRIDGE_PX].astype(float)
    direction = end - tail.mean(axis=0) if len(tail) > 2 else np.zeros(2)
    if np.hypot(*direction) < 2.0:  # too short to point: the radial direction
        direction = end + 0.5 - np.array([centre[1], centre[0]])
    direction = direction / max(float(np.hypot(*direction)), 1e-9)
    best = None
    for index, points in pixels.items():
        if index in used or len(points) < 3:
            continue
        offset = points - end
        ahead = offset @ direction
        aside = np.abs(offset[:, 0] * direction[1] - offset[:, 1] * direction[0])
        good = (ahead > 0) & (ahead <= HOLDER_BRIDGE_PX) & (aside <= 1.5 + 0.1 * ahead)
        if not good.any():
            continue
        cost = np.where(good, ahead + 4.0 * aside, np.inf)  # the piece most in line, then the nearest
        nearest = int(np.argmin(cost))
        if best is None or cost[nearest] < best[0]:
            best = (float(cost[nearest]), index, tuple(end), tuple(points[nearest].astype(float)))
    return None if best is None else best[1:]


def _to_edge(centre: tuple[float, float], unit_x: float, unit_y: float, shape: tuple[int, int]) -> float:
    """The distance from ``centre`` to the detector's edge along (unit_x, unit_y)."""
    reach = []
    for start, step, size in ((centre[0], unit_x, shape[1]), (centre[1], unit_y, shape[0])):
        if step > 1e-12:
            reach.append((size - start) / step)
        elif step < -1e-12:
            reach.append(-start / step)
    return max(min(reach), 0.0) if reach else 0.0


def _with_holder(shadow: np.ndarray, holder: np.ndarray, lines: int, allowed) -> BeamStop:
    """The polygon of the shadow (grown and filled as without a holder) and of the holder's lines (grown by
    ``GROW_PX``), going round a lit area enclosed between them."""
    import cv2
    from scipy.ndimage import binary_dilation, binary_fill_holes

    pad = GROW_PX + SMOOTH_PX
    block = np.ones((3, 3), bool)
    grown = binary_fill_holes(binary_dilation(np.pad(shadow, pad), structure=block,
                                              iterations=GROW_PX + SMOOTH_PX // 2 + 1))
    grown |= binary_dilation(np.pad(holder, pad), structure=block, iterations=GROW_PX)
    if allowed is not None:
        grown &= np.pad(np.asarray(allowed, dtype=bool), pad, mode="edge")
    contours, hierarchy = cv2.findContours(grown.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return BeamStop(reason=NOTHING_DARK)
    family = hierarchy[0]
    outer = max((i for i in range(len(contours)) if family[i][3] < 0), key=lambda i: cv2.contourArea(contours[i]))
    ring = cv2.approxPolyDP(contours[outer], SIMPLIFY_PX, True).reshape(-1, 2).astype(float)
    if len(ring) < 3:
        return BeamStop(reason=NOTHING_DARK)
    for i in range(len(contours)):
        if family[i][3] != outer:
            continue
        hole = cv2.approxPolyDP(contours[i], HOLE_SIMPLIFY_PX, True).reshape(-1, 2).astype(float)  # (no crossing)
        if len(hole) < 3:
            continue
        gaps = np.hypot(ring[:, None, 0] - hole[None, :, 0], ring[:, None, 1] - hole[None, :, 1])
        a, b = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
        ring = np.vstack([ring[:a + 1], hole[b:], hole[:b + 1], ring[a:]])  # in through a cut, round, back out
    polygon = tuple((float(x) + 0.5 - pad, float(y) + 0.5 - pad) for x, y in ring)
    return BeamStop(polygon, *_counted(polygon, shadow.shape), holder_lines=lines)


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


__all__ = ["BeamStop", "CONTRAST", "GROW_PX", "HOLDER_SIDE_PX", "LARGE_SHARE", "NOTHING_DARK", "OFF_DETECTOR",
           "SEED_RADIUS_PX", "Seed", "beam_stop", "seeds_and_region", "suggested_threshold"]

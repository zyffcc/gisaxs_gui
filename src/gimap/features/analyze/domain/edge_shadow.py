"""A large dark region away from the beam that reaches the edge of the detector, in a transmission frame.

The flight tube, a window frame or a cover can shade a corner or a band of the detector. Its pixels read nearly
nothing while the rest of the same rings is lit, so I(q) falls off a cliff at the q where the shadow begins and the
invariant is biased. Nothing here masks: the region is offered to the person to check (the Mask step's Preview
shadow), because the dark sector of an oriented sample can look alike.

A pixel is dark when its 7 × 7 mean lies below ``SEED_DEPTH`` of the way from the frame's floor (its 0.5th
percentile of the means) to the lit level of its ring (the 75th percentile of the means on a 2-pixel ring, which
stays on the lit side while up to three quarters of the ring is shaded). Rings whose lit level does not stand
``SEED_SIGMAS`` standard errors of a 7 × 7 mean above the floor seed nothing: at a few counts per pixel the zeros of
counting would look like a shadow. A region grows from its dark seeds into neighbours no brighter than its own
seeds (median + 3 robust σ) and than ``CEILING_DEPTH`` of the way to the lit level next to it; a detector gap takes
the mean of the 25 × 25 pixels around it, so a shadow continues across a gap only when both sides are dark. A region
is kept when it covers at least ``MIN_SHARE`` of the detector (pixels no mask leaves out), touches the frame's edge
and lies farther from the beam than ``INNER_SHARE`` of the farthest pixel: the beam stop and its holder are the
other tracer's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

SMOOTH_PX = 7
GAP_WINDOW_PX = 25
GAP_COVERAGE = 0.2
RING_WIDTH_PX = 2.0
RING_MIN = 40
FLOOR_PERCENTILE = 0.5
LIT_QUANTILE = 0.75
SEED_DEPTH = 0.2
CEILING_DEPTH = 0.35
SEED_SIGMAS = 6.0
SPREAD_SIGMAS = 3.0
MIN_SEED_PX = 5
MAX_SEED_GROUPS = 32
"""Groups of seeds grown, largest first: a noisy frame with many small groups costs no more than this."""
MIN_SHARE = 0.005
EDGE_PX = 4
INNER_SHARE = 0.3
GROW_PX = SMOOTH_PX // 2 + 1
"""The region of the 7 × 7 means ends about half a window inside the shadow's edge: grown back by that and a pixel."""
SIMPLIFY_PX = 1.0


@dataclass(frozen=True)
class EdgeShadow:
    """What was found: one polygon per region (canonical pixel coordinates, largest first); of the largest region
    (the one offered for masking; once it is masked the next is reported), the pixels in it that no mask leaves out
    and their share of the detector, its nearest distance from the beam (px) and the centre of that pixel;
    ``inner_q`` (Å⁻¹): its q, filled in where the geometry is known."""

    polygons: tuple[tuple[tuple[float, float], ...], ...] = ()
    pixels: int = 0
    share: float = 0.0
    inner_px: float = 0.0
    inner_point: tuple[float, float] = (0.0, 0.0)
    inner_q: Optional[float] = None


def _means(data: np.ndarray, weight: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``data`` over the pixels of ``weight`` in a ``size`` × ``size`` window, and the window's coverage."""
    from scipy.ndimage import uniform_filter

    total = uniform_filter(data, size, mode="constant")
    share = uniform_filter(weight, size, mode="constant")
    return total / np.maximum(share, 1e-12), share


def _lit_levels(smooth: np.ndarray, raw: np.ndarray, ok: np.ndarray, ring: np.ndarray,
                floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Per ring: the lit level (``LIT_QUANTILE`` of the means) and whether it stands clear of the floor."""
    index, values, counts = ring[ok], smooth[ok], raw[ok]
    low, high = float(values.min()), float(np.percentile(values, 99.99))
    key = np.clip(values, low, high) - low  # a hot pixel does not stretch the scale (its rank among the top is moot)
    order = np.argsort(index + 0.999 * key / ((high - low) or 1.0))  # by ring, then value (4x faster than lexsort)
    index, values, counts = index[order], values[order], counts[order]
    rings = int(ring.max()) + 1
    sizes = np.bincount(index, minlength=rings)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    full = sizes >= RING_MIN
    lit = np.full(rings, np.nan)
    lit[full] = values[starts[full] + (LIT_QUANTILE * (sizes[full] - 1)).astype(np.int64)]
    top = values >= np.nan_to_num(lit, nan=np.inf)[index]  # the lit quarter of each ring
    number = np.bincount(index[top], minlength=rings).astype(np.float64)
    mean = np.bincount(index[top], weights=counts[top], minlength=rings) / np.maximum(number, 1.0)
    square = np.bincount(index[top], weights=(counts[top] - mean[index[top]]) ** 2, minlength=rings)  # (no pedestal
    sigma = np.where(number > 1, np.sqrt(square / np.maximum(number, 1.0)), np.inf)  # cancels); of one pixel: a
    with np.errstate(invalid="ignore"):  # mean of 7 × 7 has σ / 7
        clear = full & ((lit - floor) * (1.0 - SEED_DEPTH) > SEED_SIGMAS * sigma / SMOOTH_PX)
    return lit, clear


def _polygon(region: np.ndarray) -> tuple[tuple[float, float], ...]:
    import cv2

    pad = 2  # the region continues past the frame's edge, so that the pixels on the edge lie inside the polygon
    padded = np.pad(region, pad, mode="edge")
    contours, _ = cv2.findContours(padded.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return ()
    ring = cv2.approxPolyDP(max(contours, key=cv2.contourArea), SIMPLIFY_PX, True).reshape(-1, 2)
    return tuple((float(x) + 0.5 - pad, float(y) + 0.5 - pad) for x, y in ring) if len(ring) >= 3 else ()


def edge_shadow(data: np.ndarray, valid: np.ndarray, center_x_px: float, center_y_px: float) -> EdgeShadow:
    """The dark regions at the detector's edge away from the beam among the ``valid`` pixels (those no mask leaves
    out) of a transmission frame; ``EdgeShadow()`` when there is none. Beam centre in canonical pixel coordinates."""
    from scipy.ndimage import binary_dilation, binary_fill_holes, find_objects, label, minimum

    data = np.asarray(data, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(data)  # a NaN is no measurement, not a dark pixel
    rows, columns = valid.shape
    if not valid.any():
        return EdgeShadow()
    raw = np.where(valid, data, 0.0)
    weight = valid.astype(np.float64)
    smooth, coverage = _means(raw, weight, SMOOTH_PX)
    ok = valid & (coverage >= 0.5)
    if not ok.any():
        return EdgeShadow()
    floor = float(np.percentile(smooth[ok], FLOOR_PERCENTILE))
    across, reach = _means(raw, weight, GAP_WINDOW_PX)
    bridge = ~valid & (reach >= GAP_COVERAGE)  # a gap pixel with enough measured pixels around it
    y = (np.arange(rows, dtype=np.float32) + np.float32(0.5) - np.float32(center_y_px)) ** 2
    x = (np.arange(columns, dtype=np.float32) + np.float32(0.5) - np.float32(center_x_px)) ** 2
    radius = np.sqrt(y[:, None] + x[None, :])
    ring = (radius / RING_WIDTH_PX).astype(np.int32)
    lit, clear = _lit_levels(smooth, raw, ok, ring, floor)
    lit_here = lit[ring]
    seeds = ok & clear[ring] & (smooth < floor + SEED_DEPTH * (lit_here - floor))
    farthest = float(radius[valid].max())
    labels, count = label(seeds, structure=np.ones((3, 3), bool))
    if not count:
        return EdgeShadow()
    dark = np.zeros_like(valid)
    numbers = np.arange(1, count + 1)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    nearest = np.asarray(minimum(radius, labels, numbers))
    kept = numbers[(sizes >= MIN_SEED_PX) & (nearest >= INNER_SHARE * farthest)]  # (at the beam: the beam stop's)
    kept = kept[np.argsort(-sizes[kept - 1], kind="stable")][:MAX_SEED_GROUPS]
    boxes = find_objects(labels)
    for index in kept:
        box = boxes[index - 1]
        local = labels[box] == index
        if (local & dark[box]).any():  # already inside a region grown from a larger group
            continue
        seed = np.zeros_like(valid)
        seed[box] = local
        own = smooth[seed]
        middle = float(np.median(own))
        spread = 1.4826 * float(np.median(np.abs(own - middle)))
        border = float(np.nanmedian(lit_here[seed]))
        ceiling = min(middle + SPREAD_SIGMAS * spread, floor + CEILING_DEPTH * (border - floor))
        grow = (ok & (smooth <= ceiling)) | (bridge & (across <= ceiling)) | seed
        grown, _ = label(grow, structure=np.ones((3, 3), bool))
        joined = np.unique(grown[seed])
        dark |= np.isin(grown, joined[joined > 0])
    regions, count = label(dark, structure=np.ones((3, 3), bool))
    found = []
    for index, box in enumerate(find_objects(regions), start=1):
        span = [(max(part.start - 1, 0), min(part.stop + 1, size)) for part, size in zip(box, valid.shape)]
        if (span[0][1] - span[0][0]) * (span[1][1] - span[1][0]) < MIN_SHARE * valid.size:
            continue  # even filled it is too small
        window = (slice(*span[0]), slice(*span[1]))
        whole = np.zeros_like(valid)
        whole[window] = binary_fill_holes(regions[window] == index)  # (a margin of 1 px: the same holes)
        measured = whole & valid
        pixels = int(measured.sum())
        if pixels < MIN_SHARE * valid.size:
            continue
        ys, xs = np.nonzero(whole)
        edge = (ys.min() <= EDGE_PX or xs.min() <= EDGE_PX or ys.max() >= rows - 1 - EDGE_PX
                or xs.max() >= columns - 1 - EDGE_PX)
        distances = np.where(measured, radius, np.inf)
        nearest = np.unravel_index(int(np.argmin(distances)), distances.shape)
        inner = float(distances[nearest])
        if not edge or inner < INNER_SHARE * farthest:
            continue
        polygon = _polygon(binary_dilation(whole, structure=np.ones((3, 3), bool), iterations=GROW_PX))
        if polygon:
            found.append((pixels, inner, polygon, (float(nearest[1]) + 0.5, float(nearest[0]) + 0.5)))
    if not found:
        return EdgeShadow()
    found.sort(key=lambda item: -item[0])
    pixels, inner, _outline, point = found[0]  # the numbers of the region Preview shadow shows; the next after it
    return EdgeShadow(tuple(item[2] for item in found), pixels, pixels / float(valid.size), inner, point)


def shadow_seeds_valid(valid: np.ndarray, masked: Optional[np.ndarray]) -> np.ndarray:
    """The pixels a shadow is looked for in: measured and left out by no mask (``masked``: True = left out)."""
    valid = np.asarray(valid, dtype=bool)
    return valid if masked is None else valid & ~np.asarray(masked, dtype=bool)


__all__ = ["EdgeShadow", "INNER_SHARE", "MIN_SHARE", "edge_shadow", "shadow_seeds_valid"]

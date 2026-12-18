"""Whether the horizontal GISAXS cut passes through the specular reflection (Physics and Methods 8.7).

The reflected beam leaves the sample in the plane of incidence (q_y = 0) at the exit angle α_f = α_i, whatever the
film's critical angle: on the vacuum side the angle of reflection equals the angle of incidence. A horizontal cut
whose rows reach that point holds, where the spot is not masked, the reflected beam at q_y = 0: a peak of I(q_y)
that is no lateral structure. ``specular_in_cut`` says so, with the spot's size for a mask.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.gimap.shared.geometry.q_inverse import positions_of_q, q_per_pixel, qz_of_alpha_f

REACH_PX = 2.0
"""A bright spot reaches this many rows beyond the edges of the cut's band."""
NEAR_PX = 3.0
UNMASKED_LEAST = 0.2
"""Of the pixels within ``NEAR_PX`` of the calculated spot, at least this share is unmasked (a beamstop that covers
half of the spot still lets most of its counts into the cut)."""
CENTRE_PX = 3.0
"""I(q_y) within this many pixels' worth of q_y = 0 is the peak (its second-largest point: one hot bin is no spot)."""
NEAR_SIDE, FAR_SIDE = (12.0, 20.0), (20.0, 36.0)
"""Two bands beside q_y = 0 (pixels' worth, both sides together): their medians give the local power-law slope of the
diffuse scattering, which is carried in to ``BASE_PX`` as an upper bound of a smooth diffuse cut (concave in
log I against log |q_y|)."""
BASE_PX = 4.0
RATIO_LEAST = 5.0
"""The peak stands out when it is at least this many times the diffuse scattering carried in to ``BASE_PX``."""
SLOPE_MOST = 4.0
SPOT_HALF_PX = (3.0, 20.0)
"""The half-size of the spot to mask, as found in the frame, kept within these bounds."""
GAP_PX = 2
"""Masked pixels a spot's run may cross (a dead pixel or a narrow gap; not a beam stop)."""
SPOT_LEVEL = 0.05
"""The spot ends where the frame falls below this fraction of its brightest pixel (or twice the cut's level beside
it, whichever is higher)."""
SPECULAR_IN_CUT = ("The horizontal cut crosses the specular reflection (αf = αi = {alpha}°): the peak at qy = 0 "
                   "includes the reflected beam, not lateral structure.")


@dataclass(frozen=True)
class SpecularInCut:
    """The specular reflection inside the horizontal cut: where (pixels, continuous), how bright against the cut beside
    it, and its half-size for a mask."""

    alpha_i_deg: float
    x_px: float
    y_px: float
    ratio: float
    half_width_px: float
    half_height_px: float

    def message(self) -> tuple[str, dict]:
        """The sentence and its values (translated by presentation)."""
        return SPECULAR_IN_CUT, {"alpha": f"{self.alpha_i_deg:.3g}"}

    def record(self) -> dict:
        return {"alpha_i_deg": round(self.alpha_i_deg, 6), "x_px": round(self.x_px, 2), "y_px": round(self.y_px, 2),
                "peak_over_side": round(self.ratio, 3) if math.isfinite(self.ratio) else None,
                "half_width_px": round(self.half_width_px, 2), "half_height_px": round(self.half_height_px, 2)}


def specular_point(geometry) -> Optional[tuple[float, float]]:
    """``(x, y)``: where the reflected beam meets the detector (continuous pixel coordinates); ``None`` without
    α_i or off the detector plane."""
    if not geometry.incidence_deg > 0.0:
        return None
    vacuum = geometry.with_critical_angle(0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        x, y = positions_of_q(vacuum, 0.0, qz_of_alpha_f(vacuum, geometry.incidence_deg))
    x, y = float(np.asarray(x).ravel()[0]), float(np.asarray(y).ravel()[0])
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def specular_in_cut(image: np.ndarray, valid: np.ndarray, geometry, rows, curve) -> Optional[SpecularInCut]:
    """The specular reflection in the horizontal cut over the detector ``rows`` ``(first, end)`` whose I(q_y) is
    ``curve``; ``None`` when it lies outside the band, is masked, or does not stand out of the cut."""
    point = specular_point(geometry)
    if point is None or curve is None or curve.is_empty or rows is None or len(rows) < 2:
        return None
    x, y = point
    height, width = image.shape
    low, high = float(rows[0]), float(rows[1])
    if not high > low:
        return None
    if not (0.0 <= x < width and 0.0 <= y < height and low - REACH_PX <= y <= high + REACH_PX):
        return None
    top, bottom = max(0, int(math.floor(y - NEAR_PX))), min(height, int(math.ceil(y + NEAR_PX)) + 1)
    left, right = max(0, int(math.floor(x - NEAR_PX))), min(width, int(math.ceil(x + NEAR_PX)) + 1)
    yy, xx = np.mgrid[top:bottom, left:right]
    near = (xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= NEAR_PX ** 2
    usable = np.asarray(valid[top:bottom, left:right], dtype=bool) & near
    if not near.any() or usable.sum() < UNMASKED_LEAST * near.sum():
        return None
    ratio, beside = _peak_ratio(curve, q_per_pixel(geometry))
    if ratio is None or not ratio >= RATIO_LEAST:
        return None
    half_width, half_height = _spot_size(image, valid, x, y, 2.0 * beside)
    return SpecularInCut(float(geometry.incidence_deg), x, y, ratio, half_width, half_height)


def _peak_ratio(curve, step: float) -> tuple[Optional[float], float]:
    """``(peak over the diffuse scattering carried in to BASE_PX, median of the near band)``; ``(None, 0)`` when the
    bands beside q_y = 0 hold too few points or nothing above 0."""
    qy, values = np.asarray(curve.x, dtype=float), np.asarray(curve.intensity, dtype=float)
    finite = np.isfinite(qy) & np.isfinite(values)
    reach = np.abs(qy) / step

    def band(low: float, high: float) -> Optional[float]:
        inside = finite & (reach >= low) & (reach <= high)
        return float(np.median(values[inside])) if inside.sum() >= 3 else None

    near, far = band(*NEAR_SIDE), band(*FAR_SIDE)
    centre = np.sort(values[finite & (reach <= CENTRE_PX)])
    if near is None or far is None or not (near > 0 and far > 0) or centre.size == 0:
        return None, 0.0
    peak = float(centre[-2] if centre.size >= 3 else centre[-1])
    middle = (0.5 * sum(NEAR_SIDE), 0.5 * sum(FAR_SIDE))
    slope = float(np.clip(math.log(near / far) / math.log(middle[1] / middle[0]), 0.0, SLOPE_MOST))
    base = near * (middle[0] / BASE_PX) ** slope
    return peak / base, near


def _spot_size(image, valid, x: float, y: float, floor: float) -> tuple[float, float]:
    """Half-width and half-height (pixels) about ``(x, y)`` of the bright spot: from the brightest unmasked pixel within
    ``NEAR_PX`` + 1 of the point, the farthest unmasked pixels above ``max(floor, SPOT_LEVEL × that pixel)`` along its
    row and its column — across at most ``GAP_PX`` masked pixels, never along a beam stop — plus a pixel, kept within
    ``SPOT_HALF_PX``."""
    low, high = SPOT_HALF_PX
    height, width = image.shape
    reach = int(high) + 1
    top, bottom = max(0, int(y) - reach), min(height, int(y) + reach + 1)
    left, right = max(0, int(x) - reach), min(width, int(x) + reach + 1)
    unmasked = np.asarray(valid[top:bottom, left:right], dtype=bool)
    patch = np.where(unmasked, np.asarray(image[top:bottom, left:right], dtype=float), -np.inf)
    yy, xx = np.mgrid[top:bottom, left:right]
    close = ((xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= (NEAR_PX + 1.0) ** 2) & unmasked & np.isfinite(patch)
    if not close.any():
        return low, low
    anchor = np.unravel_index(int(np.argmax(np.where(close, patch, -np.inf))), patch.shape)
    level = max(float(floor), SPOT_LEVEL * float(patch[anchor]))
    bright = patch >= level

    def edges(line_bright, line_unmasked, at: int) -> tuple[int, int]:
        """The first and last index of the bright run through ``at`` (gaps of at most GAP_PX masked pixels)."""
        found = [at, at]
        for side, step in ((0, -1), (1, 1)):
            index, gap = at, 0
            while 0 <= index + step < line_bright.size:
                index += step
                if line_unmasked[index]:
                    if not line_bright[index]:
                        break
                    found[side], gap = index, 0
                else:
                    gap += 1
                    if gap > GAP_PX:
                        break
        return found[0], found[1]

    row, column = anchor
    first, last = edges(bright[row], unmasked[row], column)
    half_width = max(x - (left + first), (left + last + 1) - x) + 1.0
    first, last = edges(bright[:, column], unmasked[:, column], row)
    half_height = max(y - (top + first), (top + last + 1) - y) + 1.0
    return float(np.clip(half_width, low, high)), float(np.clip(half_height, low, high))


__all__ = ["SPECULAR_IN_CUT", "SpecularInCut", "specular_in_cut", "specular_point"]

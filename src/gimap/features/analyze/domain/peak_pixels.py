"""What the detector pixels under a peak of I(q) say about it: how much of its ring was measured, whether a gap or
the beamstop edge crosses it, and whether saturated pixels lie in it.

* ``coverage`` — the share of |χ| 0–90° (1° bins, folded) in which the ring q ± FWHM/2 has a valid pixel above the
  sample horizon. Below ``LOW_COVERAGE`` the peak's area, width and orientation rest on a small part of the ring.
* ``gap_edge`` — the share of the ring's pixels that are valid changes by more than ``GAP_STEP`` across q ± FWHM: a
  detector gap, the beamstop or the edge of a mask cuts the peak, so its shape in I(q) is partly that of the cut.
* ``saturated`` — saturated pixels in q ± FWHM that are not isolated (two side by side, or one next to a pixel above
  half the saturation level): such pixels make the height and area too small and the orientation look more
  isotropic than it is. The level is the valid range's maximum when one is set, else the full scale 2ⁿ − 1 of the
  detector's counter when the frame's highest value is one (n ≥ 12; a single frame, not a sum).
* ``presence`` — the share of the 15° sectors of χ (those with pixels in the band and beside it) in which the band
  q ± FWHM/2 stands ``PRESENCE_SIGMA`` standard errors above the pixels 1–2 FWHM beside it: a ring that runs round
  (a powder) is present in nearly all of them, hot pixels or a zinger in one place in one or two.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage

LOW_COVERAGE = 0.25
PRESENCE_SECTORS = 24
PRESENCE_SIGMA = 3.0
PRESENCE_MIN_SECTORS = 4
"""Sectors with pixels in the band and beside it that ``presence`` needs (fewer: ``None``)."""
GAP_STEP = 0.20
FULL_SCALE_BITS = range(12, 33)


@dataclass(frozen=True)
class PeakPixels:
    q: float
    coverage: float
    gap_edge: bool
    saturated: int
    level: Optional[float]
    """The saturation level used (raw value); ``None`` when none is known."""
    presence: Optional[float] = None
    """Share of the χ sectors measured in which the peak stands out (``None``: no image or too few sectors)."""

    @property
    def low_coverage(self) -> bool:
        return self.coverage < LOW_COVERAGE

    def record(self) -> dict:
        return {"q": self.q, "ring_coverage": self.coverage, "low_ring_coverage": self.low_coverage,
                "gap_edge": self.gap_edge,
                "saturated_pixels": self.saturated, "saturation_level": self.level,
                **({} if self.presence is None else {"ring_presence": self.presence})}


def full_scale(raw: np.ndarray) -> Optional[float]:
    """The counter's full scale 2ⁿ − 1 when the frame's highest value is one (``None`` otherwise)."""
    finite = raw[np.isfinite(raw)] if np.issubdtype(raw.dtype, np.floating) else raw.ravel()
    if finite.size == 0:
        return None
    top = float(finite.max())
    for bits in FULL_SCALE_BITS:
        if top == float(2 ** bits - 1):
            return top
    return None


def saturated_mask(raw: np.ndarray, level: float) -> np.ndarray:
    """Pixels at or above ``level`` that are not isolated (see the module text)."""
    at = np.asarray(raw >= level)
    if not at.any():
        return at
    neighbours = ndimage.convolve(at.astype(np.int8), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.int8),
                                  mode="constant")
    bright = np.asarray(raw > 0.5 * level)
    bright_near = ndimage.convolve(bright.astype(np.int8), np.ones((3, 3), np.int8), mode="constant") - bright
    return at & ((neighbours > 0) | (bright_near > 0))


def peak_pixels(q_map: np.ndarray, chi_deg: np.ndarray, inside: np.ndarray, valid: np.ndarray, centre: float,
                fwhm: float, saturated: Optional[np.ndarray] = None, level: Optional[float] = None,
                image: Optional[np.ndarray] = None) -> PeakPixels:
    """The pixel checks of the peak at ``centre`` (Å⁻¹) of width ``fwhm``. ``inside``: pixels that could see the ring
    (above the sample horizon, on the detector); ``valid``: those of them that count; ``saturated``: see
    ``saturated_mask``; ``image``: the corrected intensities, for ``presence``."""
    half = 0.5 * max(float(fwhm), 1e-6)
    band = inside & (np.abs(q_map - centre) <= half)
    seen = np.zeros(90, dtype=bool)
    folded = np.clip(np.floor(np.abs(chi_deg[band & valid])), 0, 89).astype(int)
    seen[folded] = True
    edges = np.linspace(centre - 2 * half, centre + 2 * half, 7)
    shares = []
    for low, high in zip(edges[:-1], edges[1:]):
        ring = inside & (q_map >= low) & (q_map < high)
        total = int(np.count_nonzero(ring))
        if total:
            shares.append(np.count_nonzero(ring & valid) / total)
    gap = len(shares) >= 2 and (max(shares) - min(shares)) > GAP_STEP
    count = 0
    if saturated is not None:
        count = int(np.count_nonzero(saturated & inside & (np.abs(q_map - centre) <= 2 * half)))
    return PeakPixels(float(centre), float(seen.mean()), bool(gap), count,
                      None if level is None or not math.isfinite(level) else float(level),
                      None if image is None else _presence(image, q_map, chi_deg, inside & valid, centre, half))


def _presence(image, q_map, chi_deg, usable, centre: float, half: float) -> Optional[float]:
    """``PeakPixels.presence``: in how many χ sectors the band stands out of the pixels beside it."""
    delta = np.abs(q_map - centre)
    near = usable & (delta <= 4 * half)  # the band and the pixels beside it: a small part of the frame
    delta = delta[near]
    values = np.asarray(image, dtype=np.float64)[near]
    finite = np.isfinite(values)
    delta, values = delta[finite], values[finite]
    sector = (np.floor((np.asarray(chi_deg, dtype=np.float64)[near][finite] + 180.0) / (360.0 / PRESENCE_SECTORS))
              .astype(np.int64) % PRESENCE_SECTORS)

    def means(selected):
        index = sector[selected]
        count = np.bincount(index, minlength=PRESENCE_SECTORS).astype(np.float64)
        total = np.bincount(index, weights=values[selected], minlength=PRESENCE_SECTORS)
        return count, total / np.maximum(count, 1.0), index

    band = delta <= half
    side = delta > 2 * half
    band_n, band_mean, _ = means(band)
    side_n, side_mean, side_index = means(side)
    deviations = values[side] - side_mean[side_index]
    spread = (np.bincount(side_index, weights=deviations * deviations, minlength=PRESENCE_SECTORS)
              / np.maximum(side_n - 1.0, 1.0))  # unbiased, in two passes
    counted = (band_n >= 3) & (side_n >= 6)
    if np.count_nonzero(counted) < PRESENCE_MIN_SECTORS:
        return None
    band_n, band_mean, side_n, side_mean, spread = (array[counted] for array in (
        band_n, band_mean, side_n, side_mean, spread))
    error = np.sqrt(spread / band_n + spread / side_n)
    excess = band_mean - side_mean
    return float(np.mean(excess > PRESENCE_SIGMA * np.maximum(error, 1e-12)))


__all__ = ["GAP_STEP", "LOW_COVERAGE", "PRESENCE_SIGMA", "PeakPixels", "full_scale", "peak_pixels", "saturated_mask"]

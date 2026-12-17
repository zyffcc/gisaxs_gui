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
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage

LOW_COVERAGE = 0.25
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

    @property
    def low_coverage(self) -> bool:
        return self.coverage < LOW_COVERAGE

    def record(self) -> dict:
        return {"q": self.q, "ring_coverage": self.coverage, "low_ring_coverage": self.low_coverage,
                "gap_edge": self.gap_edge,
                "saturated_pixels": self.saturated, "saturation_level": self.level}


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
                fwhm: float, saturated: Optional[np.ndarray] = None, level: Optional[float] = None) -> PeakPixels:
    """The pixel checks of the peak at ``centre`` (Å⁻¹) of width ``fwhm``. ``inside``: pixels that could see the ring
    (above the sample horizon, on the detector); ``valid``: those of them that count; ``saturated``: see
    ``saturated_mask``."""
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
                      None if level is None or not math.isfinite(level) else float(level))


__all__ = ["GAP_STEP", "LOW_COVERAGE", "PeakPixels", "full_scale", "peak_pixels", "saturated_mask"]

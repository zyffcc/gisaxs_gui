"""How far a standard's rings lie from its lines with a geometry: one common factor (Physics and Methods 6.13).

A geometry made on an image of a standard puts the standard's rings within about 0.1 % of its lines. A geometry from
another set-up, most often another distance, moves every ring by nearly one factor. The ring positions (q, Å⁻¹) are
paired with the lines at the one common factor q/line that pairs the most rings (``common_offset``); the median offset
of those pairs, their spread about it, and the distance that would put the rings on the lines (``matching_distance``)
describe the geometry. Fewer than ``MIN_RINGS`` pairs leave it unjudged: two rings can coincide with lines by chance.
"""

from __future__ import annotations

import math
import statistics
from typing import Optional, Sequence

CALIBRANT_TOLERANCE = 0.005
"""Largest median offset (relative) that a geometry of this image leaves: the image-standard search accepts a
calibration whose lines land within 0.5 %; one fitted on the image gives about 0.1 %."""
PAIR_WINDOW = 0.06
"""A ring is paired with a line within 6 % of it; the common factor is chosen among those pairings."""
PAIR_TOLERANCE = 0.003
"""Rings within 0.3 % of the common factor count as paired with it."""
MIN_RINGS = 3
"""Rings that must pair with the lines at one factor before the geometry is judged."""


def common_offset(positions: Sequence[float], lines: Sequence[float],
                  tolerance: float = PAIR_TOLERANCE) -> list[tuple[float, float]]:
    """The (ring q, line q) pairs at the one common factor q/line that pairs the most rings, within ``tolerance`` of
    it (each line once; ties: the factor nearest 1). Empty when no ring lies within ``PAIR_WINDOW`` of a line."""
    lines = [float(line) for line in lines if line > 0 and math.isfinite(line)]
    positions = [float(q) for q in positions if q > 0 and math.isfinite(q)]
    trials = [q / line for q in positions for line in lines if abs(q / line - 1.0) <= PAIR_WINDOW]
    best: list[tuple[float, float]] = []
    for factor in sorted(trials, key=lambda value: abs(value - 1.0)):
        pairs, used = [], set()
        for q in positions:
            line = min(lines, key=lambda value: abs(q / (value * factor) - 1.0))
            if line not in used and abs(q / (line * factor) - 1.0) <= tolerance:
                pairs.append((float(q), line))
                used.add(line)
        if len(pairs) > len(best):
            best = pairs
    return best


def matching_distance(distance_mm: float, wavelength_a: Optional[float], pairs) -> float:
    """The distance that puts each paired ring (at the radius it has now) on its line: the median of
    L · tan 2θ_ring / tan 2θ_line on a flat detector (2θ below 90°, where r = L tan 2θ holds), or L · q_ring / q_line
    without a wavelength."""
    ratios = []
    for q, line in pairs:
        if wavelength_a and wavelength_a > 0 and max(q, line) * wavelength_a / (4 * math.pi) < math.sqrt(0.5):
            ring, own = (2 * math.asin(value * wavelength_a / (4 * math.pi)) for value in (q, line))
            ratios.append(math.tan(ring) / math.tan(own))
        else:
            ratios.append(q / line)
    return distance_mm * statistics.median(ratios)


def judge_rings(positions: Sequence[float], lines: Sequence[float], *, distance_mm: Optional[float] = None,
                wavelength_a: Optional[float] = None, tolerance: float = PAIR_TOLERANCE) -> dict:
    """``count`` (rings paired at the common factor) and ``ok`` (``None``: fewer than ``MIN_RINGS``); with enough
    rings also ``offset`` (median q/line − 1), ``spread`` (largest |offset − median|), ``largest`` (largest |offset|)
    and, when the geometry is off and a distance is given, ``matching_distance_mm``."""
    pairs = common_offset([float(q) for q in positions], lines, tolerance)
    if len(pairs) < MIN_RINGS:
        return {"count": len(pairs), "ok": None}
    offsets = [q / line - 1.0 for q, line in pairs]
    offset = statistics.median(offsets)
    record = {"count": len(pairs), "offset": offset, "spread": max(abs(value - offset) for value in offsets),
              "largest": max(abs(value) for value in offsets), "ok": abs(offset) <= CALIBRANT_TOLERANCE}
    if not record["ok"] and distance_mm and distance_mm > 0:
        record["matching_distance_mm"] = matching_distance(float(distance_mm), wavelength_a, pairs)
    return record


__all__ = ["CALIBRANT_TOLERANCE", "MIN_RINGS", "PAIR_TOLERANCE", "PAIR_WINDOW", "common_offset", "judge_rings",
           "matching_distance"]

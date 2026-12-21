"""Whether a phase's rings explain the peaks once every d is scaled by one common factor (Physics and Methods 7.10,
eq. 7.42g–h).

A wrong sample–detector distance or wavelength moves every ring by nearly one factor, as a lattice larger or smaller
by that factor does: a phase that explains no peak at its own scale may explain several at one common scale. For a
factor g = q_obs/q_hkl in [G_MIN, G_MAX], outside 1 ± NEAR_ONE (where the assignment itself decides), the rings at
g q_r explain peak i when

    |q_i − g q_r| ≤ δ'_i = max(δ_i, SLACK q_i)

(δ_i the assignment window of eq. 7.42; SLACK because a distance error scales q by a factor that drifts with 2θ). The
chance p of explaining as many at random (eq. 7.42e with δ'_i, at that g) is corrected for the K independent factors
searched,

    K = ⌈ ln(G_MAX/G_MIN) / median(δ'_i/q_i) ⌉,      p_K = 1 − (1 − p)^K,

and a common scale is reported when it explains at least MIN_PEAKS peaks, leaves no strong ring of the phase in the
range without a peak and p_K < LEVEL. The level is looser than that of Rank Phases: the phase is one the person gave,
tested once, and the answer is a pointer to the geometry, not an identification; p_K is reported with it. Only one
parameter, the scale, is searched (no offset): with three peaks a scale and an offset would leave one degree of
freedom. It says where to look (the geometry, or the lattice), not which.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .assignment import tolerance
from .phase_ranking import STRONG_SHARE, MeasuredPeak, Ring, tail_probability

G_MIN, G_MAX = 0.90, 1.10
"""The factors q_obs/q_hkl searched: a distance or wavelength error of up to about 10 %."""
NEAR_ONE = 0.015
"""Factors within this of 1 are left to the assignment (its windows reach a few per mille)."""
SLACK = 0.005
"""The smallest window as a share of q: the scale of a distance error drifts by this much across a GIWAXS frame."""
MIN_PEAKS = 3
LEVEL = 0.1


@dataclass(frozen=True)
class ScaleMatch:
    factor: float
    """g = q_obs/q_hkl; every d of the phase times 1/g explains the peaks."""
    explained: tuple[int, ...]
    """Indices of the peaks explained at this factor."""
    labels: tuple[str, ...]
    """The hkl of the ring each explained peak lies at."""
    chance_p: float
    trials: int
    """K, the independent factors searched."""
    strong_missing: tuple[str, ...]

    @property
    def relative_d(self) -> float:
        """(d_obs − d_hkl)/d_hkl = 1/g − 1."""
        return 1.0 / self.factor - 1.0

    @property
    def corrected_p(self) -> float:
        if self.chance_p >= 1.0:
            return 1.0
        return float(-math.expm1(self.trials * math.log1p(-self.chance_p)))

    @property
    def found(self) -> bool:
        return len(self.explained) >= MIN_PEAKS and not self.strong_missing and self.corrected_p < LEVEL


def _windows(peaks: Sequence[MeasuredPeak]) -> np.ndarray:
    return np.array([max(tolerance(peak.q_err, peak.fwhm), SLACK * peak.q) for peak in peaks], dtype=float)


def _matches(q: np.ndarray, windows: np.ndarray, ring_q: np.ndarray) -> list[tuple[int, int]]:
    """(peak, ring) of every peak within its window of its nearest ring."""
    if not ring_q.size:
        return []
    order = np.argsort(ring_q, kind="stable")
    ordered = ring_q[order]
    place = np.searchsorted(ordered, q)
    left, right = np.clip(place - 1, 0, ordered.size - 1), np.clip(place, 0, ordered.size - 1)
    nearest = order[np.where(np.abs(ordered[left] - q) <= np.abs(ordered[right] - q), left, right)]
    return [(int(index), int(nearest[index])) for index in np.flatnonzero(np.abs(ring_q[nearest] - q) <= windows)]


def common_scale(peaks: Sequence[MeasuredPeak], rings: Sequence[Ring], q_range: tuple[float, float],
                 intensities: bool = True) -> Optional[ScaleMatch]:
    """The common factor that explains the most peaks (``None`` without peaks or rings); ``found`` says whether it is
    reported (see the module docstring)."""
    low, high = sorted(float(value) for value in q_range)
    usable = [ring for ring in rings if ring.q > 0 and (not intensities or ring.intensity > 0)]
    q = np.array([peak.q for peak in peaks], dtype=float)
    if not usable or not q.size or not high > low:
        return None
    windows = _windows(peaks)
    weights = np.array([peak.area if peak.area and math.isfinite(peak.area) and peak.area > 0 else 1.0
                        for peak in peaks])
    base = np.array([ring.q for ring in usable], dtype=float)

    def inside(factor):
        scaled = base * factor
        keep = (scaled >= low) & (scaled <= high)
        return scaled[keep], np.flatnonzero(keep)

    def evaluate(factor):
        scaled, kept = inside(factor)
        pairs = _matches(q, windows, scaled)
        return pairs, kept, (len(pairs), float(weights[[i for i, _ in pairs]].sum()) if pairs else 0.0)

    factors = sorted({float(value / ring) for value in q for ring in base
                      if G_MIN <= value / ring <= G_MAX and abs(value / ring - 1.0) >= NEAR_ONE})
    best = None
    for factor in factors:
        pairs, kept, merit = evaluate(factor)
        if pairs and (best is None or merit > best[2]):
            best = (factor, pairs, merit, kept)
    if best is None:
        return None
    factor, pairs, merit, kept = best
    refined = float(np.exp(np.mean([math.log(q[i] / base[kept[r]]) for i, r in pairs])))
    if G_MIN <= refined <= G_MAX and abs(refined - 1.0) >= NEAR_ONE:
        again, kept_again, merit_again = evaluate(refined)
        if merit_again >= merit:
            factor, pairs, kept = refined, again, kept_again
    scaled = base[kept] * factor
    volume = high ** 3 - max(0.0, low) ** 3
    chances = [1.0 - math.exp(-2.0 * window * 3.0 * scaled.size * value ** 2 / volume)
               for value, window in zip(q, windows)]
    power = np.array([usable[i].intensity / usable[i].q ** 2 if intensities else 1.0 for i in kept])
    seen = np.array([bool(np.any(np.abs(q - ring) <= windows)) for ring in scaled], dtype=bool)
    strong = power >= STRONG_SHARE * power.max() if power.size and intensities else np.zeros(power.size, bool)
    missing = tuple(usable[kept[i]].label for i in sorted(np.flatnonzero(strong & ~seen), key=lambda i: -power[i]))
    trials = max(1, math.ceil(math.log(G_MAX / G_MIN) / float(np.median(windows / q))))
    return ScaleMatch(factor, tuple(i for i, _ in pairs), tuple(usable[kept[r]].label for _, r in pairs),
                      tail_probability(chances, len(pairs)), trials, missing)


__all__ = ["G_MAX", "G_MIN", "LEVEL", "MIN_PEAKS", "NEAR_ONE", "SLACK", "ScaleMatch", "common_scale"]

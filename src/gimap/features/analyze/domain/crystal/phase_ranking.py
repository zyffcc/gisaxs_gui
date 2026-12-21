"""Rank candidate phases by how well their powder rings explain the peaks of one I(q) (Physics and Methods 7.10,
eq. 7.42a–d).

For measured peaks i (q_i, σ_i, FWHM_i, area A_i) and the powder rings r of one phase inside the measured q range,
with tolerance δ_i = max(3 σ_i, FWHM_i / 2) (the assignment rule, eq. 7.42):

    explained:  E = Σ_i A_i [∃ r: |q_i − q_r| ≤ δ_i] / Σ_i A_i
    seen:       S = Σ_r P_r [∃ i: |q_i − q_r| ≤ δ_i] / Σ_r P_r,    P_r = m_r |F_r|² / q_r²
    merit:      M = E · S

``P_r`` is the ring's intensity in an azimuthally averaged powder I(q) (the Lorentz factor of a ring, 1/q²; no
polarisation, absorption or Debye–Waller factor). A phase known only by its cell has no intensities: S is then the
share of its rings in the range at a measured peak, and no ring is called strong. A phase with many rings explains
peaks by chance. With the phase's N rings in [q_min, q_max] spread as reciprocal lattice points are (∝ q²), peak i
lies within δ_i of one of them at random with probability

    c_i = 1 − exp(−2 δ_i ρ_i),    ρ_i = 3 N q_i² / (q_max³ − q_min³),    C = Σ_i c_i

and the chance of explaining at least the n peaks it explains is p = Prob(Σ_i B_i ≥ n), B_i = 1 with probability c_i
(a Poisson-binomial tail). Among N_ph phases ranked together one reaches p at random with probability
p_N = 1 − (1 − p)^N_ph (Šidák); a phase with p_N > 0.05 is marked as possibly a coincidence. The ranking is a pointer to
phases to check (Unit Cell, pole figures), not an identification: texture, strain or a wrong geometry change which
rings are seen and where.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .assignment import tolerance

STRONG_SHARE = 0.1
"""A ring whose powder intensity P_r is at least this share of the strongest ring in the range is a strong ring."""
CHANCE_LEVEL = 0.05
"""A phase whose explained peaks rings at random would match with a probability above this is marked as possibly a
coincidence."""


@dataclass(frozen=True)
class MeasuredPeak:
    q: float
    q_err: Optional[float]
    fwhm: Optional[float]
    area: Optional[float] = None


@dataclass(frozen=True)
class Ring:
    q: float
    intensity: float
    """m |F|² summed over the reflections at q."""
    label: str


@dataclass(frozen=True)
class PhaseScore:
    explained: tuple[int, ...]
    """Indices of the measured peaks a ring of the phase explains."""
    explained_share: float
    """E: the share of the measured peak area they hold."""
    seen_share: Optional[float]
    """S: the share of the phase's powder intensity in the range at a measured peak (None: no ring in the range)."""
    merit: float
    chance: float
    """C: the peaks a phase with this many rings explains by chance."""
    chance_p: float
    """p: the probability that rings at random explain at least as many peaks (1 when none is explained)."""
    strong_missing: tuple[str, ...]
    """Strong rings (P_r ≥ 10 % of the strongest) with no measured peak, strongest first (none without intensities)."""
    relative_d: Optional[float]
    """Median (d_obs − d_hkl)/d_hkl of the explained peaks."""
    rings_in_range: int
    intensities: bool = True
    """False: a phase known only by positions; S is the share of its rings seen."""
    trials: int = 1
    """N_ph: the phases ranked together (``family_p``)."""

    @property
    def family_p(self) -> float:
        """p_N = 1 − (1 − p)^N_ph: the chance that one of the N_ph phases ranked explains as many peaks at random."""
        if self.chance_p >= 1.0:
            return 1.0
        return float(-math.expm1(max(1, self.trials) * math.log1p(-self.chance_p)))

    @property
    def coincidence(self) -> bool:
        return bool(self.explained) and self.family_p > CHANCE_LEVEL


def _weight(peak: MeasuredPeak) -> float:
    if peak.area is not None and math.isfinite(peak.area) and peak.area > 0:
        return float(peak.area)
    return 1.0


def tail_probability(chances: Sequence[float], n: int) -> float:
    """Prob(Σ B_i ≥ n) for independent B_i that are 1 with probability ``chances[i]`` (Poisson-binomial)."""
    if n <= 0:
        return 1.0
    distribution = np.array([1.0])
    for chance in chances:
        distribution = np.convolve(distribution, [1.0 - chance, chance])
    return float(min(1.0, distribution[n:].sum()))


def score_phase(peaks: Sequence[MeasuredPeak], rings: Sequence[Ring], q_range: tuple[float, float],
                intensities: bool = True, seen_peaks: Optional[Sequence[MeasuredPeak]] = None) -> PhaseScore:
    """The ranking numbers of one phase (see the module docstring); ``q_range`` is the measured I(q)'s q range;
    ``intensities`` False for a phase known only by positions (every ring counts the same). ``seen_peaks`` (default
    ``peaks``) are the peaks a ring is seen at: all peaks found, when ``peaks`` are those other phases leave
    unexplained (a ring under a peak of another phase is not missing)."""
    low, high = sorted(float(value) for value in q_range)
    inside = [ring for ring in rings
              if ring.q > 0 and low <= ring.q <= high and (not intensities or ring.intensity > 0)]
    ring_q = np.array([ring.q for ring in inside], dtype=float)
    windows = [tolerance(peak.q_err, peak.fwhm) for peak in peaks]
    weights = np.array([_weight(peak) for peak in peaks], dtype=float)
    volume = high ** 3 - max(0.0, low) ** 3
    explained, shifts, chances = [], [], []
    for index, (peak, window) in enumerate(zip(peaks, windows)):
        if ring_q.size:
            gaps = ring_q - peak.q
            nearest = int(np.argmin(np.abs(gaps)))
            if abs(gaps[nearest]) <= window:
                explained.append(index)
                if peak.q > 0:
                    shifts.append(gaps[nearest] / peak.q)  # (d_obs − d_hkl)/d_hkl = (q_hkl − q_obs)/q_obs
        density = 3.0 * len(inside) * peak.q ** 2 / volume if volume > 0 else 0.0
        chances.append(1.0 - math.exp(-2.0 * window * density))
    total = float(weights.sum())
    explained_share = float(weights[explained].sum()) / total if total > 0 else 0.0
    if intensities:
        power = np.array([ring.intensity / ring.q ** 2 for ring in inside], dtype=float)
    else:
        power = np.ones(len(inside))
    seen_at = list(peaks if seen_peaks is None else seen_peaks)
    seen_windows = [tolerance(peak.q_err, peak.fwhm) for peak in seen_at]
    seen = np.array([any(abs(ring.q - peak.q) <= window for peak, window in zip(seen_at, seen_windows))
                     for ring in inside], dtype=bool)
    seen_share = float(power[seen].sum() / power.sum()) if power.size and power.sum() > 0 else None
    strong = power >= STRONG_SHARE * power.max() if power.size and intensities else np.zeros(len(inside), dtype=bool)
    missing = sorted((index for index in range(len(inside)) if strong[index] and not seen[index]),
                     key=lambda index: -power[index])
    return PhaseScore(
        tuple(explained), explained_share, seen_share, explained_share * (seen_share or 0.0), float(sum(chances)),
        tail_probability(chances, len(explained)), tuple(inside[index].label for index in missing),
        float(np.median(shifts)) if shifts else None, len(inside), intensities,
    )


def ranked(scores: Sequence[PhaseScore]) -> list[int]:
    """Indices of ``scores`` by merit M, then by the explained share E, best first."""
    return sorted(range(len(scores)), key=lambda index: (-scores[index].merit, -scores[index].explained_share))


__all__ = ["CHANCE_LEVEL", "STRONG_SHARE", "MeasuredPeak", "PhaseScore", "Ring", "ranked", "score_phase",
           "tail_probability"]

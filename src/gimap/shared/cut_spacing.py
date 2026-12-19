"""The length 2π/q* of a horizontal GISAXS cut I(qy) and the ordered structure its maxima name (Physics and Methods 8.4).

Run Automatic Analysis and Analyze's numbers without a model read the cut the same way: the half (or the mean of both
halves) a fit would take (``signed_cut``), the peak search of ``radial_peaks`` with a background window of 0.02 Å⁻¹,
maxima at least ten bins from qy = 0. The strongest resolved side maximum gives 2π/q*; without one, the strongest
shoulder (SNR ≥ 5): a change of slope, a hint rather than a measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .mesophase import Structure, structure
from .profiles import Profile
from .radial_peaks import find_peaks
from .signed_cut import choose_halves, prepare_cut

SPACING_MIN_POINTS = 10
"""Maxima closer to qy = 0 than this many bins belong to the central peak."""
SPACING_WINDOW = 0.02
"""Background window of the peak search, Å⁻¹."""
SHOULDER_MIN_SNR = 5.0
NOT_REFLECTIONS = frozenset({"spike", "broad", "fit_failed"})
"""Maxima that are no Bragg reflection of an ordered film: a spike, a halo (wider than ``BROAD_RELATIVE_WIDTH`` of its
q: the correlation peak of particles, a form factor), a maximum whose fit failed."""


@dataclass(frozen=True)
class Spacing:
    q: float
    """|qy| of the side maximum (Å⁻¹)."""
    distance_nm: float
    """2π / q* in nm: a length scale of the cut, not necessarily the particle spacing (a form factor or the beam
    tail makes a shoulder too; BornAgain simulations without interference show one). The name is kept for the
    records that store it."""
    snr: float
    kind: str = "maximum"
    """``maximum`` (a resolved side peak) or ``shoulder`` (a change of slope only: a hint, not a measurement)."""


def ordered_structure(peaks, *, q_min: float, step: float) -> Optional[Structure]:
    """The ordered structure the sharp side maxima of I(qy) beyond ``q_min`` are consistent with (``shared.mesophase``:
    the ratios of their positions, δ half a bin), or None when they name none."""
    positions = sorted(abs(float(peak.q)) for peak in peaks
                       if abs(peak.q) >= q_min and not NOT_REFLECTIONS.intersection(peak.flags))
    found = structure(positions, 0.5 * float(step or 0.0))
    return found if found.ok else None


def _strongest(peaks):
    """The highest SNR, among the peaks not cut off by the end of the searched range when there are any: the tail of
    the central peak where the search starts is strong in counts but has no position of its own (``at_edge``)."""
    inside = [peak for peak in peaks if "at_edge" not in peak.flags]
    return max(inside or peaks, key=lambda peak: peak.snr)


def spacing_from_peaks(peaks, *, q_min: float) -> Optional[Spacing]:
    """The strongest side maximum away from qy = 0 as a length 2π/q*; else the strongest shoulder."""
    side = [peak for peak in peaks if abs(peak.q) >= q_min and "spike" not in peak.flags]
    resolved = [peak for peak in side if "broad" not in peak.flags and "fit_failed" not in peak.flags]
    if resolved:
        best, kind = _strongest(resolved), "maximum"
    else:
        shoulders = [peak for peak in side if peak.snr >= SHOULDER_MIN_SNR]
        if not shoulders:
            return None
        best, kind = _strongest(shoulders), "shoulder"
    q = abs(float(best.q))
    return Spacing(q, 2.0 * math.pi / q / 10.0, float(best.snr), kind)


@dataclass(frozen=True)
class CutSpacing:
    spacing: Optional[Spacing]
    structure: Optional[Structure]
    peaks: tuple
    side: str
    note: str
    q_min: float


def cut_spacing(q, intensity, sigma, pixels, side: Optional[str] = None, *, min_points: int = SPACING_MIN_POINTS,
                background_window: Optional[float] = None) -> CutSpacing:
    """2π/q* and the ordered structure of the signed cut (``side``: the half a fit takes, ``choose_halves`` when
    ``None``)."""
    if side is None:
        side = choose_halves(q, intensity, pixels).fit_side
    prepared = prepare_cut(q, intensity, sigma, pixels, side)
    _marginal, error = prepared.errors_or_estimate()
    search = find_peaks(Profile.of(prepared.q, prepared.intensity, error),
                        background_window=background_window or SPACING_WINDOW)
    step = float(search.step or 0.0)
    q_min = max(1, int(min_points)) * step
    return CutSpacing(spacing_from_peaks(search.peaks, q_min=q_min), ordered_structure(search.peaks, q_min=q_min,
                      step=step), tuple(search.peaks), side, prepared.note, q_min)


__all__ = ["CutSpacing", "NOT_REFLECTIONS", "SHOULDER_MIN_SNR", "SPACING_MIN_POINTS", "SPACING_WINDOW", "Spacing",
           "cut_spacing", "ordered_structure", "spacing_from_peaks"]

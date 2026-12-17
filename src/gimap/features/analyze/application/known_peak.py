"""Distance from a known peak (Analyze ▸ Geometry): the peaks of the frame's radial I(q) near a known spacing, and the
distance that puts the chosen one at that spacing (``domain/known_peak.py``, which states the method).

The peaks are those of the peak table (``radial_peaks.find_peaks`` on the radial curve). The pixels are the ones the
radial curve averages: valid, above the sample horizon in GIWAXS, not filled from the mirror side. The geometry is
not changed here; the dialog shows the new distance in its field and a profile saved from it records where it came
from (``record_text``).
"""

from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np

from src.gimap.shared.profiles import Profile
from src.gimap.shared.radial_peaks import find_peaks

from ..domain.giwaxs import giwaxs_maps
from ..domain.known_peak import KnownPeakDistance, candidates, solve_distance
from ..domain.models import GIWAXS, TRANSMISSION
from .models import FrameAnalysis
from .pole_figure import _radial_in_q

NO_RADIAL = "This frame has no radial I(q) to find the peak in (GIWAXS and transmission frames have one)."
NO_GEOMETRY = "Open a frame with a geometry first."
NONE_NEAR = ("No peak of I(q) lies within ±15 % of q = {q} Å⁻¹ (d = {d} Å). Check the spacing and its unit (Å), the "
             "wavelength and the beam centre.")


class NoPeakNear(ValueError):
    """No peak within the window: ``NONE_NEAR`` with ``values`` (``q``, ``d`` as printed)."""

    def __init__(self, q_known: float, d_known: float):
        self.values = {"q": f"{q_known:.4g}", "d": f"{d_known:.4g}"}
        super().__init__(NONE_NEAR.format(**self.values))


def radial_peaks(analysis: Optional[FrameAnalysis]) -> list:
    """The fitted peaks of the frame's radial I(q), in Å⁻¹ (as in the peak table)."""
    if analysis is None or analysis.geometry is None:
        raise ValueError(NO_GEOMETRY)
    radial = _radial_in_q(analysis) if analysis.kind in (GIWAXS, TRANSMISSION) else None
    if radial is None:
        raise ValueError(NO_RADIAL)
    curve = analysis.reduction.curve("radial")
    return list(find_peaks(Profile.of(*radial, curve.pixels)).peaks)


def peaks_near(analysis: Optional[FrameAnalysis], d_known: float) -> list:
    """The peaks within ±15 % of the known spacing's q, nearest first (``ValueError`` when there is none)."""
    if not d_known or d_known <= 0:
        raise ValueError("The known spacing must be a positive number.")
    q_known = 2.0 * math.pi / float(d_known)
    near = candidates(radial_peaks(analysis), q_known)
    if not near:
        raise NoPeakNear(q_known, float(d_known))
    return near


def distance_from_known_peak(analysis: Optional[FrameAnalysis], d_known: float, peak) -> KnownPeakDistance:
    """The distance at which ``peak`` (one of ``peaks_near``) lies at the known spacing ``d_known`` (Å)."""
    if analysis is None or analysis.geometry is None:
        raise ValueError(NO_GEOMETRY)
    geometry, kind = analysis.geometry, analysis.kind
    usable = np.asarray(analysis.valid, dtype=bool)
    if analysis.filled_pixels is not None:
        usable = usable & ~analysis.filled_pixels
    q = chi = None
    if kind == GIWAXS:
        maps = giwaxs_maps(analysis.shape, geometry)
        usable = usable & maps.above_horizon
        q, chi = maps.q.astype(np.float64), maps.chi_deg
    return solve_distance(geometry, kind, np.asarray(analysis.data, dtype=np.float64), usable, peak,
                          2.0 * math.pi / float(d_known), q=q, chi_deg=chi)


def known_peak_summary(analysis: Optional[FrameAnalysis], d_known: float) -> dict:
    """For the automatic analysis (``--known-peak``): the peaks within ±15 % of the known spacing (``candidates``,
    nearest first), each with the distance that would put it there (``distance_mm``, ``previous_mm``, ``sigma_mm``,
    ``q_measured``, ``q_measured_err``, ``change``, ``large_change``, ``mostly_out_of_plane``, ``record``: the
    source line of ``record_text``). ``error`` instead when no peak or no radial I(q) is there. Nothing is applied:
    the run chooses among them (``assistant/application/known_peak_step.py``)."""
    try:
        near = peaks_near(analysis, d_known)
    except ValueError as error:
        return {"error": str(error), "candidates": []}
    refraction = bool(analysis.geometry.refraction)
    found = []
    for peak in near:
        result = distance_from_known_peak(analysis, d_known, peak)
        found.append({"q": float(peak.q), "q_err": float(peak.q_err or 0.0), "distance_mm": result.distance_m * 1e3,
                      "previous_mm": result.previous_m * 1e3,
                      "sigma_mm": None if result.sigma_m is None else result.sigma_m * 1e3,
                      "q_measured": result.q_measured, "q_measured_err": result.q_measured_err,
                      "change": result.change, "large_change": result.large_change,
                      "mostly_out_of_plane": result.mostly_out_of_plane, "refraction_set": refraction,
                      "record": record_text(result)})
    return {"d_known": float(d_known), "q_known": 2.0 * math.pi / float(d_known), "candidates": found}


_REFERENCE = re.compile(r"distance from a known peak: d = \S+ Å \(q = ([0-9.eE+-]+) Å⁻¹\)")


def reference_q(source: Optional[str]) -> Optional[float]:
    """The known q (Å⁻¹) a profile's distance was set from (its source as ``record_text`` writes it), else ``None``:
    that peak is the calibration reference of every frame the profile is used for, not a measurement."""
    found = _REFERENCE.search(source or "")
    return None if found is None else float(found.group(1))


_RECORD = re.compile(r"(?: · )?distance from a known peak: .*?; centre, tilt and wavelength kept")


def with_record(source: Optional[str], record: str) -> str:
    """``source`` of a profile whose distance is now set from a known peak: the earlier source with ``record``
    (``record_text``) in place of a record it had, so ``reference_q`` reads the peak in use."""
    kept = _RECORD.sub("", source or "").strip(" ·")
    return f"{kept} · {record}" if kept else record


def record_text(result: KnownPeakDistance) -> str:
    """The line a profile saved with this distance keeps as its source (English, for the export record)."""
    sigma = f" ± {result.sigma_m * 1e3:.2g} mm (peak position only)" if result.sigma_m else ""
    return (f"distance from a known peak: d = {result.d_known:.5g} Å (q = {result.q_known:.5g} Å⁻¹), measured at "
            f"{result.q_measured:.5g} Å⁻¹ with {result.previous_m * 1e3:.6g} mm → {result.distance_m * 1e3:.6g} mm"
            f"{sigma}; centre, tilt and wavelength kept")


__all__ = ["NONE_NEAR", "NO_GEOMETRY", "NO_RADIAL", "NoPeakNear", "distance_from_known_peak", "known_peak_summary",
           "peaks_near", "radial_peaks", "record_text", "reference_q", "with_record"]

"""How far the calibration lets a peak position of Fit Peaks in a Window be trusted.

The ± of a window fit are statistical. The geometry adds an error of its own that moves each ring differently (a
beam centre or a tilt slightly off): the calibration's line check measures it on the standard's own lines (the
largest |Δq/q| after integrating the calibration image with the geometry). A peak of the frame is not known better
than that; beyond the standard's lines, or on an arc or a sector, where an error of the beam centre does not cancel
as on a full ring, it can be worse.
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Optional, Sequence

from src.gimap.shared.methods_text import calibration_in_use

CALIBRATION_LINES = ("calibration: this geometry places the {lines} lines of its standard (q = {low}–{high} Å⁻¹) "
                     "within {largest} % of their q, so no q or d here is known better than that, and another peak "
                     "shape, fit window or sample position adds to it; a shift between frames with this geometry is "
                     "not limited by it")
CALIBRATION_LINES_PLAIN = ("calibration: this geometry places the {lines} lines of its standard within {largest} % "
                           "of their q, so no q or d here is known better than that, and another peak shape, fit "
                           "window or sample position adds to it; a shift between frames with this geometry is not "
                           "limited by it")
BEYOND_LINES = ("peaks above {high} Å⁻¹ lie beyond the standard's lines, where the calibration's error can be "
                "larger")
ON_AN_ARC = ("this curve is not a full ring: an error of the beam centre does not cancel on it as on the standard's "
             "rings, so the calibration's error can be larger")
SAMPLE_OFFSET = ("a sample 1 mm nearer to or farther from the detector than the standard was moves every q and d by up "
                 "to {per_mm} % (distance {distance} mm)")
"""|Δq/q| = cos²θ·cos 2θ·ΔD/D on a flat detector normal to the beam (Physics and Methods 7.14): at most ΔD/D."""
TEMPLATES = (CALIBRATION_LINES, CALIBRATION_LINES_PLAIN, BEYOND_LINES, ON_AN_ARC, SAMPLE_OFFSET)
"""What the dialog, the table's ``#`` lines and the record say about the calibration (``calibration_lines``)."""


def calibration_of(analysis: Any) -> dict:
    """The line check of the fitted calibration the frame's geometry still is (``calibration_in_use``): ``lines``,
    ``max_relative``, ``distance_mm`` and, for calibrations saved with it, ``q_min_A^-1`` and ``q_max_A^-1``; empty
    when the geometry is not a fitted calibration's, was changed after it, or has no line check."""
    geometry = getattr(analysis, "geometry", None)
    resolution = getattr(analysis, "resolution", None)
    profile = getattr(resolution, "profile", None) if resolution is not None else None
    if geometry is None or profile is None:
        return {}
    try:
        record = {"geometry": asdict(geometry), "instrument_profile": profile.to_dict()}
    except (TypeError, AttributeError):
        return {}
    found = calibration_in_use(record) or {}
    check = found.get("line_check") or {}
    if not check.get("lines") or check.get("max_relative") is None:
        return {}
    found = {key: check[key] for key in ("lines", "max_relative", "q_min_A^-1", "q_max_A^-1") if key in check}
    distance = getattr(geometry, "distance_m", None)
    if isinstance(distance, (int, float)) and math.isfinite(distance) and distance > 0:
        found["distance_mm"] = 1000.0 * float(distance)
    return found


def calibration_lines(calibration: dict, peaks_q: Sequence[float], full_ring: bool) -> list[tuple[str, dict]]:
    """(template, values) of what the calibration means for the significant peaks at ``peaks_q`` (Å⁻¹ along the
    curve's axis, signed on a box cut: |q| is compared, which along q_z or q∥ is at most the peak's |q|) of a curve that
    is a full ring or not; empty without a line check."""
    if not calibration:
        return []
    largest = f"{100 * float(calibration['max_relative']):.2g}"
    high = calibration.get("q_max_A^-1")
    if calibration.get("q_min_A^-1") is not None and high is not None:
        lines = [(CALIBRATION_LINES, {"lines": str(int(calibration["lines"])), "largest": largest,
                                      "low": f"{float(calibration['q_min_A^-1']):.3g}", "high": f"{float(high):.3g}"})]
    else:
        lines = [(CALIBRATION_LINES_PLAIN, {"lines": str(int(calibration["lines"])), "largest": largest})]
    if high is not None and any(abs(q) > 1.02 * float(high) for q in peaks_q if q == q):  # (2 %: a line's width)
        lines.append((BEYOND_LINES, {"high": f"{float(high):.3g}"}))
    if not full_ring:
        lines.append((ON_AN_ARC, {}))
    if calibration.get("distance_mm"):  # the sample need not sit where the standard did (a capillary, a stage)
        distance = float(calibration["distance_mm"])
        lines.append((SAMPLE_OFFSET, {"per_mm": f"{100.0 / distance:.2g}", "distance": f"{distance:.4g}"}))
    return lines


def calibration_record(calibration: dict, full_ring: bool) -> Optional[dict]:
    """The calibration's line check as a fit record keeps it (``None`` without one)."""
    if not calibration:
        return None
    return {**calibration, "curve_is_full_ring": bool(full_ring),
            "meaning": "the largest |dq/q| of the standard's lines with this geometry: no q or d of the fit is known "
                       "better than that (on a full ring within the lines' q range; more beyond it or on an arc)"}


__all__ = ["BEYOND_LINES", "CALIBRATION_LINES", "CALIBRATION_LINES_PLAIN", "ON_AN_ARC", "SAMPLE_OFFSET", "TEMPLATES",
           "calibration_lines", "calibration_of", "calibration_record"]

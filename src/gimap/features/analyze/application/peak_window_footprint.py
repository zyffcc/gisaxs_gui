"""The beam footprint in Fit Peaks in a Window: the kernel each peak is fitted convolved with, and its Scherrer size.

A sample lit over a length along the beam broadens every ring (``shared/crystallite_size.py``). With the beam height
and/or the sample length given, each peak is fitted as its own shape convolved with the footprint (and the
instrument's width), so that its FWHM is the crystallites' own. The fit is repeated with the footprint 10 % shorter
and longer: a size that moves by more than 5 % says by how much, and a peak whose own width the footprint hides (at the fit's
narrowest, below 2 σ, or halved by a 10 % longer footprint) gives a lower bound only.

The footprint broadens a peak along |q|, and the instrument's width is measured along |q| (on a calibrant's rings). A
cut of a q box along q_z or q∥ that runs more than ``ACROSS_MAX_DEG`` from |q| in the window takes neither off
(``across_angle``): how either projects onto the cut depends on whether the peak is a spot or the arc of a ring, which
one cut cannot tell.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional

import numpy as np

from src.gimap.shared.crystallite_size import Footprint, broadening_kernel, scherrer_size

from ..domain.peak_window import AS_WIDE, AT_EDGE, AT_NARROWEST, NOT_SIGNIFICANT, WindowFit, WindowPeak

NO_INCIDENCE = "the frame has no incidence angle αi"
NOT_GRAZING = "the frame is in transmission: the beam crosses the sample instead of lighting a length of it"
NO_GEOMETRY = "the frame has no sample–detector distance or wavelength"
FOOTPRINT_NOT_REMOVED = "the footprint is not removed: {why}"
ALONG_QY = "a cut along qy, which the footprint along the beam hardly broadens"
TOO_WIDE = ("the peaks are narrower than {length} mm lit would make them (χ²ᵣ {with_it} with it, {without} without): "
            "check Beam height and Sample length")
WORSE_BY = 2.0
"""A footprint that pins a peak at its narrowest and gives a χ²ᵣ above this × the fit without it + 2 is longer than
the data allow, and is not removed (a misfit of the halo raises both χ²ᵣ alike; a slightly wrong shape of the
footprint raises it without pinning a peak) …"""
MUCH_WORSE_BY = 5.0
"""… and so is one whose χ²ᵣ is above this × the fit without it + 5, pinned or not (the peak's shape then bends to
narrow the model, and its width means nothing)."""
FOOTPRINT_HIDES = "a lower bound: the footprint's width hides the peak's own"
FOOTPRINT_RANGE = "{low}–{high} nm for the footprint ±10 %"
NO_INSTRUMENT = "a lower bound: the instrument's width is not given"
FEW_POINTS = "a lower bound: the peak spans few points"
NOT_SIGNIFICANT_SIZE = "no size: the peak is not significant, so its width is not determined"
AS_WIDE_SIZE = "no size: the width ended at its limit (half the window), so it is not determined"
AT_EDGE_SIZE = "no size: the centre stopped at an edge of the window"
"""A peak whose width the fit does not determine has no size, and no verdict of a halo either."""
SENSITIVITY = 0.1
"""The footprint is also taken this much shorter and longer."""
SHOWN_ABOVE = 0.05
"""… and the sizes are given as a range when one of them moves by more than this."""
HIDDEN_BELOW = 0.5
"""A peak whose own width falls below this share of it when the footprint is 10 % longer is hidden by the footprint."""
ACROSS_MAX_DEG = 15.0
"""A cut along q_z or q∥ within this angle of |q| everywhere in its window is taken as along |q| (cos and 1/cos of it
differ from 1 by under 4 %)."""
ACROSS_Q = ("the cut runs up to {angle}° from |q| in this window; the footprint broadens peaks along |q| and the "
            "instrument's width is measured along |q|: neither is removed (q box I(q) is along |q|)")
ACROSS_SIZE = ("not given: the cut runs across |q| (2πK/FWHM = {value} nm along it is a coherence length only if "
               "the peak is a spot, not the arc of a ring)")
SLOPE_SHARE = 0.2
"""The arc of a ring sloping across a q box by this share of a peak's FWHM or more along the cut: ``SLOPE``."""
SLOPE = ("too small if the peak is the arc of a ring: its slope across the box spreads it over {spread} Å⁻¹ along "
         "{axis}, {percent} % of the FWHM (narrow the box in {other})")
TEMPLATES = (FOOTPRINT_NOT_REMOVED, FOOTPRINT_RANGE, TOO_WIDE, ACROSS_Q, ACROSS_SIZE, SLOPE)


def across_angle(curve, window) -> Optional[float]:
    """The largest angle (°) between a q-box cut along q_z or q∥ and |q| in ``window``: the box's widest reach across
    the cut against the nearest the window comes to 0 along it (90: the window reaches 0); ``None`` for a curve along
    |q| or q_y."""
    axis, box = getattr(curve, "axis", ""), getattr(curve, "box", None)
    if axis not in ("qz", "qpar") or not box:
        return None
    other = box["q_parallel"] if axis == "qz" else box["qz"]
    reach = max(abs(float(other[0])), abs(float(other[1])))
    low, high = sorted(float(value) for value in window)
    nearest = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
    return 90.0 if nearest <= 0.0 else math.degrees(math.atan2(reach, nearest))


def ring_slope(curve, centre: float) -> Optional[float]:
    """How far the arc of a ring through a peak at ``centre`` (Å⁻¹ along a q-box cut) moves along the cut across the
    box: |√(q² − a²) − √(q² − b²)|, with a and b the nearest and farthest the box reaches across the cut and q the
    ring through the peak at the box's middle (Physics and Methods 7.14); ``None`` off a q-box cut."""
    axis, box = getattr(curve, "axis", ""), getattr(curve, "box", None)
    if axis not in ("qz", "qpar") or not box or not math.isfinite(centre):
        return None
    low, high = sorted(float(value) for value in (box["q_parallel"] if axis == "qz" else box["qz"]))
    near = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
    far = max(abs(low), abs(high))
    radius = centre * centre + (0.5 * (near + far)) ** 2
    return abs(math.sqrt(max(radius - near * near, 0.0)) - math.sqrt(max(radius - far * far, 0.0)))


def footprint_fits(fit: WindowFit, plain: WindowFit) -> bool:
    """Whether the fit with the footprint describes the data about as well as the fit without it (it cannot be
    better by much: a footprint longer than the sample's lit length makes the model peaks wider than the data's)."""
    if not plain.ok:
        return True
    pinned = any(AT_NARROWEST in peak.note for peak in fit.peaks)
    limit = WORSE_BY * plain.chi2_red + 2.0 if pinned else MUCH_WORSE_BY * plain.chi2_red + 5.0
    return fit.chi2_red <= limit


def footprint_kernel(curve, setup, factor: float = 1.0) -> tuple[Optional[Callable[[float], tuple]], str]:
    """``(kernel_at, why_not)``: the kernel of ``setup``'s footprint (× ``factor``) and instrument width at a q of
    ``curve``, or ``None`` and why (no footprint given: ``""``)."""
    footprint: Footprint = setup.footprint
    if not footprint.given:
        return None, ""
    if not getattr(curve, "grazing", True):  # (a transmission frame may still carry its profile's αi)
        return None, NOT_GRAZING
    if getattr(curve, "lateral", False):
        return None, ALONG_QY
    angle = across_angle(curve, setup.window)
    if angle is not None and angle > ACROSS_MAX_DEG:
        return None, ACROSS_Q.format(angle=f"{angle:.0f}")
    wavelength, distance = float(curve.wavelength), float(curve.distance_mm)
    if not (math.isfinite(wavelength) and wavelength > 0 and math.isfinite(distance) and distance > 0):
        return None, NO_GEOMETRY
    alpha = float(curve.incidence_deg)
    if not (math.isfinite(alpha) and alpha > 0):
        return None, NO_INCIDENCE
    q = np.asarray(curve.q, dtype=float)
    q = q[np.isfinite(q)]
    spacing = 0.25 * float(np.median(np.abs(np.diff(np.sort(q))))) if q.size > 2 else None
    scaled = footprint.scaled(factor)

    def kernel_at(center: float) -> tuple:
        return broadening_kernel(center, wavelength=wavelength, distance_mm=distance, alpha_deg=alpha,
                                 footprint=scaled, instrument_fwhm=setup.instrument_fwhm, spacing=spacing)

    return kernel_at, ""


def footprint_record(curve, setup, why: str) -> dict[str, Any]:
    """What the footprint was, as the record writes it (empty when none is given)."""
    if not setup.footprint.given:
        return {}
    record: dict[str, Any] = {**setup.footprint.record(), "removed": not why, "why_not": why or None}
    if not why:
        record.update({"incidence_deg": float(curve.incidence_deg), "distance_mm": float(curve.distance_mm),
                       "wavelength_A": float(curve.wavelength),
                       "lit_length_fwhm_mm": setup.footprint.fwhm_mm(float(curve.incidence_deg)),
                       "method": "each peak fitted as its shape convolved with the footprint"
                                 + (" and the instrument's Gaussian width" if setup.instrument_fwhm > 0 else ""),
                       "sensitivity": f"refitted with the footprint {SENSITIVITY:.0%} shorter and longer"})
    return record


def _size_nm(peak: Optional[WindowPeak], setup, convolved: str, step: float, lateral: bool = False):
    if peak is None or peak.unresolved_with or not math.isfinite(peak.fwhm):
        return None
    return scherrer_size(peak.center, peak.fwhm, peak.fwhm_err, shape_factor=setup.shape_factor,
                         instrumental_fwhm=setup.instrument_fwhm, bin_width=step, convolved=convolved, lateral=lateral)


def peak_size(k: int, fit: WindowFit, setup, step: float, convolved: str,
              variants: Mapping[float, WindowFit], lateral: bool = False) -> dict[str, Any]:
    """Peak ``k``'s Scherrer size: ``size_nm``, ``size_err_nm``, ``lower`` (a lower bound), ``note`` and, with a
    footprint, ``range_nm`` (the sizes for the footprint ±10 %). ``lateral``: an in-plane GISAXS cut."""
    peak = fit.peaks[k]
    if peak.unresolved_with:
        return {"size_nm": None, "size_err_nm": None, "lower": False, "range_nm": None,
                "note": "no size: the peak is not resolved from its neighbour"}
    for flag, note in ((NOT_SIGNIFICANT, NOT_SIGNIFICANT_SIZE), (AT_EDGE, AT_EDGE_SIZE), (AS_WIDE, AS_WIDE_SIZE)):
        if flag in peak.note:
            return {"size_nm": None, "size_err_nm": None, "lower": False, "range_nm": None, "note": note}
    size = _size_nm(peak, setup, convolved, step, lateral)
    if size.size is None:
        return {"size_nm": None, "size_err_nm": None, "lower": False, "range_nm": None, "note": size.reason}
    size_nm = size.size / 10.0
    error = None if size.size_err is None else size.size_err / 10.0
    note = (NO_INSTRUMENT if setup.instrument_fwhm <= 0 else FEW_POINTS if size.lower_bound else "")
    result = {"size_nm": size_nm, "size_err_nm": error, "lower": size.lower_bound, "range_nm": None, "note": note}
    if not convolved:
        return result
    others = {factor: (variant.peaks[k] if variant.ok and k < len(variant.peaks) else None)
              for factor, variant in variants.items()}
    shorter, longer = others.get(1.0 - SENSITIVITY), others.get(1.0 + SENSITIVITY)
    hidden = (AT_NARROWEST in peak.note or (math.isfinite(peak.fwhm_err) and peak.fwhm < 2.0 * peak.fwhm_err)
              or longer is None or AT_NARROWEST in longer.note or longer.fwhm < HIDDEN_BELOW * peak.fwhm)
    if hidden:  # the width left is noise: L from the widest the peak's own width can be
        widest = peak.fwhm + 2.0 * (peak.fwhm_err if math.isfinite(peak.fwhm_err) else 0.0)
        if shorter is not None and math.isfinite(shorter.fwhm):
            widest = max(widest, shorter.fwhm)
        return {"size_nm": 2.0 * math.pi * setup.shape_factor / widest / 10.0, "size_err_nm": None, "lower": True,
                "range_nm": None, "note": FOOTPRINT_HIDES}
    sizes = [_size_nm(other, setup, convolved, step) for other in (shorter, longer)]
    values = [entry.size / 10.0 for entry in sizes if entry is not None and entry.size is not None]
    if len(values) == 2:
        low, high = min(values + [size_nm]), max(values + [size_nm])
        result["range_nm"] = (low, high)
        if max(abs(value - size_nm) for value in values) > SHOWN_ABOVE * size_nm:
            spread = FOOTPRINT_RANGE.format(low=f"{low:.3g}", high=f"{high:.3g}")
            result["note"] = "; ".join(part for part in (note, spread) if part)
    return result


__all__ = ["ACROSS_MAX_DEG", "ACROSS_Q", "ACROSS_SIZE", "FOOTPRINT_HIDES", "SLOPE", "SLOPE_SHARE", "across_angle",
           "ring_slope",
           "FOOTPRINT_NOT_REMOVED", "FOOTPRINT_RANGE", "NO_GEOMETRY", "NO_INCIDENCE", "SENSITIVITY",
           "TEMPLATES", "TOO_WIDE", "footprint_fits", "footprint_kernel", "footprint_record", "peak_size"]

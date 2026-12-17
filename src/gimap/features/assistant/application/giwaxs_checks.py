"""Points to check of a GIWAXS run that its defaults can make wrong without a sign in the numbers themselves.

* ``film absorption`` — with no film absorption entered, the intensities are used as measured: f is then its
  thin-film limit. A thick, absorbing film weakens the rays that leave it at small exit angles (in the sample plane)
  more than those near the surface normal; f in that limit is computed from the pixels with αf ≥ αi
  (``Reduction.thick_film_profile``). The two differing by more than max(2σ_f, 0.05) over the same |χ| bins is a
  point to check, for a ring whose f is a physical one (−0.5 to 1).
* ``refraction`` — with no critical angle given, q_z is kinematic. At an αi below twice the largest critical angle
  common at the wavelength (0.25° per Å) refraction can make q_z too large; the size for that critical angle at the
  lowest peak is a point to check, which qualifies the results (they stand without an answer).
* ``saturation`` — saturated pixels that are not isolated in a peak; ``peak edge`` — a detector gap, the beamstop or
  a mask edge across peaks. Where no full-scale value is known, the saturation is not checked (a decision says so).

Each returns the sentence of the point (``None``: nothing to check); the sentences are templates the Results tab
translates (``guided_words.SENTENCES``).
"""

from __future__ import annotations

import math
from typing import Optional

from src.gimap.shared.numbers import format_number

ABSORPTION_ITEM = "film absorption"
ABSORPTION_MIN = 0.05
"""|f_thin − f_thick| at or below max(2σ_f, this) is within what the report states anyway."""
ABSORPTION_WHY = ("At q = {q} Å⁻¹ the orientation factor f (1 along the surface normal, 0 random, −0.5 in the plane) "
                  "is {thin} with the intensities as measured (thin-film limit) and {thick} for a film much thicker than "
                  "its attenuation length × sin αi (thick-film limit); no film absorption correction is set.")
ABSORPTION_HINT = ("Enter the film thickness and attenuation length (or δ and β) under Analyze ▸ Intensity corrections "
                   "(GIWAXS) ▸ Absorption in the film and run again, or report f as this range. Thin organic films lie "
                   "near the thin-film limit; thick films and films of heavy elements approach the thick-film limit.")

REFRACTION_ITEM = "refraction"
REFRACTION_OPTION = "critical_angle_deg"
CRITICAL_DEG_PER_A = (0.10, 0.25)
"""Critical angles of common films per Å of wavelength (αc ∝ λ): organic films to lead-halide perovskites."""
REFRACTION_DEG_PER_A = 2 * CRITICAL_DEG_PER_A[1]
"""αi below twice the largest common critical angle is near enough it to check."""
REFRACTION_WHY = ("q_z is not corrected for refraction: for a film critical angle up to {critical}° (common at this "
                  "wavelength) q_z can be too large by up to {shift} Å⁻¹ at αi = {angle}°, about {percent} % of q for "
                  "the lowest peak (q = {q} Å⁻¹) if it lies along the surface normal; in-plane peaks barely move.")
REFRACTION_WHY_NO_PEAK = ("q_z is not corrected for refraction: for a film critical angle up to {critical}° (common at "
                          "this wavelength) q_z can be too large by up to {shift} Å⁻¹ at αi = {angle}°; in-plane peaks "
                          "barely move.")
REFRACTION_HINT = ("Give the film's critical angle αc in degrees to correct q_z (typically {low}–{high}° at this "
                   "wavelength, from organic films to lead-halide perovskites; from the film's density in tables such "
                   "as CXRO, or from the Yoneda band); in Analyze it is under Corrections ▸ Refraction in the film, "
                   "αc.")


SATURATION_ITEM = "saturation"
SATURATION_WHY = ("{n} saturated pixels (raw value {level} or more) lie in the peak at q = {q} Å⁻¹: its height and "
                  "area are too small, and its orientation looks more isotropic than it is.")
SATURATION_HINT = ("Use a frame with a shorter exposure or an attenuated beam for this peak, or leave its area and f "
                   "out. Pixels above a raw value can be excluded under Analyze ▸ Corrections ▸ Valid raw intensity.")


def absorption_check(ring) -> Optional[str]:
    """The point to check of a ring whose f depends on the film absorption more than the report's ± say (a ring with
    an f outside −0.5 to 1 has its own point: the measured χ range does not determine it)."""
    thin, sigma, thick = ring.herman, ring.herman_err, getattr(ring, "herman_thick_film", None)
    if thin is None or thick is None or not all(-0.5 - ABSORPTION_MIN <= value <= 1.0 + ABSORPTION_MIN
                                                for value in (thin, thick)):
        return None
    if abs(thin - thick) <= max(2.0 * float(sigma or 0.0), ABSORPTION_MIN):
        return None
    low, high = ring.q_window
    shown = format_number(thin, sigma)
    value = shown.split(" ")[0]
    decimals = len(value.split(".")[1]) if "." in value else 2  # the limit to the digits of f
    return ABSORPTION_WHY.format(q=f"{0.5 * (low + high):.4g}", thin=_signed(shown), thick=_signed(f"{thick:.{decimals}f}"))


def refraction_hint(geometry: Optional[dict]) -> str:
    """What to give, with the critical angles common at the run's wavelength."""
    try:
        wavelength = float((geometry or {}).get("wavelength_A"))
    except (TypeError, ValueError):
        wavelength = 1.0
    low, high = (value * wavelength for value in CRITICAL_DEG_PER_A)
    return REFRACTION_HINT.format(low=f"{low:.2g}", high=f"{high:.2g}")


def refraction_shift(wavelength: float, incidence: float, critical: float, q_z: Optional[float] = None) -> float:
    """The kinematic overestimate of q_z (Å⁻¹) for a film of critical angle ``critical`` (degrees): the incident and
    exit parts k(sin α − √(sin²α − sin²αc)), each k·sin α below αc. The exit part at the αf of ``q_z`` (an exit of at
    least αc), or its largest value k·sin αc without one."""
    k = 2.0 * math.pi / wavelength
    sin_c = math.sin(math.radians(critical))

    def part(sine: float) -> float:
        return sine - math.sqrt(max(0.0, sine * sine - sin_c * sin_c))

    sin_in = math.sin(math.radians(incidence))
    sin_exit = sin_c if q_z is None else max(sin_c, q_z / k - sin_in)
    return k * (part(sin_in) + part(sin_exit))


def refraction_check(geometry: Optional[dict], lowest_q: Optional[float]) -> Optional[str]:
    """The point to check of a run without a critical angle at an αi where refraction can matter."""
    geometry = geometry or {}
    if geometry.get("critical_angle_deg"):
        return None
    wavelength, incidence = geometry.get("wavelength_A"), geometry.get("incidence_deg")
    try:
        wavelength, incidence = float(wavelength), float(incidence)
    except (TypeError, ValueError):
        return None
    if not wavelength > 0 or not 0 < incidence < REFRACTION_DEG_PER_A * wavelength:
        return None
    critical = CRITICAL_DEG_PER_A[1] * wavelength
    values = {"angle": f"{incidence:g}", "critical": f"{critical:.2g}"}
    if not lowest_q or lowest_q <= 0:
        return REFRACTION_WHY_NO_PEAK.format(**values, shift=f"{refraction_shift(wavelength, incidence, critical):.2g}")
    shift = refraction_shift(wavelength, incidence, critical, lowest_q)
    return REFRACTION_WHY.format(**values, shift=f"{shift:.2g}", percent=f"{100.0 * shift / lowest_q:.2g}",
                                 q=f"{lowest_q:.4g}")


def saturation_check(row: dict) -> Optional[str]:
    """The point to check of a peak with saturated pixels (a ``peak_pixel_checks`` record)."""
    count, level = int(row.get("saturated_pixels") or 0), row.get("saturation_level")
    if count <= 0 or level is None:
        return None
    return SATURATION_WHY.format(n=count, q=f"{float(row['q']):.4g}", level=f"{float(level):.6g}")


LOW_COVERAGE_NOTE = ("the detector covers only {percent} % of its ring (|χ| 0–90°): area, width and orientation are "
                     "less certain")

PEAK_EDGE_ITEM = "peak edge"
PEAK_EDGE_WHY = ("A detector gap, the beamstop or a mask edge crosses the peak at q = {q} Å⁻¹: its position, width "
                 "and area in I(q) are partly those of the edge.")
PEAK_EDGE_HINT = ("Look at the ring in the image (Analyze ▸ Cuts): move a mask edge off it, or measure with the "
                  "detector moved so that the ring falls on whole modules; otherwise leave this peak's width, size "
                  "and area out.")


def peak_edge_checks(rows) -> list[str]:
    """The points to check of peaks crossed by a gap, beamstop or mask edge (``peak_pixel_checks`` records)."""
    return [PEAK_EDGE_WHY.format(q=f"{float(row['q']):.4g}") for row in rows or () if row.get("gap_edge")]


def saturation_decision(rows) -> Optional[dict]:
    """The decision of a run whose frame has no known full-scale value: its saturation was not checked."""
    rows = list(rows or ())
    if not rows or any(row.get("saturation_level") is not None for row in rows):
        return None
    return {"what": "saturation", "decision": "not checked",
            "why": "the frame has no known full-scale value (a floating-point or processed frame, or a sum of frames); "
                   "enter the largest valid raw intensity under Analyze ▸ Corrections ▸ Valid raw intensity to check "
                   "the peaks for saturated pixels"}


CALIBRATION_REFERENCE_NOTE = ("calibration reference: the detector distance was set so that this peak lies at its "
                              "known spacing, so its q and d are not measurements")


def peak_notes(row: dict) -> list[tuple[str, dict]]:
    """The notes of a peak row (templates and their values): the peak the distance was set from, a ring the detector
    covers over little of |χ| (an edge across a peak is a point to check, ``peak_edge_checks``)."""
    notes = [(CALIBRATION_REFERENCE_NOTE, {})] if row.get("calibration_reference") else []
    if row.get("low_ring_coverage"):
        notes.append((LOW_COVERAGE_NOTE, {"percent": f"{100.0 * float(row.get('ring_coverage') or 0.0):.0f}"}))
    return notes


def _signed(text: str) -> str:
    return text.replace("-", "−")


__all__ = [
    "ABSORPTION_HINT", "ABSORPTION_ITEM", "ABSORPTION_WHY", "REFRACTION_HINT", "REFRACTION_ITEM", "REFRACTION_OPTION",
    "REFRACTION_WHY", "REFRACTION_WHY_NO_PEAK", "SATURATION_HINT", "SATURATION_ITEM", "SATURATION_WHY",
    "refraction_hint", "refraction_shift",
    "CALIBRATION_REFERENCE_NOTE", "LOW_COVERAGE_NOTE", "PEAK_EDGE_HINT", "PEAK_EDGE_ITEM", "PEAK_EDGE_WHY", "absorption_check",
    "peak_edge_checks", "peak_notes", "refraction_check", "saturation_check", "saturation_decision",
]

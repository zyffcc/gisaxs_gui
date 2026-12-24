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
from src.gimap.shared.refraction_notes import (  # noqa: F401 - the rule Fit Peaks in a Window shares
    CRITICAL_DEFAULT,
    CRITICAL_DEG_PER_A,
    REFRACTION_DEG_PER_A,
    assumed_critical,
    common_critical_range,
    refraction_matters,
    refraction_shift,
)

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
REFRACTION_WHY = ("q_z is not corrected for refraction: for a film critical angle up to {critical}° (common at this "
                  "wavelength) q_z can be too large by up to {shift} Å⁻¹ at αi = {angle}°, about {percent} % of q for "
                  "the lowest peak (q = {q} Å⁻¹) if it lies along the surface normal; in-plane peaks barely move.")
REFRACTION_WHY_NO_PEAK = ("q_z is not corrected for refraction: for a film critical angle up to {critical}° (common at "
                          "this wavelength) q_z can be too large by up to {shift} Å⁻¹ at αi = {angle}°; in-plane peaks "
                          "barely move.")
REFRACTION_WHY_KEPT = REFRACTION_WHY + (" This rests on the αi kept as entered: the frame gives αi = {measured}°, "
                                        "where the shift is up to {measured_shift} Å⁻¹. Settle αi first.")
REFRACTION_WHY_NO_PEAK_KEPT = REFRACTION_WHY_NO_PEAK + (" This rests on the αi kept as entered: the frame gives "
                                                        "αi = {measured}°, where the shift is up to {measured_shift} "
                                                        "Å⁻¹. Settle αi first.")
"""The refraction point when αi was kept against the frame's estimate (Keep entered αi): correcting q_z at an αi the
frame contradicts can make the indexing worse, not better."""
REFRACTION_HINT = ("Give the film's critical angle αc in degrees to correct q_z (typically {low}–{high}° at this "
                   "wavelength, from organic films to lead-halide perovskites): in Analyze under Mask & corrections ▸ "
                   "Corrections ▸ Refraction in the film, αc, where From composition… computes it from the film's "
                   "formula and density or from a phase in Phases. A crystal's density gives the αc of a dense film; "
                   "one with pores or ligands has a smaller αc. A GISAXS frame of the same film at a measured αi gives "
                   "it from the Yoneda band.")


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
    low, high = common_critical_range(wavelength)
    return REFRACTION_HINT.format(low=f"{low:.2g}", high=f"{high:.2g}")


CRITICAL_DEFAULT_WHY = ("q_z is calculated inside a film of αc = {critical}°, the starting value of the field, ticked "
                        "but not entered: it belongs to no film, and the out-of-plane d and a layer period rest on it.")


def default_critical_check(geometry: Optional[dict]) -> Optional[str]:
    """The point to check of a run whose αc is the field's starting value (``CRITICAL_DEFAULT``)."""
    geometry = geometry or {}
    if geometry.get("critical_angle_source") != CRITICAL_DEFAULT or not geometry.get("critical_angle_deg"):
        return None
    return CRITICAL_DEFAULT_WHY.format(critical=f"{float(geometry['critical_angle_deg']):g}")


BELOW_CRITICAL_ITEM = "incidence below αc"
BELOW_CRITICAL_WHY = ("αi = {angle}° is below the film's critical angle αc = {critical}°: the beam enters the film "
                      "only as an evanescent wave whose intensity falls to 1/e within about {depth} nm, and q_z inside "
                      "the film keeps only the exit term. Rings of the whole film at this αi point to an αi that is "
                      "off.")
BELOW_CRITICAL_MEASURED = ("αi = {angle}° is below the film's critical angle αc = {critical}°: the beam enters the "
                           "film only as an evanescent wave whose intensity falls to 1/e within about {depth} nm, and "
                           "q_z inside the film keeps only the exit term. The frame gives αi = {measured}°, above αc, "
                           "where the beam passes through the film.")
BELOW_CRITICAL_HINT = ("Check αi against the logbook and the frame's estimate (Review αi). If αi is right, the film's "
                       "rings come from its surface layer; if not, set the right αi and run again before quoting the "
                       "out-of-plane d.")


def below_critical_check(geometry: Optional[dict], measurement: Optional[dict] = None) -> Optional[str]:
    """The point to check of a run whose αi lies below the film's critical angle given (``refracted_qz`` drops the
    incident term there); with the frame's own estimate of αi when that lies above αc."""
    geometry = geometry or {}
    try:
        incidence, critical = float(geometry.get("incidence_deg")), float(geometry.get("critical_angle_deg"))
    except (TypeError, ValueError):
        return None
    if not (0.0 < incidence < critical < 90.0):
        return None
    try:
        wavelength = float(geometry.get("wavelength_A"))
    except (TypeError, ValueError):
        wavelength = math.nan
    if not (math.isfinite(wavelength) and wavelength > 0):
        return None
    # The 1/e depth of the evanescent intensity, λ / (4π √(αc² − αi²)) (Physics and Methods 2.6).
    depth = 0.1 * wavelength / (4.0 * math.pi * math.sqrt(math.radians(critical) ** 2 - math.radians(incidence) ** 2))
    values = {"angle": f"{incidence:g}", "critical": f"{critical:.3g}", "depth": f"{depth:.2g}"}
    measured, error = (measurement or {}).get("deg"), (measurement or {}).get("error_deg")
    if _number(measured) and _number(error) and error > 0 and measured - 3 * error > critical:
        return BELOW_CRITICAL_MEASURED.format(**values, measured=format_number(measured, error))
    return BELOW_CRITICAL_WHY.format(**values)


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _kept_against(measurement: Optional[dict], incidence: float) -> Optional[tuple[float, float]]:
    """The frame's estimate of αi (value, error) when αi was kept as entered against it (more than 3σ apart)."""
    record = measurement or {}
    value, error = record.get("deg"), record.get("error_deg")
    if record.get("decision") != "user_override" or not _number(value) or not _number(error) or error <= 0 \
            or abs(value - incidence) <= 3 * error:
        return None
    return float(value), float(error)


def refraction_check(geometry: Optional[dict], lowest_q: Optional[float],
                     measurement: Optional[dict] = None) -> Optional[str]:
    """The point to check of a run without a critical angle at an αi where refraction can matter; when αi was kept
    as entered against the frame's estimate (``measurement``), the shift at that estimate too."""
    geometry = geometry or {}
    wavelength, incidence = geometry.get("wavelength_A"), geometry.get("incidence_deg")
    if not refraction_matters(wavelength, incidence, geometry.get("critical_angle_deg")):
        return None
    wavelength, incidence = float(wavelength), float(incidence)
    critical = assumed_critical(wavelength)
    values = {"angle": f"{incidence:g}", "critical": f"{critical:.2g}"}
    q = lowest_q if lowest_q and lowest_q > 0 else None
    kept = _kept_against(measurement, incidence)
    if kept is not None:
        values.update(measured=format_number(*kept),
                      measured_shift=f"{refraction_shift(wavelength, kept[0], critical, q):.2g}")
    if q is None:
        template = REFRACTION_WHY_NO_PEAK_KEPT if kept else REFRACTION_WHY_NO_PEAK
        return template.format(**values, shift=f"{refraction_shift(wavelength, incidence, critical):.2g}")
    shift = refraction_shift(wavelength, incidence, critical, q)
    return (REFRACTION_WHY_KEPT if kept else REFRACTION_WHY).format(
        **values, shift=f"{shift:.2g}", percent=f"{100.0 * shift / q:.2g}", q=f"{q:.4g}")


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
            "why": "no saturation level is known: the frame's highest value is no counter's full scale (2ⁿ − 1), or "
                   "it is a floating-point frame or a sum, and no valid raw range is set; a detector can lose counts "
                   "below its full scale at high count rates. Enter the largest valid raw intensity under Analyze ▸ "
                   "Corrections ▸ Valid raw intensity to check the peaks for saturated pixels"}


CALIBRATION_REFERENCE_NOTE = ("calibration reference: the detector distance was set so that this peak lies at its "
                              "known spacing, so its q and d are not measurements")


SECTOR_NOTES = {
    ("in_plane",): ("seen only on the in-plane sector curve: in the full-ring I(q) it is diluted or lies under a "
                    "broader peak, so its q, FWHM and size are from that sector"),
    ("out_of_plane",): ("seen only on the out-of-plane sector curve: in the full-ring I(q) it is diluted or lies under "
                        "a broader peak, so its q, FWHM and size are from that sector"),
    ("in_plane", "out_of_plane"): ("seen on both sector curves, most clearly in-plane, but not resolved in the "
                                   "full-ring I(q), where it is diluted or lies under a broader peak: its q, FWHM and "
                                   "size are from the in-plane sector"),
    ("out_of_plane", "in_plane"): ("seen on both sector curves, most clearly out-of-plane, but not resolved in the "
                                   "full-ring I(q), where it is diluted or lies under a broader peak: its q, FWHM and "
                                   "size are from the out-of-plane sector"),
}
"""The note of a peak seen only on the sector curves (``shared/sector_peaks``), keyed by the curves it was seen on,
the one its values are from first."""


def peak_notes(row: dict) -> list[tuple[str, dict]]:
    """The notes of a peak row (templates and their values): a peak seen only on a sector curve, the peak the distance
    was set from, a ring the detector covers over little of |χ| (an edge across a peak is a point to check,
    ``peak_edge_checks``)."""
    sector = SECTOR_NOTES.get(tuple(row.get("seen_in") or ()))
    notes = [(sector, {})] if sector else []
    if row.get("calibration_reference"):
        notes.append((CALIBRATION_REFERENCE_NOTE, {}))
    if row.get("low_ring_coverage"):
        notes.append((LOW_COVERAGE_NOTE, {"percent": f"{100.0 * float(row.get('ring_coverage') or 0.0):.0f}"}))
    return notes


def _signed(text: str) -> str:
    return text.replace("-", "−")


__all__ = [
    "ABSORPTION_HINT", "ABSORPTION_ITEM", "ABSORPTION_WHY", "REFRACTION_HINT", "REFRACTION_ITEM", "REFRACTION_OPTION",
    "REFRACTION_WHY", "REFRACTION_WHY_NO_PEAK", "SATURATION_HINT", "SATURATION_ITEM", "SATURATION_WHY",
    "refraction_hint", "refraction_shift", "CRITICAL_DEFAULT_WHY", "default_critical_check",
    "CALIBRATION_REFERENCE_NOTE", "LOW_COVERAGE_NOTE", "PEAK_EDGE_HINT", "PEAK_EDGE_ITEM", "PEAK_EDGE_WHY", "absorption_check",
    "SECTOR_NOTES",
    "peak_edge_checks", "peak_notes", "refraction_check", "saturation_check", "saturation_decision",
]

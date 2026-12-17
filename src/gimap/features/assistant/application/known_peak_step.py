"""``--known-peak``: the sample–detector distance from one GIWAXS peak whose spacing is known, as Analyze ▸ Geometry ▸
Distance from a known peak sets it (the method: ``analyze/domain/known_peak.py``).

The peaks of the radial I(q) within ±15 % of q = 2π/d are the candidates. A run cannot look at the peaks, so it counts
only those that move the distance by no more than a real distance error explains: 10 % for a nominal distance, 3 % when
the distance came from a calibration (a sample a few mm off the calibrant's position moves it by about 1–2 %); a larger
change more likely answers another reflection or d in the wrong unit. ``known_peak_max_change`` (percent) raises that
limit when the person has checked the peak. Exactly one such peak sets the distance; candidates set aside are named in
the decision and as a point to check (the detector may have moved further than the limit). With two or more such
peaks, none, or a frame that is not analysed as GIWAXS the distance stays as it was and the run says so, each
candidate with the distance it would give (a point that asks for something). The step comes after the geometry and
the frames are chosen and before the incidence and roll are measured from the frame, so those are measured with the
new distance. A peak mostly out of the sample plane without a critical angle is a point to check: the distance is set
but carries refraction.
"""

from __future__ import annotations

import math

from src.gimap.shared.numbers import format_number

KNOWN_PEAK_ITEM = "known peak"
"""The spacing was given but not used: the results are those of the distance before."""
DISTANCE_CHECK_ITEM = "distance from known peak"
"""The distance was set from the known peak; a point to check of the results (``RESULT_CHECKS``)."""

NOT_GIWAXS = ("A known spacing (--known-peak) sets the distance from a peak of the radial I(q) of a GIWAXS frame; this "
              "frame is analysed as {technique}, so the distance was not changed.")
NOT_GIWAXS_HINT = "Leave --known-peak out for this frame, or force GIWAXS with --technique giwaxs if it is one."
NOT_USED = "{reason} The distance was not changed."
NOT_USED_HINT = "Check the spacing and its unit (Å), the wavelength and the beam centre."
SEVERAL = ("{count} peaks of I(q) lie within ±15 % of q = {q} Å⁻¹ (d = {d} Å) and would each move the distance by at "
           "most {limit} %: {peaks}. A run cannot tell which one is the reflection, so the distance was not changed.")
PEAK_GIVES = "{q} Å⁻¹ → {distance} mm ({percent} %)"
SEVERAL_HINT = ("Choose the peak in Analyze ▸ Geometry ▸ Distance from a known peak, or give the spacing of a "
                "reflection with no other peak nearby.")
NO_PEAK = "No peak of I(q) near the known spacing gave a distance."
OTHERS = ("; set aside: {peaks}, also within ±15 % but more than {limit} % from the distance before ({what})")
SET_ASIDE = ("The distance was set from the peak at {measured} Å⁻¹; {peaks} also lie within ±15 % of the known q but "
             "would move the distance by more than {limit} %. If the detector moved further than that since the "
             "calibration, one of them may be the reflection.")
SET_ASIDE_HINT = ("Check the peak in Analyze ▸ Geometry ▸ Distance from a known peak, or run again with "
                  "--known-peak-max-change to let a larger change count.")
NOT_APPLIED = "The distance from the known peak ({distance} mm) could not be applied: {reason}"

DECISION = "{distance} mm from the known peak (was {previous} mm)"
WHY = ("the peak at q = {measured} Å⁻¹ was set to the known d = {d} Å (q = {q} Å⁻¹){sigma}; beam centre, tilt and "
       "wavelength kept. This peak is now the calibration reference, not a measurement")
SIGMA = "; ± {sigma} mm from the peak position alone"
MAX_CHANGE_GIVEN = "; a change of up to {limit} % allowed (--known-peak-max-change)"

NOMINAL_CHANGE = 0.10
"""Largest relative change a run applies to a distance that did not come from a calibration (a nominal motor reading
is seldom further off; ``analyze/domain/known_peak.LARGE_CHANGE``)."""
CALIBRATED_CHANGE = 0.03
"""Largest relative change a run applies to a distance from a calibration (standard image or calibration file): the
sample stands a few mm off the calibrant's position at most, about 1–2 % of a GIWAXS distance."""
TOO_FAR = ("The peak at q = {measured} Å⁻¹ nearest to the known d = {d} Å would move the distance by {percent} % "
           "({previous} → {distance} mm), more than {limit} % ({what}): the peak may be another reflection, or d not in "
           "Å. The distance was not changed.")
WHAT_CALIBRATED = "the distance is calibrated, and a sample stands at most a few mm off the calibrant's position"
WHAT_NOMINAL = "a nominal distance is seldom further off"
WHAT_GIVEN = "--known-peak-max-change"
TOO_FAR_HINT = ("If this peak is the reflection, run again with --known-peak-max-change {needed}, or set the distance in "
                "Analyze ▸ Geometry ▸ Distance from a known peak, where the peak can be seen.")
OUT_OF_PLANE = ("Most of the known peak's intensity lies out of the sample plane and no critical angle is set: "
                "refraction moves its q_z, and the distance carries that shift.")
OUT_OF_PLANE_HINT = "Give the film's critical angle (--critical-angle-deg), or use a reflection in the sample plane."


def known_peak_distance(pipeline, technique: str) -> None:
    """Set the distance from ``pipeline.options.known_peak_d`` (Å), or say why not; ``technique``: how the frame is
    analysed (``"giwaxs"`` alone has the radial I(q) the peak is found in)."""
    d_known = getattr(pipeline.options, "known_peak_d", None)
    if d_known is None:
        return
    if technique != "giwaxs":
        pipeline._attention(KNOWN_PEAK_ITEM, NOT_GIWAXS.format(technique=technique.upper()), None, NOT_GIWAXS_HINT)
        return
    workbench = pipeline.catalog.workbench
    summary = workbench.known_peak_distance(float(d_known)) or {}
    if summary.get("error"):
        pipeline._attention(KNOWN_PEAK_ITEM, NOT_USED.format(reason=summary["error"]), None, NOT_USED_HINT)
        return
    candidates = [peak for peak in summary.get("candidates") or [] if peak.get("distance_mm") is not None]
    calibrated = bool(getattr(getattr(pipeline, "_run", None), "calibration", None))
    given = getattr(pipeline.options, "known_peak_max_change", None)
    limit = given / 100.0 if given is not None else CALIBRATED_CHANGE if calibrated else NOMINAL_CHANGE
    what = WHAT_GIVEN if given is not None else WHAT_CALIBRATED if calibrated else WHAT_NOMINAL
    d_text, q_text = f"{summary['d_known']:.5g}", f"{summary['q_known']:.5g}"
    plausible = [peak for peak in candidates if abs(float(peak["change"])) <= limit]
    if not candidates:
        pipeline._attention(KNOWN_PEAK_ITEM, NOT_USED.format(reason=NO_PEAK), None, NOT_USED_HINT)
        return
    if len(plausible) > 1:
        pipeline._attention(KNOWN_PEAK_ITEM, SEVERAL.format(
            count=len(plausible), q=f"{summary['q_known']:.4g}", d=f"{summary['d_known']:.4g}",
            peaks=_peaks(plausible), limit=f"{100 * limit:g}"), None, SEVERAL_HINT)
        return
    if not plausible:
        nearest = min(candidates, key=lambda peak: abs(float(peak["change"])))
        change = float(nearest["change"])
        pipeline._attention(KNOWN_PEAK_ITEM, TOO_FAR.format(
            measured=_q(nearest), d=d_text, percent=f"{100 * change:+.1f}", previous=f"{nearest['previous_mm']:.6g}",
            distance=f"{nearest['distance_mm']:.6g}", limit=f"{100 * limit:g}", what=what),
            None, TOO_FAR_HINT.format(needed=f"{math.ceil(100 * abs(change) * 10) / 10:g}"))
        return
    chosen = plausible[0]
    distance, previous = f"{chosen['distance_mm']:.6g}", f"{chosen['previous_mm']:.6g}"
    try:
        status = workbench.set_distance(float(chosen["distance_mm"]), str(chosen["record"]))
    except RuntimeError as error:
        pipeline._attention(KNOWN_PEAK_ITEM, NOT_APPLIED.format(distance=distance, reason=error), None, NOT_USED_HINT)
        return
    pipeline.catalog.results.clear_measurements()
    pipeline.catalog.results.status = status
    sigma = chosen.get("sigma_mm")
    others = [peak for peak in candidates if peak is not chosen]
    pipeline._decide("distance", DECISION.format(distance=distance, previous=previous), WHY.format(
        measured=_q(chosen), d=d_text, q=q_text, sigma=SIGMA.format(sigma=f"{sigma:.2g}") if sigma else "") + (
        MAX_CHANGE_GIVEN.format(limit=f"{given:g}") if given is not None else "") + (
        OTHERS.format(peaks=_peaks(others), limit=f"{100 * limit:g}", what=what) if others else ""))
    if others:
        pipeline._attention(DISTANCE_CHECK_ITEM, SET_ASIDE.format(
            measured=_q(chosen), peaks=_peaks(others), limit=f"{100 * limit:g}"), None, SET_ASIDE_HINT)
    if chosen.get("mostly_out_of_plane") and not chosen.get("refraction_set"):
        pipeline._attention(DISTANCE_CHECK_ITEM, OUT_OF_PLANE, None, OUT_OF_PLANE_HINT)


def _q(peak: dict) -> str:
    return format_number(peak.get("q_measured", peak["q"]), peak.get("q_measured_err", peak.get("q_err")) or None,
                         value_only=True)


def _peaks(peaks) -> str:
    """Each peak with the distance it would give: ``0.92639 Å⁻¹ → 810.399 mm (+2.9 %)``."""
    return ", ".join(PEAK_GIVES.format(q=format_number(peak["q"], peak.get("q_err") or None, value_only=True),
                                       distance=f"{peak['distance_mm']:.6g}", percent=f"{100 * peak['change']:+.1f}")
                     if peak.get("distance_mm") is not None else
                     format_number(peak["q"], peak.get("q_err") or None, value_only=True) + " Å⁻¹" for peak in peaks)


__all__ = ["CALIBRATED_CHANGE", "DECISION", "DISTANCE_CHECK_ITEM", "KNOWN_PEAK_ITEM", "NOMINAL_CHANGE", "NOT_GIWAXS",
           "OUT_OF_PLANE", "SET_ASIDE", "SEVERAL", "TOO_FAR", "TOO_FAR_HINT", "WHY", "known_peak_distance"]

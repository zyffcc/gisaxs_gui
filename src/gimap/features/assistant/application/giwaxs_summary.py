"""Short report from the recorded peak assignments and ring measurements."""

from math import isclose

from src.gimap.shared.numbers import applied_angle, format_number
from src.gimap.shared.orientation_notes import range_ends, wide_range

from .peak_status import CAUTION, EMPTY, MORE_DATA, RETRY, no_detection, search_problem
from .report_numbers import peak_value


WARNING_TOPICS = {
    "orientation factor": "sensitivity of the orientation factor to analysis settings",
    "pole figure": "undetermined pole-figure fits",
}


WHY_ANGLE = {
    "uncorroborated": "Only one feature of the frame contradicts the nominal αi, so it was kept.",
    "user_override": "Kept as entered (Keep entered αi).",
    "disagreement": "Two features of the frame each contradict the nominal αi, so the frame's value was used.",
}
"""Why the αi used is the one it is, after the sentence that the nominal and measured values differ
(``incidence_record`` decisions)."""


SECTORS = {"mainly out-of-plane": "out", "out-of-plane only": "out", "mainly in-plane": "in", "in-plane only": "in",
           "both sectors (no strong preference)": "both"}
"""The sector comparison of a peak (``domain/orientation.compare_sectors``) counted in the orientation sentence; a
peak whose sectors could not be compared (shadowed, not measured) is left out."""
ORIENTATION_COUNTS = ("Orientation, from the in-plane and out-of-plane sectors: of {n} peaks {out} mainly out of plane, "
                      "{inside} mainly in plane, {both} in both")
ORIENTATION_SIGN = (" — a sign of preferred orientation (texture). Qualitative: refraction and absorption also change "
                    "the intensity between the sectors; the orientation factor of a ring gives the degree.")
ORIENTATION_WEAK = (" — a weak sign of preferred orientation: most peaks are alike in both sectors. Qualitative: "
                    "refraction and absorption also change the intensity between the sectors; the orientation factor "
                    "of a ring gives the degree.")
ORIENTATION_NONE = (" — no sign of preferred orientation from this comparison (an orientation between the two sectors "
                    "is not seen by it).")


def orientation_line(peaks, word) -> str:
    """One sentence answering "is the film textured?" from the per-peak sector comparison, or "" without one."""
    counts = {"out": 0, "in": 0, "both": 0}
    for peak in peaks:
        kind = SECTORS.get(peak.get("orientation"))
        if kind is not None:
            counts[kind] += 1
    total = sum(counts.values())
    if not total:
        return ""
    text = word(ORIENTATION_COUNTS).format(n=total, out=counts["out"], inside=counts["in"], both=counts["both"])
    preferring = counts["out"] + counts["in"]
    # A sign when at least as many peaks prefer a sector as not; one peak of many is a weak sign.
    ending = ORIENTATION_NONE if not preferring else ORIENTATION_SIGN if preferring >= counts["both"] else ORIENTATION_WEAK
    return text + word(ending)


def review_count(peaks):
    """Count each peak once, even when several checks apply to it."""
    return sum(bool(p.get("flags") or p.get("caveat")) for p in peaks)


def orientation_text(ring, word) -> str:
    """A ring's orientation in a few words: its texture and Hermans f, f as its systematic range when the measured χ
    range leaves it open, or undetermined when too little of the χ range was measured. The pole fit gives the width
    only; f comes from the measured bins (Physics and Methods 7.7)."""
    pole = ring.get("pole_figure") or {}
    if pole.get("ring_not_determined"):  # Analyze's test: no ring stands above the background at this q
        return word("no ring above the background")
    if ring.get("herman") is None:
        return word("orientation undetermined")
    limits = wide_range(pole.get("systematics") or {})
    if limits:
        low, high = range_ends(limits)
        return word("f between {low} and {high} (systematic range)").format(low=low, high=high)
    return word(ring.get("texture") or "measured ring") + f" (f = {format_number(ring['herman'], ring.get('herman_err'))})"


def result_lines(report, word=str):
    peaks = report.get("peaks") or []
    matched = [p for p in peaks if p.get("phase")]
    ambiguous = sum(bool(p.get("ambiguous") or p.get("alternatives")) for p in matched)
    problem = search_problem(report, word)
    if problem:
        hint = RETRY if report["peak_search"]["status"] == "failed" else MORE_DATA
        lines = [problem, word(hint)]
    elif no_detection(report):
        lines = [word(EMPTY), word(CAUTION)]
    else:
        lines = [word("{matched} of {total} peaks indexed to candidate phases ({ambiguous} ambiguous).").format(
            matched=len(matched), total=len(peaks), ambiguous=ambiguous)]
        if orientation := orientation_line(peaks, word):
            lines.append(orientation)
    incidence = report.get("incidence_measurement") or {}
    nominal = incidence.get("override_deg", incidence.get("reference_deg"))
    measured, error = incidence.get("deg"), incidence.get("error_deg")
    if nominal is not None and nominal > 0 and measured is not None and error and abs(nominal - measured) > 3 * error:
        line = word("Nominal αi {nominal}° and measured αi {measurement}° differ by more than 3σ. Used {used}°.").format(
            nominal=format_number(nominal), measurement=format_number(measured, error),
            used=applied_angle(report["geometry"]["incidence_deg"], incidence))
        reason = WHY_ANGLE.get(incidence.get("decision"))
        lines.append(line + (" " + word(reason) if reason else ""))
    if not matched and not (problem or no_detection(report)):
        lines.append(word("No phase matched the measured peaks.") if report.get("phase_assignment") else
                     word("No phase assignments recorded."))
    rings = report.get("rings") or []
    for name in dict.fromkeys(p["phase"] for p in matched):
        results = []
        phase_peaks = [p for p in matched if p["phase"] == name]
        for peak in phase_peaks:
            ring = next((r for r in rings if r.get("q") is not None and peak.get("q") is not None
                         and isclose(r["q"], peak["q"], rel_tol=1e-6, abs_tol=1e-9)), None)
            if ring is None:
                continue
            if peak.get("ambiguous") or peak.get("alternatives") or peak.get("tentative"):
                orientation = word("phase assignment uncertain")
            else:
                orientation = orientation_text(ring, word)
            results.append(f"{peak.get('hkl') or ''} · {peak_value(peak, 'q', value_only=True)} Å⁻¹ · {orientation}")
        if not results:
            results.append(word("no ring orientation measured"))
            for peak in phase_peaks:
                if (peak.get("orientation") and not any(peak.get(k) for k in ("ambiguous", "alternatives", "tentative", "caveat"))
                        and "at_edge" not in (peak.get("flags") or ())):
                    results.append(word("sector comparison at {hkl}: {preference}").format(
                        hkl=peak.get("hkl") or "", preference=word(peak["orientation"])))
                    break
        lines.append(f"{name} — " + " / ".join(results))
    unassigned = [ring for ring in rings if ring.get("q") is not None and not any(
        p.get("q") is not None and isclose(ring["q"], p["q"], rel_tol=1e-6, abs_tol=1e-9) for p in matched)]
    if unassigned:  # the rings analysed for orientation that no phase explains: their answer, not only per phase
        said: dict[str, list[str]] = {}  # rings with the same answer share it
        for ring in unassigned:
            said.setdefault(orientation_text(ring, word), []).append(f"{ring['q']:.4f}")
        lines.append(word("Rings without a phase") + " — " + " / ".join(
            f"{', '.join(positions)} Å⁻¹ · {orientation}" for orientation, positions in said.items()))
    topics = dict.fromkeys(p["item"] for p in report.get("needs_attention") or () if p.get("item"))
    if problem:
        topics.pop("peak search", None)
    warnings = [word(WARNING_TOPICS.get(topic, topic)) for topic in topics]
    tentative = sum(bool(p.get("tentative")) for p in matched)
    if tentative:
        warnings.append(word("{count} matches based on peak positions alone").format(count=tentative))
    poor = [peak_value(p, "q", value_only=True) for p in peaks if "poor_fit" in (p.get("flags") or ())]
    if poor:
        lines.append(word("Poor fit at q = {positions} Å⁻¹. Check the peak shape before using FWHM or size.").format(
            positions=", ".join(poor)))
    flagged = review_count(peaks)
    if flagged:
        warnings.append(word("{count} flagged peak(s)").format(count=flagged))
    if warnings:
        lines.append(word("Check {warnings}.").format(warnings=", ".join(warnings)))
    return lines

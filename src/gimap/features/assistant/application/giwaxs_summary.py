"""Short report from the recorded peak assignments and ring measurements."""

from math import isclose

from src.gimap.shared.geometry.incidence_support import adopted_from_frame
from src.gimap.shared.hkl_labels import hkl_label
from src.gimap.shared.numbers import applied_angle, format_number
from src.gimap.shared.orientation_notes import background_above, range_ends, resolved_part, two_shares, wide_range

from ..domain.orientation import oriented_share
from .peak_status import CAUTION, EMPTY, MORE_DATA, RETRY, no_detection, search_problem
from .report_numbers import peak_value


WARNING_TOPICS = {
    "orientation factor": "sensitivity of the orientation factor to analysis settings",
    "pole figure": "undetermined pole-figure fits",
    "unassigned peaks": "peaks without a phase",
    "values": "parameter values",
    "phase scale": "a phase that fits only with every d scaled",
    "edited cell": "a phase indexed with a cell edited from its CIF",
    "calibrant check": "a calibration standard whose rings miss its lines with the geometry in use",
}


WHY_ANGLE = {
    "uncorroborated": "Only one feature of the frame contradicts the nominal αi, so it was kept.",
    "user_override": "Kept as entered (Keep entered αi).",
    "disagreement": "Two features of the frame each contradict the nominal αi, so the frame's value was used.",
}
"""Why the αi used is the one it is, after the sentence that the nominal and measured values differ
(``incidence_record`` decisions)."""
ADOPTED_LINE = "αi {measurement}° is the frame estimate, entered by request in place of the nominal {nominal}°."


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
ORIENTATION_ALIKE = (" — alike in the two sectors. An orientation between them (planes tilted from the substrate) "
                     "or a small oriented part does not show in this comparison; the ring lines below, from the pole "
                     "figures, give the orientation.")
"""The sector sentence when no peak prefers a sector and pole figures measured the rings."""
ORIENTATION_DEFERS = (" — peak heights in two directions only: a narrow oriented part of a mostly random film also "
                      "makes one sector stronger. How much of each phase is oriented is in its line below, from the "
                      "pole figures (the oriented part in percent, or the orientation factor f of its rings: 0 random, "
                      "+1 along the surface normal, −0.5 in the plane of the film).")
"""The sector sentence when pole figures measured the orientation: their degree is the answer, not the count."""
OUT_OF_REACH = ("The out-of-plane sector does not reach the rings at q = {qs} Å⁻¹ on this detector (outside it or in "
                "the missing wedge): their orientation and their size along the surface normal (a platelet's "
                "thickness, for example) are not measured in this frame; any size given for them comes from "
                "directions tilted away from the normal and is not a thickness. A frame that reaches a higher q_z "
                "(the detector higher or closer) or a specular scan measures them.")
"""Peaks seen only in the in-plane sector because the out-of-plane one has no pixels there: the count above leaves
them out, and a size from them is not a thickness …"""
OUT_OF_REACH_ONE = ("The out-of-plane sector does not reach the ring at q = {qs} Å⁻¹ on this detector (outside it "
                    "or in the missing wedge): its orientation and its size along the surface normal (a platelet's "
                    "thickness, for example) are not measured in this frame; any size given for it comes from "
                    "directions tilted away from the normal and is not a thickness. A frame that reaches a higher q_z "
                    "(the detector higher or closer) or a specular scan measures it.")
"""… and for one such ring."""
CRYSTAL_ORIENTED = ("{planes} planes parallel to the substrate: {oriented} of the phase oriented, {random} random "
                    "(pole figures)")
CRYSTAL_RANDOM = "random: no oriented part found (pole figures)"
CRYSTAL_OPEN = "crystal orientation not determined ({reasons})"


def orientation_line(peaks, word, measured: bool = False) -> str:
    """One sentence answering "is the film textured?" from the per-peak sector comparison, or "" without one;
    ``measured``: pole figures gave the degree (the phases' lines), so a preferring count defers to them."""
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
    if measured:
        ending = ORIENTATION_DEFERS if preferring else ORIENTATION_ALIKE
    return text + word(ending)


def out_of_reach_line(peaks, word) -> str:
    """The rings seen in the in-plane sector that the out-of-plane one does not reach, or "" (``OUT_OF_REACH``)."""
    beyond = [peak["q"] for peak in peaks if peak.get("q") is not None
              and peak.get("orientation") == "only the in-plane sector is measured here (peak seen)"]
    if not beyond:
        return ""
    text = OUT_OF_REACH_ONE if len(beyond) == 1 else OUT_OF_REACH
    return word(text).format(qs=", ".join(f"{float(q):.4g}" for q in sorted(beyond)))


def _percent(value, error) -> str:
    return format_number(100.0 * value, None if error is None else 100.0 * error) + " %"


def crystal_text(phase: dict, word) -> str:
    """A phase's orientation from the joint fit of its rings' pole figures: the planes parallel to the substrate and
    the oriented and random parts when determined, else why not ("" without a fit)."""
    if not phase.get("ok"):
        return ""
    if not phase.get("determined"):
        reasons = ", ".join(word(reason) for reason in phase.get("reasons") or ()) or word("no reason recorded")
        return word(CRYSTAL_OPEN).format(reasons=reasons)
    axes = list(dict.fromkeys(tuple(axis) for axis in phase.get("axes") or ()))
    if not axes or phase.get("oriented_fraction") is None:
        return word(CRYSTAL_RANDOM)
    planes = " + ".join("(" + " ".join(map(str, axis)) + ")" for axis in axes)
    oriented, error = phase["oriented_fraction"], phase.get("oriented_fraction_err")
    random = phase.get("fraction_iso")  # the rest of the phase when the record lacks it
    random_error = phase.get("fraction_iso_err") if random is not None else error
    return word(CRYSTAL_ORIENTED).format(planes=planes, oriented=_percent(oriented, error),
                                         random=_percent(1.0 - oriented if random is None else random, random_error))


def _pole_figures_measured(report) -> bool:
    return (any(phase.get("ok") and phase.get("determined") for phase in report.get("crystal_orientation") or ())
            or any(ring.get("herman") is not None for ring in report.get("rings") or ()))


ONE_PEAK_LINE = "On one peak only: {phases}; no second reflection confirms the phase."


def one_peak_phases(matched) -> list[str]:
    """The phases that index exactly one of the peaks (in the order they first appear)."""
    counts: dict[str, int] = {}
    for peak in matched:
        if peak.get("phase"):
            counts[str(peak["phase"])] = counts.get(str(peak["phase"]), 0) + 1
    return [name for name, count in counts.items() if count == 1]


def review_count(peaks):
    """Count each peak once, even when several checks apply to it."""
    return sum(bool(p.get("flags") or p.get("caveat")) for p in peaks)


def orientation_text(ring, word) -> str:
    """A ring's orientation in a few words: its texture and Hermans f, f as its systematic range when the measured χ
    range leaves it open, or undetermined when too little of the χ range was measured. The pole fit gives the width
    only; f comes from the measured bins (Physics and Methods 7.7)."""
    pole = ring.get("pole_figure") or {}
    if pole.get("ring_not_determined"):  # Analyze's test: no ring stands above the background at this q
        if background_above(pole.get("relative_crystallinity")):  # (far below it: measured where it is higher)
            return word("background beside the ring above it")
        return word("no ring above the background")
    limits = wide_range(pole.get("systematics") or {})
    if ring.get("herman") is None and not limits:
        return word("orientation undetermined")
    if limits:  # (also with too little measured for one value: the range is the answer, as Pole Figure gives it)
        low, high = range_ends(limits)
        text = word("f between {low} and {high} (systematic range)").format(low=low, high=high)

        def fill(template, **values):
            return word(template).format(**values)
        # (what the pole fit resolves: f near 0 does not say random when part of the ring is oriented)
        answer = two_shares(pole.get("systematics"), fill)
        if not answer and resolved_part(pole):
            answer = oriented_share(pole, fill)
        return text + (" · " + answer if answer else "")
    value = format_number(ring["herman"], ring.get("herman_err")).replace("-", "−")
    return word(ring.get("texture") or "measured ring") + f" (f = {value})"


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
        if single := one_peak_phases(matched):
            lines[0] += " " + word(ONE_PEAK_LINE).format(phases=", ".join(single))
        if orientation := orientation_line(peaks, word, _pole_figures_measured(report)):
            lines.append(orientation)
        if beyond := out_of_reach_line(peaks, word):
            lines.append(beyond)
    incidence = report.get("incidence_measurement") or {}
    nominal = incidence.get("override_deg", incidence.get("reference_deg"))
    measured, error = incidence.get("deg"), incidence.get("error_deg")
    if nominal is not None and nominal > 0 and measured is not None and error and abs(nominal - measured) > 3 * error:
        line = word("Nominal αi {nominal}° and measured αi {measurement}° differ by more than 3σ. Used {used}°.").format(
            nominal=format_number(nominal), measurement=format_number(measured, error),
            used=applied_angle(report["geometry"]["incidence_deg"], incidence))
        reason = WHY_ANGLE.get(incidence.get("decision"))
        lines.append(line + (" " + word(reason) if reason else ""))
    elif adopted_from_frame(incidence) and measured is not None and incidence.get("replaced_deg") is not None:
        lines.append(word(ADOPTED_LINE).format(measurement=format_number(measured, error),
                                               nominal=format_number(incidence["replaced_deg"])))
    if not matched and not (problem or no_detection(report)):
        lines.append(word("No phase matched the measured peaks.") if report.get("phase_assignment") else
                     word("No phase assignments recorded."))
    rings = report.get("rings") or []
    crystals = {phase.get("phase"): phase for phase in report.get("crystal_orientation") or ()}
    for name in dict.fromkeys(p["phase"] for p in matched):
        crystal = crystal_text(crystals.get(name) or {}, word)
        if crystal and crystals[name].get("determined"):  # the answer for the phase; its rings are in the details
            lines.append(f"{name} — {crystal}")
            continue
        results = [crystal] if crystal else []
        phase_peaks = [p for p in matched if p["phase"] == name]
        for peak in phase_peaks:
            ring = next((r for r in rings if r.get("q") is not None and peak.get("q") is not None
                         and isclose(r["q"], peak["q"], rel_tol=1e-6, abs_tol=1e-9)), None)
            if ring is None:
                continue
            other_phase = any(item.get("phase") != peak.get("phase") for item in peak.get("alternatives") or ())
            if peak.get("tentative") or other_phase:
                orientation = word("phase assignment uncertain")
            else:  # (reflections of this phase alone at this q: the phase is certain, the ring's answer stands)
                orientation = orientation_text(ring, word)
                if peak.get("ambiguous"):
                    orientation += " · " + word("several reflections of this phase at this q")
            # (the label of the table: 002/110 where two reflections of the phase share the window)
            results.append(f"{hkl_label(peak)} · {peak_value(peak, 'q', value_only=True)} Å⁻¹ · {orientation}")
        if len(results) == bool(crystal):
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

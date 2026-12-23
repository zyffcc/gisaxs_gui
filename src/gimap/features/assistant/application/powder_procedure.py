"""Powder rings in transmission: the peak table of a frame of sharp complete rings (Physics and Methods 6.13).

A frame analysed in transmission (SAXS chosen in Analyze, or Auto) without an incidence angle that shows at least three
complete rings, each narrow for its radius and for the gap to the next ring (``analyze/domain/ring_frame.py``), is a
diffraction pattern of a powder, calibrant or ordered mesophase:
its peaks are fitted on the full-ring I(q) as GIWAXS fits them and given as q, d, FWHM and a Scherrer lower bound,
with the phases given assigned. There is no sample horizon and no surface normal, so there is no αi, refraction,
sector ratio or orientation. The numbers that need no particle model (R_g, Porod exponent) describe particles, not
Bragg rings, and are not given (Analyze ▸ Results still shows them)."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Optional

from src.gimap.shared.mesophase import LAMELLAE, MIN_PEAKS, PROMINENT_SHARE, RATIO_TOLERANCE, structure
from src.gimap.shared.mesophase_text import SEPARATOR, fill, structure_values
from src.gimap.shared.instrument_resolution import InstrumentResolution
from src.gimap.shared.numbers import format_number

from ..domain import reliable as is_reliable
from ..domain import standard_from_name
from .calibrant_check import check_calibrant
from .giwaxs_decisions import correction_spread_decision, flat_field_decision, uncertainty_decision
from .giwaxs_summary import review_count
from .peak_status import MORE_DATA, RETRY, no_detection, search_problem
from .pipeline_geometry import INCIDENCE_ITEM
from .ring_frames import TRANSMISSION_ITEM
from .transmission_procedure import INCIDENCE_NOT_USED, INCIDENCE_NOT_USED_WHY

POWDER = "powder"
"""The uncertainty wording of a powder run (``giwaxs_decisions.UNCERTAINTIES``)."""
POWDER_DECISION = "powder rings in transmission ({rings} complete sharp rings about the beam centre)"
POWDER_WHY = (
    "{rings} rings, each narrow for its radius and for the gap to the next, run through every direction the detector "
    "covers, as a powder, calibrant or ordered mesophase in transmission gives: their peaks are fitted. R_g and the "
    "other numbers without a model describe particles, not Bragg rings (Analyze ▸ Results still shows them); a "
    "calibrant frame calibrates in Tools ▸ Geometry Calibration"
)
STRUCTURE_ITEM = "ordered structure"
STRUCTURE_WHY = ("the fitted positions of these rings stand at the ratios of this lattice's reflections (Physics and "
                 "Methods 6.12): consistent with it, which does not prove it. This d, from fitted peaks, replaces the "
                 "one Analyze ▸ Results reads off the maxima of the curve (the two can differ within their ±)")
WIDTHS_ITEM = "peak widths"
WIDTHS_DECISION = "FWHM = {low}–{high} Å⁻¹ across {count} fitted rings"
WIDTHS_DECISION_ONE = "FWHM = {low} Å⁻¹ (one fitted ring)"
WIDTHS_WHY = (
    "the instrument's broadening is not removed: only a calibrant of large crystallites (LaB₆, Si, CeO₂) gives the "
    "instrument's resolution (silver behenate's small crystallites widen its rings), and the Scherrer lengths of a "
    "sample are lower bounds (Analyze ▸ Fit Peaks in a Window removes a given instrumental FWHM)"
)


class PowderProcedureMixin:
    """Needs ``catalog``, ``options``, ``_call``, ``_decide``, ``_attention``, ``_run``, ``_radial_peaks``,
    ``_assign``, ``_phases_given``, ``_rings_not_spikes`` and ``_mask_beam_stop`` (``StandardPipeline``)."""

    _powder: Optional[dict] = None

    def _analyse_powder(self, rings: int) -> None:
        self._run.attention = [item for item in self._run.attention if item.get("item") != INCIDENCE_ITEM]
        self._decide("incidence angle", INCIDENCE_NOT_USED, INCIDENCE_NOT_USED_WHY)
        self._decide(TRANSMISSION_ITEM, POWDER_DECISION.format(rings=rings), POWDER_WHY.format(rings=rings))
        self._powder = {"rings": int(rings)}
        status = self.catalog.results.status or {}
        for decision in (flat_field_decision(status), correction_spread_decision(status)):
            if decision is not None:
                self._run.decisions.append(decision)
        self._phases_given()
        self._mask_beam_stop()
        self._shadow_check()
        search = self._radial_peaks()
        if search is None:
            return
        if not search.peaks:
            self._decide("peaks", "none", search.reason)
            return
        status = self.catalog.results.status or {}
        self._run.decisions.append(uncertainty_decision(status.get("error_model"), POWDER,
                                                        corrections=status.get("corrections")))
        search = self._rings_not_spikes(search)
        self._assign(search)
        reliable = sorted((peak for peak in search.peaks if is_reliable(peak)), key=lambda peak: peak.q)
        for peak in reliable:
            self._call("crystallite_size", {"q_center": float(peak.q)})
        self._structure(reliable, search.step)
        calibrant = check_calibrant(self, [peak.q for peak in reliable])
        if calibrant is not None:
            self._powder["calibrant"] = calibrant
        if reliable:
            low, high = min(peak.fwhm for peak in reliable), max(peak.fwhm for peak in reliable)
            self._powder.update({"fwhm_range": [float(low), float(high)], "fitted": len(reliable),
                                 "widths": [[float(peak.q), float(peak.fwhm), float(peak.fwhm_err)]
                                            for peak in sorted(reliable, key=lambda peak: peak.q)],
                                 # A shape misfit's FWHM is approximate: not the instrument's resolution.
                                 "resolution_widths": [[float(peak.q), float(peak.fwhm), float(peak.fwhm_err)]
                                                       for peak in reliable if "poor_fit" not in peak.flags]})
            template = WIDTHS_DECISION if len(reliable) > 1 else WIDTHS_DECISION_ONE
            low_text, high_text = width_range(low, high)
            self._decide(WIDTHS_ITEM, template.format(low=low_text, high=high_text, count=len(reliable)), WIDTHS_WHY)

    def _structure(self, reliable, step: float) -> None:
        """The ordered structure (lamellae, cylinders, cubic spheres) the rings are consistent with, at mesoscale q
        (``shared/mesophase``): its spacing from all its orders, as the numbers without a model give it. A position
        is known to half a bin or twice the median fitted error, whichever is larger: one uncertain peak does not
        widen the match for all. The most fitted rings that fit one structure are judged (``SHARES``): all of them
        (each passed the search's significance and caveat rules, so a weak high order counts, and fixes the spacing
        best), else those above 1 %, else above 5 % of the strongest; the weaker rings left out are named."""
        errors = [peak.q_err for peak in reliable if math.isfinite(peak.q_err)]
        delta = max(0.5 * float(step or 0.0), 2.0 * float(statistics.median(errors)) if errors else 0.0)
        positions, heights = [peak.q for peak in reliable], [peak.height for peak in reliable]
        for share in SHARES:
            found = structure(positions, delta, heights, share=share)
            if found.ok:
                break
        if not found.ok:
            return
        template, values, notes = structure_values(found)
        inside, judged = (*found.positions, *found.below), found.q1 * found.lattice.ratios()[-1] * (1 + RATIO_TOLERANCE)
        outside = [q for q in positions if q <= judged and min(abs(q - p) for p in inside) > 1e-9 * q]
        record = found.record()
        second = structure(outside, delta) if len(outside) >= MIN_PEAKS else None
        if second is not None and _series(second):  # a second lamellar phase, named
            values_two = structure_values(second)[1]
            notes = (*notes, (SECOND, {"q": ", ".join(f"{q:.4g}" for q in second.positions), "d": values_two["d"],
                                       "count": values_two["count"], "ratios": values_two["ratios"]}))
            record["second_lamellar"] = second.record()
            outside = [q for q in outside if min(abs(q - p) for p in second.positions) > 1e-9 * q]
        if outside:  # weaker rings of another phase or structure: not the spacing's, and said so
            notes = (*notes, (OUTSIDE, {"q": ", ".join(f"{q:.4g}" for q in outside)}))
        self._powder["structure"] = {"record": record, "template": template, "values": values,
                                     "notes": [[note, note_values] for note, note_values in notes]}
        self._decide(STRUCTURE_ITEM, structure_said(self._powder), STRUCTURE_WHY)

    def _powder_report(self) -> Optional[dict]:
        """``rings`` (complete sharp rings), ``fwhm_range`` and ``fitted`` (reliable peaks) of a powder run."""
        return self._powder


def _series(found) -> bool:
    """Whether ``found`` (``shared.mesophase.structure``) is a lamellar series without two orders missing in a row:
    three leftover rings at gapped ratios (1:2:5) match by chance too often to be named."""
    if not found.ok or found.lattice is not LAMELLAE or not found.q1 > 0:
        return False
    orders = [round(q / found.q1) for q in found.positions]
    return len(orders) >= MIN_PEAKS and all(1 <= later - earlier <= 2 for earlier, later in zip(orders, orders[1:]))


SHARES = (0.0, 0.01, PROMINENT_SHARE)
"""Fitted rings judged for an ordered structure: above these shares of the strongest ring's height, the first that
names one (Physics and Methods, powder rings in transmission)."""
OUTSIDE = "the fitted rings at q = {q} Å⁻¹ are not its reflections (another phase, or weaker rings)"
SECOND = ("the fitted rings at q = {q} Å⁻¹ are consistent with a second lamellar series, d = {d} nm from {count} "
          "orders at {ratios} (another phase, or in a calibrant an impurity)")
"""The rings outside the structure that form a lamellar series of their own (at least ``MIN_PEAKS`` orders, never two
missing in a row: ``_series``)."""
PEAKS_LINE = "{total} peaks fitted on the full-ring I(q) ({flagged} with a warning)."
PEAKS_LINE_ONE = "1 peak fitted on the full-ring I(q) ({flagged} with a warning)."
WIDTHS_LINE = ("FWHM = {low}–{high} Å⁻¹ across {count} fitted rings, with the instrument's broadening; only a "
               "calibrant of large crystallites (LaB₆, Si, CeO₂) gives the instrument's resolution.")
WIDTHS_LINE_ONE = ("FWHM = {low} Å⁻¹ (one fitted ring), with the instrument's broadening; only a calibrant of large "
                   "crystallites (LaB₆, Si, CeO₂) gives the instrument's resolution.")
INDEXED_LINE = "{matched} of {total} peaks indexed to the phases given ({ambiguous} ambiguous)."
NOT_INDEXED = "No phase matched the measured peaks."
NO_PHASES = "No phases given: name the material in Analyze ▸ Phases to index the rings."
NO_PEAKS = "No peak was found on the full-ring I(q)."
POWDER_FOOTER = ("q, FWHM in Å⁻¹, d in Å. Sizes are Scherrer lower bounds (no instrumental width subtracted). A powder "
                 "in transmission has no surface normal: no orientation is measured. Heights and areas are not "
                 "corrected for solid angle or polarisation: compare them only between peaks close in q.")


def structure_said(powder: dict, word=str) -> str:
    """The ordered structure of a powder run in words (``""`` when none was named)."""
    found = (powder or {}).get("structure") or {}
    if not found:
        return ""
    return word(SEPARATOR).join([fill(found["template"], found["values"], word),
                                 *(fill(note, values, word) for note, values in found.get("notes") or ())])


def width_range(low: float, high: float) -> tuple[str, str]:
    """The narrowest and the widest FWHM (Å⁻¹) to one place: three significant digits of the narrowest
    (0.0120–0.0132, not 0.012–0.0132)."""
    places = max(0, 2 - math.floor(math.log10(abs(low)))) if low and math.isfinite(low) else 4
    return f"{low:.{places}f}", f"{high:.{places}f}"


NOT_RESOLUTION_AGBH = ("Not offered for silver behenate: its small crystallites widen its rings beyond the "
                       "instrument's width. A calibrant of large crystallites (LaB₆, Si, CeO₂) gives the resolution.")
NOT_RESOLUTION_MESOPHASE = ("Not offered for an ordered mesophase: the size of its ordered domains widens its rings "
                            "beyond the instrument's width. A calibrant of large crystallites (LaB₆, Si, CeO₂) gives "
                            "the resolution.")
NOT_RESOLUTION_SHAPES = ("Not offered: every ring is a shape misfit (asymmetric), so its FWHM is approximate. Fit a "
                         "ring in Fit Peaks in a Window and type its FWHM as the instrument's.")


def resolution_refusal(report: dict) -> str:
    """Why a powder run's ring widths cannot be the instrument's resolution (``""`` when they can): silver behenate by
    its file name, an ordered mesophase (its structure named), or no ring whose shape the fit describes."""
    powder = report.get("powder") or {}
    if standard_from_name(Path(str(report.get("frame") or "")).name) == "agbh":
        return NOT_RESOLUTION_AGBH
    if powder.get("structure"):
        return NOT_RESOLUTION_MESOPHASE
    if powder.get("widths") and not _resolution_widths(powder):
        return NOT_RESOLUTION_SHAPES
    return ""


def _resolution_widths(powder: dict) -> list:
    """The rings whose widths can be a resolution: those without a caveat that are no shape misfit (a report written
    before shape misfits were left out: all its widths)."""
    widths = powder.get("resolution_widths")
    return list(powder.get("widths") or []) if widths is None else list(widths)


def powder_resolution(report: dict) -> Optional[InstrumentResolution]:
    """The widths of a powder run's rings without a caveat, and no shape misfit, as the instrument's resolution in its
    set-up (a calibrant's: ``shared/instrument_resolution``); ``None`` without them, without a geometry, or when
    ``resolution_refusal`` gives a reason."""
    if resolution_refusal(report):
        return None
    widths = _resolution_widths(report.get("powder") or {})
    geometry = report.get("geometry") or {}
    pixel = [float(value) * 1e-6 for value in geometry.get("pixel_size_um") or ()]
    frame = str(report.get("frame") or "")
    files = ((report.get("inputs") or {}).get("frame")) or []
    sha256 = next((file.get("sha256") or "" for file in files if isinstance(file, dict)
                   and Path(str(file.get("path") or file.get("file") or "")).name == Path(frame).name), "")
    return InstrumentResolution.from_peaks(
        Path(frame).name, float(geometry.get("distance_mm") or 0.0) / 1000.0, float(geometry.get("wavelength_A") or 0.0),
        pixel, [tuple(row) for row in widths], path=frame, sha256=sha256)


def is_powder(report: dict) -> bool:
    """A transmission run that fitted the peaks of powder rings (``_analyse_powder``)."""
    return report.get("procedure") == "transmission" and bool(report.get("powder"))


def powder_lines(report: dict, word=str) -> list[str]:
    """The result summary of a powder run: its peaks, their widths and the phases they were indexed to."""
    peaks = report.get("peaks") or []
    if problem := search_problem(report, word):
        return [problem, word(RETRY if report["peak_search"]["status"] == "failed" else MORE_DATA)]
    if no_detection(report) or not peaks:
        return [word(NO_PEAKS)]
    lines = [word(PEAKS_LINE if len(peaks) > 1 else PEAKS_LINE_ONE).format(total=len(peaks), flagged=review_count(peaks))]
    powder = report.get("powder") or {}
    if powder.get("fwhm_range"):
        low, high = width_range(*powder["fwhm_range"])
        widths = WIDTHS_LINE if (powder.get("fitted") or 0) > 1 else WIDTHS_LINE_ONE
        lines.append(word(widths).format(low=low, high=high, count=powder.get("fitted")))
    if said := structure_said(powder, word):
        lines.append(said)
    matched = [peak for peak in peaks if peak.get("phase")]
    if matched:
        ambiguous = sum(bool(peak.get("ambiguous") or peak.get("alternatives")) for peak in matched)
        lines.append(word(INDEXED_LINE).format(matched=len(matched), total=len(peaks), ambiguous=ambiguous))
        for name in dict.fromkeys(peak["phase"] for peak in matched):
            lines.append(f"{name} — " + "; ".join(
                f"{peak.get('hkl') or '?'} {format_number(peak['q'], value_only=True)} Å⁻¹"
                for peak in matched if peak["phase"] == name))
    elif report.get("phase_assignment"):
        lines.append(word(NOT_INDEXED))
    elif not said:  # a mesophase named by its ratios needs no crystal phase
        lines.append(word(NO_PHASES))
    return lines


__all__ = ["INDEXED_LINE", "NOT_INDEXED", "NO_PEAKS", "NO_PHASES", "PEAKS_LINE", "PEAKS_LINE_ONE", "POWDER",
           "POWDER_FOOTER", "WIDTHS_DECISION_ONE", "WIDTHS_LINE", "WIDTHS_LINE_ONE",
           "STRUCTURE_ITEM", "STRUCTURE_WHY", "is_powder", "powder_lines",
           "powder_resolution", "structure_said", "width_range", "POWDER_DECISION", "POWDER_WHY", "PowderProcedureMixin", "WIDTHS_DECISION", "WIDTHS_ITEM",
           "WIDTHS_WHY"]

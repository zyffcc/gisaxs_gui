"""The standard pipeline's report as Markdown: open questions first, then the numbers.

Written for people and for simple agents alike: every open question names the
option that answers it, every number comes from the tools, and every value
that is not available says why.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from src.gimap.shared.methods_text import methods_text
from src.gimap.shared.orientation_methods import orientation_methods_text
from src.gimap.shared.numbers import applied_angle, format_number, size_text as bound_size
from src.gimap.shared.orientation_notes import (
    coverage_warning, crystallinity_text, measured_f_text, one_direction_text, orientation_notes, two_directions_found,
    two_fit_line,
)

from ..domain import AT_EDGE
from .calibration_report import calibration_quality, calibration_rms, geometry_estimates
from .gisaxs_report import gisaxs_batch_table, gisaxs_sections
from .giwaxs_checks import peak_notes
from .giwaxs_summary import result_lines
from .peak_status import EMPTY, comparison_problem, no_detection, search_problem
from .pipeline_geometry import ROTATION_WHY, SEARCHED
from .pipeline_layers import layer_methods_text
from .pipeline_roll import incidence_lines
from .pipeline_crystal import compact_crystal
from .report_numbers import peak_shift, peak_value
from .pipeline_phases import orientation_checks_only, phase_sections, pole_line
from .report_table import batch_table, report_link, table_row
from .report_language import ENGLISH, heading as section
from .transmission_procedure import TRANSMISSION
from .powder_procedure import POWDER, POWDER_FOOTER, is_powder, powder_lines
from .run_record import mask_lines, record_lines

OPTION_FLAGS = {
    "calibration": "--calibration PATH",
    "standard": "--standard agbh|lab6|ceo2|lab6_ceo2|si|au|al2o3|cr2o3",
    "energy_kev": "--energy-kev E",
    "incidence_deg": "--incidence-deg A",
    "pixel_size_um": "--pixel-size-um P",
    "technique": "--technique giwaxs|gisaxs|saxs",
    "phase": "--phase FILE.cif",
    "critical_angle_deg": "--critical-angle-deg A",
    "particle_shape": "--shape sphere|upright-cylinder",
}
"""The command-line flag that answers an open question (``needs_attention[].option``; MCP: the argument of that name)."""


def compact_report(report: dict) -> dict:
    """The report without the full tables, the calibration record and the fitted arrays (kept in report.json)."""
    compact = {key: value for key, value in report.items() if key not in ("tables", "calibration", "reproduction")}
    fit = (compact.get("gisaxs") or {}).get("fit")
    if fit:
        compact["gisaxs"] = {**compact["gisaxs"], "fit": {
            key: value for key, value in fit.items() if key not in ("data", "best_curve", "curves", "native")}}
    if compact.get("peaks"):
        compact["peaks"] = [
            {**peak, "fit": {key: value for key, value in peak["fit"].items() if key not in ("x", "y", "sigma")}}
            if peak.get("fit") else peak for peak in compact["peaks"]
        ]
    if report.get("crystal_orientation"):
        compact["crystal_orientation"] = [compact_crystal(phase) for phase in report["crystal_orientation"]]
    return compact


FLAG_WORDS = {
    "at_edge": AT_EDGE,
    "resolution_limited": "narrower than 3 bins (its width is set by the binning)",
    "overlap": "overlaps a neighbouring peak",
    "poor_fit": ("shape misfit (χ²_r above 10): an asymmetric peak or an unresolved shoulder, which neither a Gaussian "
                 "nor a pseudo-Voigt on a line describes (with many counts a slight asymmetry is enough, as on the "
                 "strong rings of a calibrant); its position and width are approximate, its ± scaled by √χ²_r"),
}
"""A flag without a caveat in the words of the peak table (report.json keeps the flags themselves)."""
FITTED_WITH = ("fitted together with its neighbour at q = {q} Å⁻¹: their fit windows overlap, so the Gaussians share "
               "one line background")
"""The note under the peak table for a peak fitted together with its neighbours (Physics and Methods 7.4)."""
SIZE_ONLY_RINGS = ("size: the Scherrer size of the rings analysed (the peaks with the largest areas, without spikes, "
                   "halos, weak peaks, failed fits or peaks at the edge; a poor fit can be one); — for the other "
                   "peaks, whose size is not computed here. Analyze ▸ Fit Peaks in a Window gives L for any peak.")
"""The note under the peak table when only some peaks have a size (the rings analysed, Physics and Methods 7.8)."""
SIZE_ONLY_RINGS_AND_SECTORS = (
    "size: the Scherrer size of the rings analysed (the peaks with the largest areas, without spikes, halos, weak "
    "peaks, failed fits or peaks at the edge; a poor fit can be one) and of the peaks seen only on a sector curve; — "
    "for the other peaks, whose size is not computed here. Analyze ▸ Fit Peaks in a Window gives L for any peak.")
"""The same note when the table has peaks seen only on a sector curve (Physics and Methods 7.3)."""


def reliable_row(peak: dict) -> bool:
    """A peak row the analysis builds on: no caveat and not at the end of the data (``domain.reliable``)."""
    return not peak.get("caveat") and "at_edge" not in (peak.get("flags") or ())


def herman_texts(ring: dict, stat_label="stat", word=str) -> Optional[dict]:
    """Measured f with its statistical error, systematic limits and same-coverage reference."""
    if ring.get("herman") is None:
        return None

    return {"f": measured_f_text(ring["herman"], ring.get("herman_err"), ring.get("herman_systematic_range"),
                                 stat_label=stat_label, isotropic=ring.get("herman_isotropic"), word=word)}


def found_by_search(report: dict) -> Optional[dict]:
    """The decision that says the run's calibration was found by the automatic search (``decision``: its full
    path, ``why``: where it lies seen from the frame); ``None`` when the person named it or a profile was kept."""
    return next((item for item in report.get("decisions") or () if item.get("what") == SEARCHED), None)


HC_KEV_ANGSTROM = 12.398419843
"""E (keV) · λ (Å)."""


def _fixed(value, decimals):
    return "—" if value is None else f"{value:.{decimals}f}"


def _wavelength(geometry: dict) -> str:
    """λ (Å) to five significant digits, as the Methods text gives it (1.0332, not 1.03)."""
    value = geometry.get("wavelength_A")
    return f"{float(value):.5g}" if isinstance(value, (int, float)) and math.isfinite(value) else "—"


def _geometry_lines(report: dict) -> list[str]:
    geometry = report.get("geometry") or {}
    if not geometry.get("distance_mm"):
        return ["No geometry: nothing below is in q."]
    distance, centre = geometry_estimates(geometry, report.get("calibration"))
    lines = [
        f"- source: {geometry.get('source') or 'instrument profile'}",
        f"- distance {distance} mm, beam centre ({centre[0]}, {centre[1]}) px, λ {_wavelength(geometry)} Å"
        + ("" if report.get("procedure") == "transmission" else
           f", αi {applied_angle(geometry.get('incidence_deg'), report.get('incidence_measurement'))}°"),
    ]
    pixel, wavelength = geometry.get("pixel_size_um") or (), geometry.get("wavelength_A")
    original = (report.get("calibration") or {}).get("wavelength_angstrom")
    header = report.get("header_wavelength_A")
    if header and wavelength:
        lines.append(f"- file header λ {header:.7g} Å, used λ {wavelength:.7g} Å")
    if original and wavelength and not math.isclose(original, wavelength, rel_tol=1.e-9):
        lines.append(f"- calibration λ {original:.7g} Å, applied λ {wavelength:.7g} Å")
    lines.extend(incidence_lines(report))
    roll = report.get("sample_roll_measurement")
    if "sample_roll_deg" in geometry:
        lines.append(f"- sample roll ψ applied: {applied_angle(geometry['sample_roll_deg'], roll)}°")
    if roll:
        second = roll.get("symmetry_feature") or ("specular rod" if report.get("procedure") == "gisaxs" else "ring symmetry")
        for label, estimate in (("horizon", roll.get("horizon")), (second, roll.get("symmetry"))):
            value = (format_number(estimate["deg"], estimate["error_deg"]) + "°"
                     if estimate and estimate.get("deg") is not None else "unresolved")
            lines.append(f"  - ψ from the {label}: {value}")
        if roll.get("deg") is not None:  # (an automatic one within its errors of 0° is not applied: said)
            kept = (" (not significant: ψ = 0° applied)" if roll.get("origin") == "automatic"
                    and roll.get("significant") is False and not geometry.get("sample_roll_deg") else "")
            lines.append(f"  - selected estimate of ψ ({roll['method']}): "
                         f"{format_number(roll['deg'], roll['error_deg'])}°{kept}")
        else:
            lines.append(f"  - estimate: {roll['method']}")
    if len(pixel) == 2 and pixel[0] and wavelength:
        size = format_number(pixel[0]) if pixel[0] == pixel[1] else f"{format_number(pixel[0])} × {format_number(pixel[1])}"
        lines.append(f"- pixel size {size} µm, energy {HC_KEV_ANGSTROM / float(wavelength):.5g} keV "
                     "(from λ; the beam centre is the one q was computed with, after any refinement below)")
    flat = geometry.get("flat_detector")
    rotations = geometry.get("rotations_deg") or ()
    if any(rotations) and not flat:
        lines.append(f"- detector tilt {format_number(geometry.get('tilt_deg'))}° (rot1, rot2, rot3 = "
                     + ", ".join(format_number(value) for value in rotations) + "°), part of the geometry")
    if flat:  # a .poni tilt the flat geometry leaves out (Needs attention or Decisions says whether it matters)
        error = flat.get("q_error_max")
        lines.append(
            f"- detector tilt left out: {format_number(flat.get('dropped_tilt_deg'))}° (GIMaP's detector is flat and "
            f"perpendicular to the beam); |q| off by up to {'—' if error is None else format_number(100 * error, digits=2)} % "
            "over the valid detector area"
        )
        rotation = flat.get("dropped_beam_axis_rotation_deg")
        if rotation:
            lines.append("- " + ROTATION_WHY.format(rotation=format_number(rotation)))
    searched = found_by_search(report)
    if searched:  # nobody named it: the quality below says it fits its own standard, not whose measurement it is
        lines.insert(1, f"- found by the automatic search, named by nobody: `{searched['decision']}` ({searched['why']})")
    quality = report.get("calibration_quality")
    if quality:
        lines.append(f"- quality: {quality.get('assessment')}")
        residual = calibration_rms(quality)
        if residual:
            lines.append(f"- {residual}")
        confirmed = str(quality.get("assessment", "")).startswith("good") and quality.get("lines_checked")
        for warning in quality.get("warnings") or ():
            # The fit engine's warnings predate the line check; when the lines confirm the q scale, say so.
            lines.append(f"- note: {warning} (the line check above confirms the q scale)" if confirmed else f"- warning: {warning}")
    return lines


def _peak_table(peaks: list[dict], orientation: bool = True) -> list[str]:
    """``orientation``: with the in-/out-of-plane column (not for powder rings in transmission: no surface normal)."""
    if not peaks:
        return ["No peak found."]
    lines = [
        "| q (Å⁻¹) | d (Å) | FWHM (Å⁻¹) | SNR | in-/out-of-plane | size (nm) | notes |",
        "|---|---|---|---|---|---|---|",
    ] if orientation else [
        "| q (Å⁻¹) | d (Å) | FWHM (Å⁻¹) | SNR | size (nm) | notes |",
        "|---|---|---|---|---|---|",
    ]
    notes = []
    for peak in peaks:
        size = peak.get("size_nm")
        size_text = "—" if size is None else bound_size(size, peak.get("size_err_nm"), peak.get("size_is_lower_bound"),
                                                         compact=True)
        if size is None and peak.get("size_note"):
            size_text = "n/a"
        flags = "; ".join(FLAG_WORDS.get(flag, flag) for flag in peak.get("flags") or () if flag in FLAG_WORDS)
        cells = [peak_value(peak, key, compact=True) for key in ("q", "d_A", "fwhm")]
        caveat = "; ".join(filter(None, (peak.get("caveat"), flags,
                                         *(text.format(**values) for text, values in peak_notes(peak)))))
        cells += [format_number(peak.get("snr")), *([peak.get("orientation") or "—"] if orientation else []),
                  size_text, caveat]
        lines.append(table_row(cells, notes, move_columns=(6, 4) if orientation else (5,)))
    notes += [
        f"- q = {peak_value(peak, 'q', value_only=True)}: {peak['size_note']}" for peak in peaks if peak.get("size_note")
    ]
    if any(peak.get("size_nm") is None and not peak.get("size_note") for peak in peaks):
        sectors = any(peak.get("seen_in") for peak in peaks)
        notes.append(f"- {SIZE_ONLY_RINGS_AND_SECTORS if sectors else SIZE_ONLY_RINGS}")
    notes += [
        f"- q = {peak_value(peak, 'q', value_only=True)}: {FITTED_WITH.format(q=', '.join(f'{q:.4g}' for q in peak['fitted_with']))}"
        for peak in peaks if peak.get("fitted_with")
    ]
    return lines + ([""] + notes if notes else [])


def _ring_lines(rings: list[dict]) -> list[str]:
    if not rings:
        return ["No ring analysed."]
    lines = []
    for ring in rings:
        head = f"- q ≈ {format_number(ring.get('q'))} Å⁻¹, |χ| coverage {_fixed(ring.get('coverage'), 2)}: "
        texts = herman_texts(ring)
        pole = ring.get("pole_figure") or {}
        warning = coverage_warning(pole.get("systematics") or {}, pole=pole) if texts else ""
        if warning:
            lines.append(head + warning)
            head = "  - "
        if pole.get("quality_reasons") and not warning:
            head += "pole fit not determined. "
        if texts is None:
            lines.append(head + (ring.get("reason") or ring.get("texture") or "no result"))
            crystallinity = crystallinity_text(pole.get("relative_crystallinity")) if pole.get("ring_not_determined") else ""
            if crystallinity:
                lines.append(f"  - {crystallinity}.")
        elif pole.get("quality_reasons") or warning:
            lines.append(head + f"Measured f = {texts['f']}")
        else:
            lines.append(head + f"f = {texts['f']} — {ring.get('texture')}")
        if pole and pole.get("ok") and two_directions_found(pole.get("systematics")):
            systematics = pole.get("systematics")
            lines.append("  - " + one_direction_text(", ".join(pole.get("quality_reasons") or ())))
            lines.append(f"  - {two_fit_line(systematics)}")
        elif pole:
            lines.append(f"  - {pole_line(pole)}")
            systematics = pole.get("systematics") or {}
            if systematics:
                source = systematics["background_rule"]
                lines.append(f"  - Systematic range at 0.5, 1 and 2 times the exit-angle threshold, "
                             f"with b = {format_number(pole['background'], systematics['background_step'])} ({source}).")
                if "horizon_fraction" in systematics:
                    fractions = sorted({s["horizon_fraction"] for s in systematics["scenarios"]})
                    lines.append("  - Horizon intensity thresholds tested: "
                                 + ", ".join(f"{fraction:.0%}" for fraction in fractions) + " of the median.")
                if systematics.get("model_fill_allowed", True):
                    lines.append("  - The range includes model fills with one propagated fit σ where available.")
            if systematics.get("incomplete"):
                lines.append("  - Partial systematic range. Some cut, background or wedge-fill estimates are unavailable.")
        lines.extend("  - " + note for note in orientation_notes(ring.get("orientation_settings") or {},
                                                                 pole.get("systematics") or {}))
        for note in ring.get("notes") or ():
            if any(word in note for word in RING_NOTES_SHOWN):
                lines.append(f"  - {note}")
    return lines


RING_NOTES_SHOWN = ("missing wedge", "shadowed", "next to the sample horizon", "Without those bins")
"""The notes of a ring report.md lists under it (all are in report.json)."""


def _hints_title(report: dict) -> str:
    search = report.get("peak_search") or {}
    if search.get("truncated"):
        return (f"Series hints (reliable peaks among the {search.get('max_peaks')} most prominent of "
                f"{search.get('candidates')} candidates only)")
    return "Series hints (reliable peaks only)"


NOTHING_TO_ANSWER = ("None: no question only you can answer. Warnings on single results (a peak, a ring) are beside "
                     "them; the defaults taken are under Decisions.")


def pipeline_markdown(report: dict, *, title: Optional[str] = None, language: str = ENGLISH, summary_word=str) -> str:
    frame = report.get("frame") or ""
    name = title or Path(frame).name or "frame"
    attention = report.get("needs_attention") or []
    state = "OK" if report.get("ok") and not attention else (
        ("COMPLETED, NEEDS INPUT" if report.get("ok") else "NEEDS INPUT") if attention else "FAILED")
    if orientation_checks_only(report):
        state = "COMPLETED WITH CHECKS"
    if report.get("failed"):  # ended early (the frame changed, the file could not be read): its point says why
        state = "FAILED"
    gisaxs = report.get("procedure") == "gisaxs"
    powder = is_powder(report)
    transmission = report.get("procedure") == TRANSMISSION and not powder
    undecided = _no_technique(report)
    heading = "GISAXS" if gisaxs else (BATCH_HEADINGS[POWDER] if powder else "SAXS" if transmission else (
        "GIMaP" if undecided else "GIWAXS"))
    lines = [f"# {heading} — {name}", "", f"Status: **{state}**  ", f"File: `{frame}`", ""]
    if report.get("ok") and transmission:
        lines += [section(MODEL_FREE_HEADING, language), "", *model_free_lines(report), ""]
    elif report.get("ok") and powder:
        lines += [section("Result summary", language), "", *("- " + line for line in powder_lines(report, summary_word)), ""]
    elif report.get("ok") and not gisaxs and report.get("procedure") != "geometry":
        lines += [section("Result summary", language), "", *("- " + line for line in result_lines(report, summary_word)), ""]
    if attention:
        heading = "Needs attention (answer, then run again)"
        if orientation_checks_only(report):
            orientation = all(item.get("item") in {"orientation factor", "pole figure", "film absorption"}
                              for item in attention)
            heading = "Orientation checks" if orientation else "Checks of the results"
        lines += [section(heading, language), ""]
        for number, item in enumerate(attention, 1):
            option = OPTION_FLAGS.get(item.get("option") or "", "")
            fix = f" → `{option}`" if option else ""
            lines.append(f"{number}. **{item['item']}** — {item['why']}{fix}  ")
            lines.append(f"   {item.get('hint', '')}")
        lines.append("")
    elif report.get("ok") and not report.get("failed"):  # said, so that a reader knows it was looked at
        lines += [section("Needs attention (answer, then run again)", language), "", NOTHING_TO_ANSWER, ""]
    frames = report.get("frames") or {}
    lines += [section("Geometry", language), "", *_geometry_lines(report), ""]
    if report.get("mask") is not None:
        lines += [section("Mask", language), "", *mask_lines(report["mask"]), ""]
    if record_lines(report):  # the release, the input by SHA-256, the calibration's file and profile, the corrections
        lines += [section("Record", language), "", *record_lines(report), ""]
    methods = methods_text(report.get("analysis_record") or {}) if report.get("ok") else ""
    if methods:  # a paragraph for a paper's Methods, from the frame's record (``shared/methods_text``)
        orientation = orientation_methods_text(report.get("crystal_orientation") or [])
        layers = layer_methods_text(report.get("layer_periods") or [])
        fitted = str(((report.get("gisaxs") or {}).get("fit") or {}).get("methods") or "") if gisaxs else ""
        lines += [section("Methods", language), "", methods, "", *([orientation, ""] if orientation else []),
                  *([layers, ""] if layers else []), *([fitted, ""] if fitted else [])]
    if frames.get("total") and frames["total"] > 1:
        lines += [
            section("Frames", language), "",
            f"- series of {frames['total']} frames; analysed from frame {frames.get('first')}, "
            f"{frames.get('summed')} summed", "",
        ]
    if report.get("ok") and gisaxs:
        lines += gisaxs_sections(report, language)
    elif report.get("ok") and (powder or report.get("procedure") not in ("geometry", TRANSMISSION)):
        note = search_problem(report, summary_word) or (summary_word(EMPTY) if no_detection(report) else "")
        rows = [note] if note else _peak_table(report.get("peaks") or [], orientation=not powder)
        lines += [section("Peaks (radial I(q))", language), "", *rows, ""]
        search = report.get("peak_search") or {}
        if search.get("truncated"):
            lines += [f"The {search.get('max_peaks')} most prominent of {search.get('candidates')} candidate peaks "
                      f"were fitted; {len([row for row in report.get('peaks') or [] if not row.get('seen_in')])} of "
                      "them gave a peak and are in the table (see "
                      "Decisions: peak search).", ""]
        layers = report.get("layer_periods") or []
        lines += [f"Layer period: {layer['text']}" for layer in layers] + ([""] if layers else [])
        hints = list(report.get("series_hints") or [])
        if hints:
            lines += [_hints_title(report) + ": " + "; ".join(hints), ""]
        lines += phase_sections(report, language, summary_word)
        if not powder:  # a powder in transmission has no surface normal to orient to
            lines += [section("Ring orientation", language), "", *_ring_lines(report.get("rings") or []), ""]
    lines += [section("Decisions", language), ""]
    lines += [f"- **{item['what']}**: {item['decision']} — {item['why']}" for item in report.get("decisions") or []]
    lines += ["", section("Steps", language), ""]
    lines += [
        f"{number}. `{step['tool']}` {'ERROR ' if step.get('error') else ''}{step.get('summary', '')}"
        for number, step in enumerate(report.get("steps") or [], 1)
    ]
    if not undecided:
        lines += ["", (
            "q in Å⁻¹, sizes and distances in nm. Predict parameters reports the solution with the largest "
            "comparison weight among the solutions tried." if gisaxs else MODEL_FREE_FOOTER if transmission else
            summary_word(POWDER_FOOTER) if powder else "Sizes are Scherrer lower bounds (no instrumental width subtracted). " + (
                "Phases: the nearest reflection of the phases given (Phase assignment)." if report.get("phase_assignment")
                else "Phases are not assigned: name the material to compare q with known lines.")
        )]
    return "\n".join(lines) + "\n"


BATCH_HEADINGS = {"giwaxs": "GIWAXS", "gisaxs": "GISAXS", TRANSMISSION: "SAXS", POWDER: "Powder rings (transmission)"}
MODEL_FREE_HEADING = "Without a model: full-ring I(q)"
MODEL_FREE_MARKS = {"ok": "✓", "check": "!", "none": "—", "partial": "≈"}
"""The marks of Analyze ▸ Results: usable as it is, needs a look, nothing applies, a range."""
MODEL_FREE_FOOTER = ("q in Å⁻¹, lengths in nm. These numbers need no particle model (Physics and Methods 6.12); "
                     "Send to Fitting takes the I(q) curve to fit one.")


SHORT_ENDS = (": ", " (", ", where", " — ", " at q*", " over ", "; ")
"""Where the value of a row of the numbers without a model ends and its explanation begins (a batch table's cell)."""


def short_value(text: str) -> str:
    """``6.47 ± 0.03 nm`` of ``6.47 ± 0.03 nm (…)``; ``not determined`` of ``not determined: …``."""
    ends = [index for index in (text.find(end) for end in SHORT_ENDS) if index > 0]
    return text[:min(ends)] if ends else text


def model_free_lines(report: dict) -> list[str]:
    """The rows of a transmission run's numbers without a model: mark, name, value and how it was found."""
    found = report.get("transmission") or {}
    rows = found.get("rows") or []
    if not rows:
        return [f"none: {found.get('why') or 'the run did not reach them'}"]
    lines = []
    for row in rows:
        detail = row.get("tip") or ""
        if row.get("mark") != "ok" and row.get("next"):
            detail = f"{detail} Next: {row['next']}".strip()
        mark = MODEL_FREE_MARKS.get(row.get("mark"), "")
        lines.append(f"- {mark} **{row['name']}**: {row['text']}" + (f" — {detail}" if detail else ""))
    return lines


def _no_technique(report: dict) -> bool:
    """Neither procedure ran: the run ended at the frame itself (not read, not open) or at the geometry (none
    found, declined, stopped there) — also when a technique was asked for, since ``procedure`` is "giwaxs"
    until one starts. Such a report is titled "GIMaP", not "GIWAXS". A procedure that started has its
    ``technique`` decision, written before its first step."""
    if report.get("ok") or report.get("procedure") == "geometry":
        return False
    decided = [item for item in report.get("decisions") or () if item.get("what") == "technique"]
    return not decided or decided[-1].get("decision") == "none"


SAME_Q = 0.003
"""Relative q difference within which peaks of different frames count as the same line."""


def _frames_text(report: dict) -> str:
    frames = report.get("frames") or {}
    total, first, summed = frames.get("total"), frames.get("first"), frames.get("summed")
    if not total or total <= 1 or first is None:
        return "1"
    summed = summed or 1
    return f"{first}–{first + summed - 1} of {total}" if summed > 1 else f"{first} of {total}"


def common_peaks(reports: list[dict]) -> list[dict]:
    """Peaks of the first frame found at the same q (±0.3 %) in every other frame."""
    analysed = [report for report in reports if report.get("ok")]
    if len(analysed) < 2:
        return []
    shared = []
    for peak in analysed[0].get("peaks") or []:
        q = peak.get("q")
        if q and all(any(abs(other["q"] - q) <= SAME_Q * q for other in report.get("peaks") or []) for report in analysed[1:]):
            shared.append(peak)
    return shared


def technique_run(report: dict) -> Optional[str]:
    """``"giwaxs"``, ``"gisaxs"``, ``"transmission"`` or ``"powder"`` (powder rings in transmission): the procedure that
    ran on a frame; ``None`` when none did
    (the frame was not read, there was no geometry to tell the technique from, or only the geometry was looked
    for)."""
    if report.get("error") or report.get("procedure") == "geometry" or _no_technique(report):
        return None
    if is_powder(report):
        return POWDER
    procedure = report.get("procedure")
    return procedure if procedure in ("gisaxs", TRANSMISSION) else "giwaxs"


def _state(report: dict) -> str:
    attention = report.get("needs_attention") or []
    if report.get("error"):
        return f"error: {report['error']}"
    if report.get("failed"):
        return f"failed: {report['failed']}"
    if orientation_checks_only(report):
        return "completed with checks"
    # (completed: what it asks is in the open questions beside it; "completed, needs input" pushed the values of the
    # row into notes under the table)
    return "OK" if report.get("ok") and not attention else (
        ("completed" if report.get("ok") else "needs input") if attention else "failed")


def _asked(report: dict) -> str:
    return ", ".join(item["item"] for item in report.get("needs_attention") or []) or "—"


def frame_labels(reports: list[dict]) -> dict[int, str]:
    """What each report's frame is called in a summary (by ``id(report)``): its file name, and with its output
    folder when several frames of the batch have that name (reports without a folder of their own keep the name)."""
    names = [Path(report.get("frame") or "").name for report in reports]
    return {
        id(report): f"{name} ({report['folder']})" if names.count(name) > 1 and report.get("folder") else name
        for report, name in zip(reports, names)
    }


def _giwaxs_batch_table(reports: list[dict], labels: dict[int, str], link_ids, orientation: bool = True) -> list[str]:
    """``orientation``: with the Hermans f of the rings analysed (not for powder rings in transmission)."""
    headers = ["frame", "status", "frames", "geometry", "peaks q (Å⁻¹)", "ring f", "open questions"]
    rows = []
    for report in reports:
        peaks = ", ".join(
            peak_value(peak, "q", value_only=True) + ("" if reliable_row(peak) else "*") for peak in report.get("peaks") or [] if peak.get("q")
        ) or "—"
        rings = "; ".join(
            f"{ring['q']:.3g}: {herman_texts(ring)['f']}" for ring in report.get("rings") or [] if ring.get("herman") is not None
        ) or "—"
        rows.append([labels[id(report)], _state(report), _frames_text(report),
                     (report.get("geometry") or {}).get("source") or "—", peaks, rings, _asked(report)])
    if not orientation:
        headers, rows = headers[:5] + headers[6:], [row[:5] + row[6:] for row in rows]
    lines = batch_table(headers, reports, rows, move_columns=(3, 4, 5, 6) if orientation else (3, 4, 5),
                        link_ids=link_ids)
    lines += ["", "Peaks marked * have a caveat (spike, halo, failed fit or weak) or lie at the end of the data: see that "
              "frame's report.md.", ""]
    cut = [report for report in reports if (report.get("peak_search") or {}).get("truncated")]
    if cut:
        lines += [
            "Peak lists cut at the cap (the most prominent candidates fitted; their series hints use these only): "
            + ", ".join(f"{labels[id(report)]} ({report['peak_search'].get('max_peaks')} of "
                        f"{report['peak_search'].get('candidates')})" for report in cut)
            + ". `--max-peaks N` fits more.", "",
        ]
    shared = common_peaks(reports)
    if shared:
        listed = ", ".join(peak_value(peak, "q", value_only=True) + (f" ({peak['caveat'].split(':')[0]})" if peak.get("caveat") else "") for peak in shared)
        lines += [
            f"Lines at the same q (±{SAME_Q:.1%}) in every frame: {listed}. A line every sample shares is "
            "either a common phase or instrumental (a window, the substrate, hot pixels): compare with the "
            "calibration image or an empty substrate before interpreting it.",
            "",
        ]
    return lines


def _transmission_batch_table(reports: list[dict], labels: dict[int, str], link_ids) -> list[str]:
    """Frames of SAXS in transmission: the numbers without a model, each with its mark."""
    def value(report: dict, key: str) -> str:
        row = next((row for row in (report.get("transmission") or {}).get("rows") or () if row.get("key") == key), None)
        if row is None:
            return "—"
        return f"{MODEL_FREE_MARKS.get(row.get('mark'), '')} {row.get('short') or short_value(row['text'])}".strip()

    rows = ([labels[id(report)], _state(report), _frames_text(report), value(report, "rg"), value(report, "porod"),
             value(report, "spacing"), _asked(report)] for report in reports)
    return batch_table(["frame", "status", "frames", "R_g", "Porod p", "2π/q*", "open questions"], reports, rows,
                       move_columns=(6,), link_ids=link_ids) + [""]


def _unanalysed_table(reports: list[dict], labels: dict[int, str], link_ids) -> list[str]:
    """Frames no procedure ran on: why (the status) and what is asked."""
    rows = ([labels[id(report)], _state(report), (report.get("geometry") or {}).get("source") or "—", _asked(report)]
            for report in reports)
    return batch_table(["frame", "status", "geometry", "open questions"], reports, rows,
                       move_columns=(1, 2, 3), link_ids=link_ids) + [""]


def _searched_notes(reports: list[dict]) -> list[str]:
    """One line per calibration the automatic search found and a frame of the batch used (information only)."""
    found: dict[str, list[dict]] = {}
    for report in reports:
        searched = found_by_search(report)
        if searched:
            found.setdefault(searched["decision"], []).append(searched)
    return [line for path, uses in found.items() for line in (
        f"Calibration found by the automatic search, named by nobody: `{path}` ({uses[0]['why']}); the geometry of "
        f"{len(uses)} frame(s). `--calibration PATH` gives the one of the measurement instead.", "",
    )]


def batch_markdown(reports: list[dict], *, language: str = ENGLISH) -> str:
    """The frames of a batch in tables by the procedure that ran, the lines the GIWAXS frames share and the
    questions still open: every frame's, each with the frames that have it (frames asked the same thing in the
    same words share one line that names them all). Titled by what ran: GIWAXS, GISAXS, or GIMaP when both did or
    neither. A frame with a folder of its own (``report["folder"]``, relative to the summary) is linked."""
    labels = frame_labels(reports)
    link_ids = {id(report): number for number, report in enumerate(reports, 1)}
    groups: dict[Optional[str], list[dict]] = {"giwaxs": [], "gisaxs": [], TRANSMISSION: [], POWDER: [], None: []}
    for report in reports:
        groups[technique_run(report)].append(report)
    ran = [key for key in ("giwaxs", "gisaxs", TRANSMISSION, POWDER) if groups[key]]
    mixed = len(ran) >= 2
    if len(ran) == 1:  # one procedure: the frames it did not run on are rows of its table
        groups = {**groups, ran[0]: list(reports), None: []}
    heading = BATCH_HEADINGS[ran[0]] if len(ran) == 1 else "GIMaP"
    lines = [f"# {heading} — batch", "", f"{len(reports)} frame(s); each has its own report.md.", ""]
    if groups["giwaxs"]:
        lines += (["## GIWAXS", ""] if mixed else []) + _giwaxs_batch_table(groups["giwaxs"], labels, link_ids)
    if groups["gisaxs"]:
        table = gisaxs_batch_table(groups["gisaxs"], _state, labels, link_ids=link_ids)
        lines += (["## GISAXS", ""] if mixed else []) + table + [""]
    if groups[TRANSMISSION]:
        lines += (["## SAXS", ""] if mixed else []) + _transmission_batch_table(groups[TRANSMISSION], labels, link_ids)
    if groups[POWDER]:
        lines += ([f"## {BATCH_HEADINGS[POWDER]}", ""] if mixed else []) + _giwaxs_batch_table(
            groups[POWDER], labels, link_ids, orientation=False)
    if groups[None]:
        lines += ([section("Not analysed", language), ""] if mixed else []) + _unanalysed_table(groups[None], labels, link_ids)
    lines += _searched_notes(reports)
    questions: dict[tuple, tuple[dict, list[str]]] = {}  # the same question in the same words: one line, its frames
    for report in reports:
        for item in report.get("needs_attention") or []:
            key = (item["item"], item.get("why"), item.get("option"))
            questions.setdefault(key, (item, []))[1].append(labels[id(report)])
    if questions:
        lines += [section("Open questions", language), ""]
        for item, frames in questions.values():
            option = OPTION_FLAGS.get(item.get("option") or "", "")
            lines.append(f"- **{item['item']}** — {item['why']}" + (f" → `{option}`" if option else ""))
            if item.get("hint") and not option:  # the next step its report gives, for these frames
                lines.append(f"  - next step, for these frames only: {item['hint']}")
            lines.append(f"  - asked for: {', '.join(frames)}")
        lines.append("")
    return "\n".join(lines) + "\n"


SAME_LINE_FWHM = 0.5
"""Two peaks closer than this fraction of the wider one's FWHM are the same line (it may have moved)."""
NEARBY_Q = 0.01
"""A line gone and one new within this relative q are shown together: perhaps one line that moved."""


def series_changes(start: dict, end: dict, tolerance: float = SAME_Q, *, display=False) -> list[dict]:
    """How the lines change from the start to the end of a series, sorted by q.

    Only reliable peaks (``reliable_row``) count as present.  Two peaks are the same line when they are closer than
    half the wider one's FWHM (at least ``tolerance`` in relative q); one that moved further than
    ``tolerance`` is "shifted".  A weak (tentative) peak on the other side makes a line "grew" or
    "faded" rather than "appeared" or "disappeared"; a line gone next to a new one (within
    ``NEARBY_Q``) becomes one "moved?" row.  ``start`` / ``end``: "yes", "weak" or "—".
    With ``display=True``, q_text gives the q measurement in compact notation.
    """
    if comparison_problem(start, end):
        return []
    def pick(report: dict, weak: bool) -> list[dict]:
        return [
            peak for peak in report.get("peaks") or [] if peak.get("q")
            and (str(peak.get("caveat") or "").startswith("weak") if weak else reliable_row(peak))
        ]

    def nearest(peak: dict, others: list[dict]) -> Optional[dict]:
        def same(other: dict) -> bool:
            width = max(float(peak.get("fwhm") or 0.0), float(other.get("fwhm") or 0.0))
            return abs(other["q"] - peak["q"]) <= max(tolerance * peak["q"], SAME_LINE_FWHM * width)

        return min((other for other in others if same(other)), key=lambda other: abs(other["q"] - peak["q"]), default=None)

    first, last = pick(start, False), pick(end, False)
    rows, matched = [], []
    for peak in last:
        other = nearest(peak, [item for item in first if all(item is not used for used in matched)])
        if other is not None:
            matched.append(other)
            shift = peak["q"] - other["q"]
            change = "present at both"
            if abs(shift) > tolerance * peak["q"]:
                delta, percent = peak_shift(other, peak)
                change = f"shifted {delta} Å⁻¹ ({percent}) from {peak_value(other, 'q', compact=True)}"
            rows.append({"peak": peak, "start": "yes", "end": "yes", "change": change})
        elif nearest(peak, pick(start, True)) is not None:
            rows.append({"peak": peak, "start": "weak", "end": "yes", "change": "grew (weak at the start)"})
        else:
            rows.append({"peak": peak, "start": "—", "end": "yes", "change": "appeared"})
    for peak in first:
        if any(peak is used for used in matched):
            continue
        if nearest(peak, pick(end, True)) is not None:
            rows.append({"peak": peak, "start": "yes", "end": "weak", "change": "faded (weak at the end)"})
        else:
            rows.append({"peak": peak, "start": "yes", "end": "—", "change": "disappeared"})
    # A line that disappeared next to one that appeared: possibly one line that moved further than its width.
    gone = [row for row in rows if row["change"] == "disappeared"]
    for row in [row for row in rows if row["change"] == "appeared"]:
        peak = row["peak"]
        near = min(gone, key=lambda other: abs(other["peak"]["q"] - peak["q"]), default=None)
        if near is not None and abs(near["peak"]["q"] - peak["q"]) <= NEARBY_Q * peak["q"]:
            gone.remove(near)
            rows.remove(near)
            old = near["peak"]
            _, percent = peak_shift(old, peak)
            row.update(start="yes", change=(
                f"moved? {peak_value(old, 'q', compact=True)} → {peak_value(peak, 'q', compact=True)} ({percent}): "
                "one line shifting further than its width, or one line replacing another"
            ))
    for row in rows:
        peak = row.pop("peak")
        row["q"] = peak["q"]
        if display:
            row["q_text"] = peak_value(peak, "q", compact=True)
    return sorted(rows, key=lambda row: row["q"])


def series_markdown(start: dict, end: dict, *, language: str = ENGLISH) -> str:
    """The start-versus-end comparison of a series as a Markdown section (empty without both reports)."""
    if not start.get("ok") or not end.get("ok"):
        return ""
    if message := comparison_problem(start, end):
        return message + "\n"
    def frames(report: dict) -> str:
        info = report.get("frames") or {}
        first, summed = int(info.get("first") or 1), int(info.get("summed") or 1)
        return f"{first}–{first + summed - 1}"

    lines = [
        section("Start versus end of the series", language), "",
        f"Frames {frames(start)} compared with frames {frames(end)}. Reliable peaks only; peaks closer than "
        "half their width are the same line.", "",
        "| q (Å⁻¹) | at the start | at the end | change |", "|---|---|---|---|",
    ]
    notes = []
    for row in series_changes(start, end, display=True):
        lines.append(table_row([row["q_text"], row["start"], row["end"], row["change"]], notes, move_columns=(3,)))
    if notes:
        lines.extend(["", *notes])
    return "\n".join(lines) + "\n"


def peak_markers(report: dict) -> list[dict]:
    """The report's peaks as I(q) markers (``curve_png(markers=…)``): reliable ones and flagged ones."""
    return [
        {"q": peak["q"], "label": peak_value(peak, "q", value_only=True), "reliable": reliable_row(peak)}
        for peak in report.get("peaks") or () if peak.get("q")
    ]


def ring_overlays(report: dict) -> list[dict]:
    """The analysed rings of a report, to draw on the q map (``preview_png(rings=…)``)."""
    return [
        {"q": ring["q"], "shadowed": ring.get("shadowed") or (), "label": f"{ring['q']:.3g}"}
        for ring in report.get("rings") or () if ring.get("q")
    ]


__all__ = [
    "FITTED_WITH", "FLAG_WORDS", "MODEL_FREE_FOOTER", "MODEL_FREE_HEADING", "MODEL_FREE_MARKS", "model_free_lines", "short_value", "OPTION_FLAGS", "SAME_Q", "batch_markdown", "calibration_quality", "common_peaks",
    "compact_report", "found_by_search", "frame_labels", "herman_texts", "mask_lines", "peak_markers", "pipeline_markdown",
    "reliable_row", "report_link", "ring_overlays",
    "series_changes", "series_markdown", "technique_run",
]

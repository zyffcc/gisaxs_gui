"""The GIWAXS procedure's phase steps: the phases given, the assignment of the rings, the pole figure of each ring.

All three go through Analyze's Phases window (``AnalysisWorkbench.set_phases``, ``assign_peaks``, ``pole_figure``),
so the run reports the numbers the window shows. Without those methods (another workbench) nothing changes.
"""

from __future__ import annotations

import math
from typing import Optional

from src.gimap.shared.numbers import format_number
from src.gimap.shared.orientation_notes import (
    SHARE_RANGES, coverage_warning, crystallinity_text, measured_f_text, range_ends, refits_failed_text, share_range,
    share_text, two_directions_found, wide_range,
)
from src.gimap.shared.radial_peaks import orientation_peak_rows

from .pipeline_assignment import assignment_lines, assignment_text, axis_text
from .pipeline_cell import cell_lines
from .pipeline_crystal import crystal_lines
from .pipeline_progress import PipelineStopped
from .report_language import heading

POLE_MODEL = "gaussian"
POLE_RULE = (
    "A Gaussian in polar angle plus isotropic density is fitted to the measured bins after the exit-angle cut. "
    "The strongest maximum sets χ0 to 0° below 20° or 90° above 70°. Otherwise χ0 is fitted. "
    "The fitted f includes the model in the missing wedge. 1 − φ is conditional on the background b."
)
RANGE_RULE = ("Given as its systematic range when that is wider than 0.05: the measured χ range does not fix f more "
              "closely. The ring rows of the report name the settings at each end.")
POLE_NOT_DETERMINED = "q = {q} Å⁻¹: not determined ({reasons}); its width and oriented share are not given"
POLE_NEXT = ("f stands without the pole fit. For the width, fit the ring in Phases ▸ Pole Figure with another model "
             "(Gaussian mosaic, Maier–Saupe), or Crystal orientation (from phase), which allows two populations.")
"""Decisions when a ring's pole fit fails its quality criteria: its estimates are diagnostic, f comes from the
measured bins (Physics and Methods 7.11)."""
TWO_DECIDED = ("q = {q} Å⁻¹: two directions — {parallel} parallel to the substrate, {perpendicular} perpendicular, "
               "{random} random; BIC {gain} lower than with one direction")
TWO_RULE = ("Two directions are read when their model describes the ring (reduced χ² ≤ 5), each share is at least "
            "10 % and 3σ, and the BIC is lower by at least 10 than with one direction (Physics and Methods 7.11). The "
            "same pattern can be two reflections of one texture in this ring: Crystal orientation (from phase) tells "
            "them apart.")
CRYSTAL_HINT = ("Open Phases ▸ Pole Figure, choose Crystal orientation (from phase) and look at the ring with the "
                "largest reduced χ²: a reflection of another phase in its window or a background that changes with χ "
                "is not in the model.")
CRYSTAL_RANDOM_HINT = ("The rings are described as well without an oriented population: within these data the phase "
                       "may be randomly oriented. Phases ▸ Pole Figure ▸ Crystal orientation (from phase) shows the fit.")
CRYSTAL_RIVAL_HINT = ("Two orientations describe the rings about equally well. Phases ▸ Pole Figure ▸ Crystal "
                      "orientation (from phase) shows both; a ring of this phase at another q can tell them apart.")
CRYSTAL_UNDETERMINED = "Crystal orientation of {phase} not determined: {reasons}"
"""The open point of a phase whose crystal orientation is not determined (reasons joined by ", ")."""
CRYSTAL_HINTS = (("reduced χ²", CRYSTAL_HINT), ("isotropic", CRYSTAL_RANDOM_HINT),
                 ("three standard errors", CRYSTAL_RANDOM_HINT), ("competing orientation", CRYSTAL_RIVAL_HINT))
"""The next step for an undetermined crystal orientation, by the first of its reasons that has one."""


def crystal_hint(reasons) -> str:
    for reason in reasons:
        for words, hint in CRYSTAL_HINTS:
            if words in reason:
                return hint
    return "Inspect the assigned rings in Phases ▸ Pole Figure."


RESULT_CHECKS = {"orientation factor", "pole figure", "film absorption", "saturation", "peak edge", "refraction",
                 "distance from known peak", "crystal orientation", "beam stop", "Radius of gyration R_g",
                 "Porod exponent p", "Characteristic length 2π/q*", "Invariant Q (measured q)", "fit"}
"""Points that qualify results the run computed (it completed with checks); every other point asks for something. A
GISAXS ``fit`` point that asks a question (the particle shape) has an option and so still asks."""
OPTIONAL_ANSWERS = {"refraction"}
"""Result checks with a value the person may give (the critical angle), without which the results still stand."""


def orientation_checks_only(report: dict) -> bool:
    if not report.get("ok") or report.get("stopped") or report.get("failed"):
        return False
    points = report.get("needs_attention") or ()
    return bool(points and all(
        item.get("item") in RESULT_CHECKS and (not item.get("option") or item.get("item") in OPTIONAL_ANSWERS)
        for item in points))


def phase_sections(report, language, word=str):
    lines = []
    assignment = assignment_lines(report)
    if assignment:
        lines.extend([heading("Phase assignment", language), "", *assignment, ""])
    if report.get("cell_refinement"):
        lines.extend([heading("Refined unit cells", language), "", *cell_lines(report["cell_refinement"])])
    if report.get("crystal_orientation"):
        lines.extend([heading("Crystal orientation", language), "", *crystal_lines(report["crystal_orientation"], word)])
    return lines


def pole_direction(ring) -> Optional[float]:
    """χ0 of the automatic pole-figure fit from the highest maximum of the ring's I(χ) (``None``: fitted)."""
    maxima = getattr(ring, "maxima", None) or ()
    if not maxima:
        return 0.0
    top = float(maxima[0].get("chi", 0.0))
    return 0.0 if top < 20.0 else 90.0 if top > 70.0 else None


UNASSIGNED = "{n} clear peak(s) match none of the phases given: q = {q} Å⁻¹ (d = {d} Å)"
"""A phase matched some peaks and an unflagged peak is left: another phase, or an intermediate, may be there."""
UNASSIGNED_NEXT = ("Phases ▸ Rank Phases… ranks the CIF files of a folder against the peaks left unexplained; peaks at "
                   "q, 2q, 3q along the normal are the orders of one layer spacing.")
PHASE_SCALE = ("{phase} explains {own} at its own cell, but {n} peaks ({hkl} at q = {q} Å⁻¹) with every one of its "
               "d {change} % {direction}: an error of the sample–detector distance or the wavelength gives this, as "
               "does a lattice changed by the same factor (chance among the scales searched p = {p})")
"""A phase given that explains the peaks at one common scale of every d (``scale_matches``, Physics and Methods
7.10)."""
PHASE_SCALE_NEXT = ("Check the geometry before reading this as strain: Geometry… ▸ Distance from a known peak on a "
                    "reflection of the substrate or a calibrant, or a calibration image taken in the same set-up. "
                    "With the geometry checked, Phases ▸ Unit Cell refines the cell.")
EDITED_CELL = ("The cell of {phase} is edited from its CIF ({changes}) and indexes {n} peak(s): an error of the "
               "sample–detector distance or the wavelength moves every q the same way, as does a lattice changed by "
               "the same factor")
"""A phase whose cell was changed from its CIF's (a trial cell) indexes peaks: the change may be the geometry's."""
CELL_PARTS = (("a", "Å"), ("b", "Å"), ("c", "Å"), ("α", "°"), ("β", "°"), ("γ", "°"))
EDITED_NAME = ", cell edited: "
"""How Analyze names a phase with an edited cell (``PbTe, cell edited: a = 6.9 Å``): the point says the name once."""


def edited_cell_changes(phase: dict) -> str:
    """``a = b = c 6.462 → 6.91 Å (+6.9 %)``: the parameters of a phase record's cell that differ from its CIF's
    (``reference_cell``), equal changes named together; ``""`` when the cell is the CIF's."""
    groups: dict[tuple, list[str]] = {}
    for (name, unit), value, own in zip(CELL_PARTS, phase.get("cell") or (), phase.get("reference_cell") or ()):
        if value is None or own is None:
            continue
        value, own = float(value), float(own)
        if abs(value - own) > 1e-6 * max(abs(own), 1.0):
            groups.setdefault((own, value, unit), []).append(name)
    parts = []
    for (own, value, unit), names in groups.items():
        change = f" ({100.0 * (value / own - 1.0):+.1f} %)" if unit == "Å" and own > 0 else ""
        parts.append(f"{' = '.join(names)} {own:.6g} → {value:.6g} {unit}{change}")
    return "; ".join(parts)


ASSIGN_RULE = (
    "Nearest powder-ring position of the phases given ({phases}) within max(3 σ(q0), FWHM/2). "
    "Multiple reflection families in the window make the assignment ambiguous."
)


class PhaseStepsMixin:
    """Needs ``catalog``, ``options``, ``_run``, ``_decide`` and ``_attention`` (``StandardPipeline``)."""

    _assignment: Optional[dict] = None
    _crystal_orientation: Optional[list] = None
    _refined_cells: Optional[list] = None
    _scales: list = []
    _reported_pole: bool = False

    def _workbench_with(self, name: str):
        workbench = getattr(self.catalog, "workbench", None)
        return workbench if workbench is not None and hasattr(workbench, name) else None

    def _phases_given(self) -> None:
        """The phases of the options replace those of the Phases window (``--phase``)."""
        self._reported_pole = False
        self._assignment = None
        self._scales = []
        self._crystal_orientation = None
        self._refined_cells = None
        phases = tuple(getattr(self.options, "phases", ()) or ())
        workbench = self._workbench_with("set_phases")
        if not phases or workbench is None:
            return
        try:
            result = workbench.set_phases(list(phases))
        except (OSError, ValueError) as error:
            self._attention("phases", f"A phase could not be read: {error}.", "phase",
                            "Give a CIF with _cell_length_a, _b, _c (and its symmetry operations).")
            return
        names = ", ".join(phase.get("name", "?") for phase in (result or {}).get("phases") or ())
        self._decide("phases", names or "none", "given (--phase, phases=)")

    def _assign(self, search) -> None:
        workbench = self._workbench_with("assign_peaks")
        if workbench is None:
            return
        found = workbench.assign_peaks(orientation_peak_rows(search)) or {}
        if not found.get("phases"):
            return
        self._assignment = found
        items = found.get("assignments") or []
        assigned = [item for item in items if item.get("assigned")]
        missing = [format_number(item["q"], item.get("q_err"), value_only=True) for item in items if not item.get("assigned")]
        decision = f"{len(assigned)} of {len(items)} peaks: " + "; ".join(assignment_text(item) for item in assigned)
        if missing:
            decision += f"; not assigned: {', '.join(missing)}"
        measured = [peak for peak in search.peaks if peak.q]  # (as the assignment lists them: ``assign_peaks``)
        clear = [(item, peak) for item, peak in zip(items, measured)
                 if not item.get("assigned") and not peak.flags and math.isfinite(peak.q) and peak.q > 0]
        if assigned and clear:  # (no phase matched at all: the assignment's own line says so)
            q = ", ".join(format_number(item["q"], item.get("q_err"), value_only=True) for item, _ in clear)
            d = ", ".join(f"{2 * math.pi / peak.q:.3g}" for _, peak in clear)
            self._attention("unassigned peaks", UNASSIGNED.format(n=len(clear), q=q, d=d), None, UNASSIGNED_NEXT)
        self._phase_scales(found, search)
        for phase in found["phases"]:
            count = sum(item.get("phase") == phase.get("name") for item in assigned)
            if count and (changes := edited_cell_changes(phase)):
                name = str(phase.get("name") or "").split(EDITED_NAME)[0]
                self._attention("edited cell", EDITED_CELL.format(phase=name, changes=changes, n=count), None,
                                PHASE_SCALE_NEXT)
        names = ", ".join(phase.get("name", "?") for phase in found["phases"])
        incidence = (self.catalog.results.status or {}).get("incidence_measurement")
        axis = axis_text(found.get("q_axis") or {}, incidence)
        self._decide("phase assignment", decision, ASSIGN_RULE.format(phases=names) + " " + axis)

    def _phase_scales(self, found: dict, search) -> None:
        """A phase given that explains at most one peak at its own cell, tested at one common scale of every d."""
        self._scales = []
        workbench = self._workbench_with("phase_scales")
        if workbench is None or not getattr(search, "x_range", None):
            return
        items = found.get("assignments") or []
        counts = {phase.get("name"): 0 for phase in found.get("phases") or ()}
        for item in items:
            if item.get("assigned") and item.get("phase") in counts:
                counts[item["phase"]] += 1
        if not any(count <= 1 for count in counts.values()):
            return
        rows = orientation_peak_rows(search)
        for match in workbench.phase_scales(rows, search.x_range):
            own = counts.get(match["phase"])
            if own is None or own > 1:
                continue
            self._scales.append(match)
            change = 100.0 * match["relative_d"]
            q = ", ".join(f"{value:.4g}" for value in match["explained_q"])
            self._attention("phase scale", PHASE_SCALE.format(
                phase=match["phase"], own="no peak" if own == 0 else "one peak", n=len(match["explained_q"]),
                hkl=", ".join(match["hkl"]), q=q, change=f"{abs(change):.1f}",
                direction="larger" if change > 0 else "smaller", p=f"{match['corrected_probability']:.2g}"),
                None, PHASE_SCALE_NEXT)

    def _pole(self) -> None:
        ring = self.catalog.results.rings[-1]
        pole = ring.pole_figure
        if not pole:
            return
        if not self._reported_pole:
            self._decide("pole figure", "fitted for every analysed ring", POLE_RULE)
            self._reported_pole = True
        reasons = pole.get("quality_reasons") or []
        q = sum(ring.q_window) / 2
        limits = None if pole.get("ring_not_determined") else wide_range(pole.get("systematics") or {})
        if limits:  # the range is the answer: said in the ring's row, no point to check
            low, high = range_ends(limits)
            self._decide("orientation factor", f"q = {q:.4g} Å⁻¹: f between {low} and {high}", RANGE_RULE)
        two = (pole.get("systematics") or {}).get("two_directions") or {}
        if pole.get("ok") and two_directions_found(pole.get("systematics")):
            names = ("along_normal", "in_plane", "random")
            shares = {name: share_text(two.get(name), two.get(f"{name}_err"), two.get(f"{name}_range"))
                      for name in names}
            gain = two.get("bic_gain")
            decided = TWO_DECIDED.format(
                q=f"{q:.4g}", parallel=shares["along_normal"], perpendicular=shares["in_plane"],
                random=shares["random"], gain="—" if gain is None or not math.isfinite(gain) else f"{gain:.0f}")
            if any(share_range(two.get(f"{name}_range")) for name in names):
                decided += ". " + SHARE_RANGES
            failed = refits_failed_text(two)
            if failed:
                decided += (". " if not decided.endswith(".") else " ") + failed
            self._decide("pole figure", decided, TWO_RULE)
        elif reasons:  # its estimates are diagnostic and not reported, so nothing can be misread
            self._decide("pole figure", POLE_NOT_DETERMINED.format(q=f"{q:.4g}", reasons=", ".join(reasons)), POLE_NEXT)

    def _fit_crystal_orientation(self) -> None:
        workbench = self._workbench_with("crystal_orientation")
        if workbench is None or not self._assignment:
            return

        def check_cancel():
            if self.stop is not None and self.stop.is_set():
                raise PipelineStopped("crystal orientation")

        check_cancel()
        self.progress("Fitting crystal orientation")
        try:
            self._crystal_orientation = workbench.crystal_orientation(self._assignment, check_cancel)
        except ValueError as error:
            self._attention("crystal orientation", str(error), None, "Inspect the phases and ring assignments.")
            return
        for phase in self._crystal_orientation:
            if not phase["determined"]:
                self._attention("crystal orientation", CRYSTAL_UNDETERMINED.format(
                    phase=phase["phase"], reasons=", ".join(phase["reasons"])), None, crystal_hint(phase["reasons"]))

    def _refine_cells(self) -> None:
        workbench = self._workbench_with("refine_cells")
        if workbench is None or not self._assignment:
            return

        def check_cancel():
            if self.stop is not None and self.stop.is_set():
                raise PipelineStopped("cell refinement")

        check_cancel()
        self.progress("Refining unit cells")
        try:
            self._refined_cells = workbench.refine_cells(
                self._assignment, self._crystal_orientation or [], self.options.max_peaks, check_cancel)
        except ValueError as error:
            self._attention("cell refinement", str(error), None, "Inspect the phases and ring assignments.")

    def _phase_rows(self, report: dict) -> dict:
        """The assignment in the peak rows and the pole figures in the ring rows of ``report``."""
        if self._assignment:
            report["phase_assignment"] = dict(self._assignment)
            if self._scales:
                report["phase_scale"] = list(self._scales)
            if self._refined_cells is not None:
                report["cell_refinement"] = self._refined_cells
            if self._crystal_orientation is not None:
                report["crystal_orientation"] = self._crystal_orientation
            items = self._assignment.get("assignments") or []
            for row in report.get("peaks") or []:
                match = min(items, key=lambda item: abs(item["q"] - row.get("q", math.inf)), default=None)
                if match is not None and abs(match["q"] - row.get("q", math.inf)) < 1e-9 + 1e-6 * match["q"]:
                    row.update({key: match.get(key) for key in ("phase", "hkl", "q_hkl", "delta_q", "delta_sigma",
                                                                 "relative_d", "relative_d_reference", "ambiguous",
                                                                 "tolerance", "tentative")})
                    row["alternatives"] = match.get("alternatives") or []
        return report


def fit_ring_pole(workbench, ring, background=None) -> dict:
    """Use the Phases fit so the tool, automatic report and dialog share one set of numbers."""
    fit = getattr(workbench, "pole_figure", None)
    if fit is None:
        return {}
    try:
        record = fit(background=background, model=POLE_MODEL, chi0_deg=pole_direction(ring))
    except ValueError as error:
        record = {"ok": False, "message": str(error)}
    return pole_summary(record)


def ring_step_summary(q, ring):
    """Orientation result used in the tool response and the report's steps."""
    pole = ring.pole_figure
    verdict = (pole.get("ring_not_determined") or ("pole fit not determined" if pole.get("quality_reasons")
                                                   else ring.reason or ring.texture))
    if ring.herman is None:
        crystallinity = crystallinity_text(pole.get("relative_crystallinity")) if pole.get("ring_not_determined") else ""
        return f"q = {q:.3g}: {verdict}" + (f". {crystallinity}." if crystallinity else "")
    systematics = pole.get("systematics") or {}
    warning = coverage_warning(systematics, pole=pole)
    measured = measured_f_text(ring.herman, ring.herman_err, systematics.get("range"), isotropic=ring.herman_isotropic)
    crystallinity = crystallinity_text(pole.get("relative_crystallinity"))
    return (f"q = {q:.3g}: {warning or verdict.rstrip('.') + '.'} Measured f = {measured}"
            + (f". {crystallinity}." if crystallinity else ""))


POLE_FIT_KEYS = ("herman_measured", "herman_measured_err", "reduced_chi2", "reduced_chi2_statistical",
                 "relative_systematic_floor")
"""What a pole-figure record has from the fit and the measured f: none of it for a ring that is not there."""


def pole_summary(record: dict) -> dict:
    """The values of a pole-figure record a report keeps (full precision). A ring that does not stand above the
    background (``ring_not_determined``, Analyze's test) keeps rDoC, measured only, and the settings: no f, systematic
    range or pole fit (Physics and Methods 7.7, 11.19)."""
    missing = record.get("ring_not_determined")
    values, errors = ({}, {}) if missing else (record.get("values") or {}, record.get("errors") or {})
    keys = ("oriented_fraction", "fwhm_deg", "chi0_deg", "herman", "herman_oriented", "order_2d")
    summary = {"ok": bool(record.get("ok")) and not missing, "model": record.get("model"),
               "message": missing or record.get("message") or ""}
    for key in keys:
        if key in values:
            summary[key] = values[key]
            summary[f"{key}_err"] = errors.get(key)
    for key in ("herman_measured", "herman_measured_err", "herman_isotropic", "reduced_chi2", "reduced_chi2_statistical",
                "relative_systematic_floor", "points", "weighted_coverage", "fitted_up_to_chi_deg", "lorentz_corrected_input"):
        summary[key] = None if missing and key in POLE_FIT_KEYS else record.get(key)
    summary["at_bound"] = [] if missing else list(record.get("at_bound") or ())
    summary["fixed"] = [] if missing else list(record.get("fixed") or ())
    summary["quality_reasons"] = [] if missing else list(record.get("quality_reasons") or ())
    if not missing and not summary["ok"] and not summary["quality_reasons"]:
        summary["quality_reasons"].append(summary["message"] or "fit did not converge")
    for key in ("systematics", "converged", "min_exit_deg", "exit_angle_source", "polarization",
                "polarization_source", "polarization_line", "tilt_solid_angle", "relative_crystallinity",
                "ring_excess", "ring_not_determined"):
        if key in record and not (missing and key in ("systematics", "converged")):
            summary[key] = record[key]
    if missing and summary.get("relative_crystallinity"):  # no pole fit to fill the unmeasured χ
        summary["relative_crystallinity"] = {**summary["relative_crystallinity"], "filled": None, "filled_share": None}
    background = record.get("background")
    summary["background"] = background.get("value") if isinstance(background, dict) else background
    if isinstance(background, dict) and background.get("herman_measured_constant") is not None:
        summary["herman_constant_background"] = background["herman_measured_constant"]
    return summary


def pole_estimate(pole: dict, key: str, unit: str = "") -> str:
    """A pole-fit value with its error and unit, or "… (set)" for a parameter the fit held (a set direction)."""
    if key in (pole.get("fixed") or ()) and pole.get(key) is not None:
        return f"{float(pole[key]):g}{unit} (set)"
    return format_number(pole.get(key), pole.get(f"{key}_err")) + unit


def pole_line(pole: dict) -> str:
    """One line beside the measured f, with a verdict on the fit before its estimates."""
    reasons = pole.get("quality_reasons") or []
    lead = ("not determined (" + ", ".join(reasons) + "). " if reasons else "")
    if not pole.get("ok"):
        return "pole figure: " + (lead.rstrip() or "not determined")

    return (f"pole figure (Gaussian + isotropic): {lead}f = {pole_estimate(pole, 'herman')}, "
            f"oriented fraction 1 − φ = {pole_estimate(pole, 'oriented_fraction')}, "
            f"FWHM {pole_estimate(pole, 'fwhm_deg', '°')}, χ0 = {pole_estimate(pole, 'chi0_deg', '°')}, "
            f"χ²_red = {format_number(pole.get('reduced_chi2'))}. "
            "1 − φ is conditional on the background b.")


__all__ = ["PhaseStepsMixin", "assignment_lines", "assignment_text", "orientation_checks_only", "pole_direction", "pole_line", "pole_summary"]

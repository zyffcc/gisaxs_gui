"""The GISAXS results of the automatic analysis: the cut and its halves, the length scale 2π/q*, the fit.

The fit (Predict parameters) is shown as a plot (the curve that was fitted and the solution selected in
the table) and a table of the solutions, most probable first, with their probability; the one the run
reports (the most probable) is selected first and the values at a bound of their range are named under
the table; **Fit details** (closed until opened) give every number of the selected solution with its
intervals and how it was fitted, and open it in Fitting. The curve, the fitted curve and the table can be
saved, and the prepared curve opened in Fitting to refine it with a chosen model.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QPushButton, QToolButton, QVBoxLayout, QWidget

from src.gimap.app.presentation.components import AdvancedSection, CurvePlot, FlowLayout
from src.gimap.app.presentation.i18n import current_language, tr, trf
from src.gimap.shared import fit_names
from src.gimap.shared.mesophase_text import SUBSCRIPTS
from src.gimap.shared.numbers import format_number
from src.gimap.shared.export_text import export_text

from ..application import (
    bound_phrases,
    chosen_solution,
    cut_spans,
    fit_curve_table,
    fit_on,
    fit_solutions_csv,
    pixel_span,
    probability,
    rivals,
)
from ..application.report_numbers import gisaxs_chi2, spacing_number
from ..application.gisaxs_report import FORM_FACTOR_LINE, OUTER_LINE
from ..application.gisaxs_choice import (
    chance, component_estimate, component_number, model_probability, no_measurement, population_values,
    radius_error, undetermined_values,
    undecided_values, weight_text,
)
from ..application.operations import halves_label
from .guided_details import SolutionDetails, candidate_row
from .guided_glance import ORDERED_NOT_FITTED, ORDERED_NOT_FITTED_TIP, RINGS_NOT_FITTED, RINGS_NOT_FITTED_TIP
from .guided_populations import (OPEN_DETAIL, SHARE_NAME, population_text, scattered, share_percent,
                                 tentative_text)
from .guided_text import GOOD, NOTE, WARN, ask_save_path, badge, label, listed, save_failed_toast, saved_toast, table
from .guided_words import parts, words

ABOVE_ANY_BADGE = ("At the brightest row beside the specular rod (αf = {alpha}°), rows {rows}: above the "
                   "critical angle of any material, so no Yoneda band. Check the beam centre and αi.")
NM_PER_A = 10.0
LOGNORMAL_TIP = ("σR/R of this solution ended at its upper bound. Open it in Fitting with its sizes as a log-normal by "
                 "number of the same mean and spread by number, and refine it there; Fitting reports R as the median by "
                 "number, with the means beside it.")
FIT_PLOT_HEIGHT = 300
COLUMNS = (("R", "R (nm)"), ("h", "h (nm)"), ("D", "D (nm)"))
FIT_HEADERS = (("model", "The particles of the solution: one or two populations; (S): with a paracrystal distance D. "
                          "⚠: a warning of the fit. A value marked ⚠ ended on a bound of its range (listed under the "
                          "table) or a second search of the same model places it elsewhere (Needs attention): the "
                          "curve does not determine it. Fit details below: every parameter."),
               ("p", "p is the posterior probability of this solution among the compositions tried. The most probable "
                     "solution is listed first. A model's probability is the sum of the probabilities of its solutions."),
               ("R", "R (nm): the particle radius of every population, in the order of the radii."),
               ("h", "h (nm): the cylinder height of every population, in the order of the radii (– for a sphere)."),
               ("D", "D (nm): the paracrystal distance of every population, in the order of the radii (– without a "
                     "paracrystal)."),
               ("χ²ᵣ", fit_names.CHI2_DEFINITION))
"""The fit table's columns: short, so it fits the Results tab (the unit in the tooltip and the line under it; the
model names in it are names, never translated). R, h and D are of every population, in the order of the radii
(“3.06 / 6.02”; Fit details: every value)."""
FIT_COPY_HEADERS = ("model", "probability", "R (nm)", "h (nm)", "D (nm)", "χ²ᵣ")
"""The fit table's columns with their units, for copied rows."""
DETAILS = (("R", "R", " nm"), ("sigma_R", "σR/R", ""), ("h", "h", " nm"), ("sigma_h", "σh/h", ""), ("D", "D", " nm"),
           ("sigma_nn", "σnn/D", ""), ("sigma_D", "σD/D", ""), ("weight", "weight", ""))
"""The values of a solution in its tooltip: the disorder of D as σnn/D, Fitting's and the report's name for it (σD/D
only in a record without it)."""


def shown_value(component: dict, key: str) -> bool:
    """Whether a value of ``DETAILS`` is given for ``component``: σD/D = σnn/D / √(2π) only without σnn/D."""
    return component.get(key) is not None and not (key == "sigma_D" and component.get("sigma_nn") is not None)
BOUNDS_WARNING = "Not determined by the curve (at a search bound) — {rows}"
BOUNDS_WHOLE = "Values at a search bound, not determined by the curve — {rows}."
"""The values of the solutions that ended on a bound of their range: a warning with their names by rank, which bound
in its tooltip."""
CURVE_BOUNDS = ("Background, beam tail or resolution at a search bound — {rows}: they describe the background and the "
                "beam, not the particles.")
"""The values of the whole curve at a bound: a plain line, not a warning beside R and D (the tooltip names the bound)."""
FIT_TIP = ("Predict parameters: GIMaP's network proposes the particles (one or two populations of spheres and upright "
           "cylinders) and their values. Each solution is refined by least squares. Select a solution to see its "
           "fitted curve.")
"""The tooltip of “Fit of I(qy)”: what the fits are and are not."""
PROBABLE_NOTE = "Competing models and their probabilities: {models}. Select a row to compare their fits."
BIC_TIP = ("The sampling of the posterior did not converge, so the solutions are ranked by normalised BIC weights. The "
           "BIC counts a model error of 5 % of the intensity on every point; χ²ᵣ in the last column uses the counting "
           "errors alone, so a solution with a higher χ²ᵣ can rank first (Physics and Methods 9.13).")
BIC_NOTE = ("Competing models and their BIC weights: {models}. The weights count a 5 % model error on every point, "
            "χ²ᵣ does not: the two orders can differ. Select a row to compare their fits.")


def _affected(row: dict, kind: str) -> list[str]:
    flags = map(fit_names.flag_names, row.get("flags") or ())
    return [name for code, names in flags if code == kind for name in names]


def radius_warning(row: dict) -> str:
    """The validity limit of a reported radius at the cut's q_z·R, kept beside it (also with one solution)."""
    for kind, message in (
        ("qzR_fail", "Do not use {names} as a measured radius. The model fails at this q_z·R."),
        ("qzR", "The approximation at q_z = 0 can bias {names}."),
        ("qzR_cov", "The intervals for {names} are uncalibrated at this q_z·R."),
    ):
        names = _affected(row, kind)
        if names:
            return trf(message, names=", ".join(fit_names.display_name(name, True) for name in names))
    return ""


POOR_SUMMARY = "poor fit with {model} (χ²ᵣ {chi2}): its values are not measurements"
UNCONVERGED_SUMMARY = "the fit with {model} did not converge: its values are not measurements"
"""The Results step's line for a reported solution that misses the curve or did not converge, as the answer card
says its values (``guided_glance.FIT_DOUBTS``)."""


def failed_fit(report: dict) -> str:
    """``"poor"`` or ``"unconverged"`` for the solution a GISAXS run reports that gives no measurement, else ""."""
    if report.get("procedure") != "gisaxs":
        return ""
    _, best = chosen_solution((report.get("gisaxs") or {}).get("fit"))
    if best is None:
        return ""
    return no_measurement(best)


def report_warning(report: dict) -> str:
    """The radius limit of the solution a GISAXS run reports; empty for other runs."""
    if report.get("procedure") == "gisaxs":
        _, best = chosen_solution((report.get("gisaxs") or {}).get("fit"))
        return radius_warning(best or {})
    return ""


SAVE_PLOT_TIP = ("The selected solution as a figure: the fitted points with σ, the fit, the residuals under it and "
                 "the state of the fit in the title (PNG, TIFF, SVG or PDF).")

def model_name(model: str) -> str:
    return str(model or "").replace("_", " ")


def _details(row: dict, solutions: list[dict], undetermined=()) -> str:
    """Every parameter and warning of a solution (the row's tooltip), its words in the interface language; a value in
    ``undetermined`` (``undetermined_values``) not determined first, as its cell says it."""
    components = row.get("components") or [{}]

    def value(key, index, unit):
        if (key, index) in undetermined:
            return trf(OPEN_DETAIL, value=format_number(component_estimate(row, key, index), digits=3) + unit)
        return f"{component_number(row, key, index)}{unit}"
    values = "; ".join(
        (f"{number}: " if len(components) > 1 else "")
        + ", ".join(f"{tr(SHARE_NAME)} {share_percent(scattered(component))} %" if key == "weight"
                    and scattered(component) is not None else  # (the card's share, not a normalised Scale)
                    f"{tr(name)} {value(key, number - 1, unit)}" for key, name, unit in DETAILS
                    if shown_value(component, key))
        for number, component in enumerate(components, start=1))
    notes = list(row.get("warnings") or ()) + ([] if row.get("converged", True) else ["not converged"])
    weight = chance(row, solutions, render=trf)
    more = [words(note) for note in row.get("more_warnings") or ()]
    return (f"{model_name(row['model'])}: {values}; χ²ᵣ {gisaxs_chi2(row['chi2'])}" + (f"; {weight}" if weight else "")
            + "".join(f"\n⚠ {words(note)}" for note in notes) + "".join(f"\n⚠ {phrase}" for phrase in bound_words(row))
            + ("\n" + trf(fit_names.MORE, notes="; ".join(more)) if more else ""))


def _probability(row: dict) -> str:
    if row.get("alone"):  # the one solution of a composition that was given: its 1.00 is no finding
        return "—"
    return weight_text(probability(row))


def bound_words(row: dict) -> list[str]:
    """The values of a solution at a search bound (``D at its upper bound``), in the interface language."""
    return [words(phrase) for phrase in bound_phrases(row)]


def bound_names(row: dict, particles=None) -> list[str]:
    """The names of a solution's values at a search bound (``D``, ``σh/h``: names, never translated); ``particles`` as
    ``bound_phrases``: True, the populations' values only; False, those of the whole curve only."""
    return [phrase.rsplit(" at its ", 1)[0] for phrase in bound_phrases(row, particles)]


def _joined(items) -> str:
    return ("、" if current_language() == "zh" else ", ").join(items)


def _number(value, digits: int = 3) -> str:
    return format_number(value, digits=digits)


def fit_point_summary(fit: dict) -> str:
    """The curve after choosing sides can still contain points outside the fit."""
    _, solution = chosen_solution(fit)
    counts = (solution or {}).get("points") or fit.get("fitted_points") or {}
    text = trf("Input curve: {curve} ({points} points) · R, h and D in nm.",
               curve=parts(fit.get("curve")), points=fit.get("points", "—"))
    if counts.get("fitted") is None:
        return text + "\n" + tr("Number of fitted points unavailable.")
    summary = trf("Fitted for χ²ᵣ: {fitted} of {given} points.",
                  fitted=counts["fitted"], given=counts.get("given", fit.get("points", "—")))
    notes = [trf(template, count=counts[key]) for key, template in
             (("below_window", fit_names.BELOW_WINDOW), ("unusable", fit_names.UNUSABLE)) if counts.get(key)]
    return text + "\n" + " · ".join([summary, *notes])


def cut_rows(report: dict) -> str:
    """The rows of the horizontal cut in the report, both ends included (as the Cuts card says them)."""
    cuts = (report.get("gisaxs") or {}).get("cuts") or {}
    return cut_spans(cuts, (report.get("tables") or {}).get("status"))[0]


def halves_text(side: str) -> str:
    """Which halves of the cut, in the interface language and lower case ("mean of both halves")."""
    text = halves_label(side, current_language())
    return text[:1].lower() + text[1:] if text[:1].isascii() else text


STRUCTURE_SUMMARY = "{structure}: d{index} = {d} nm"
RINGS_SUMMARY = "rings of {structure}: d{index} = {d} nm"


def _structure_summary(structure: Optional[dict]) -> str:
    """The ordered structure a run indexed, with the spacing of its first reflection (``STRUCTURE_SUMMARY``, or
    ``RINGS_SUMMARY`` for rings in |q|); "" without one, or for rings only suggested at the band's αc (the Results
    card says what would settle them)."""
    if (not structure or not structure.get("name") or structure.get("d1_A") is None
            or structure.get("tentative")):
        return ""
    first = str(structure.get("first_reflection") or "")
    error = structure.get("d1_err_A")
    values = {"structure": tr(str(structure["name"])), "index": SUBSCRIPTS.get(first, first),
              "d": format_number(float(structure["d1_A"]) / 10.0, float(error) / 10.0 if error is not None else None)}
    return trf(RINGS_SUMMARY if structure.get("rings") else STRUCTURE_SUMMARY, **values)


def outcome_summary(report: dict) -> str:
    """The ordered structure (else the length scale 2π/q*), which halves and the fit the run reports, in one line
    (no technique, no full stop): a structure's d₁ first, since 2π/q* of its strongest maximum is no spacing of it."""
    gisaxs = report.get("gisaxs") or {}
    parts = []
    structure = _structure_summary(gisaxs.get("structure"))
    if structure:
        parts.append(structure)
    halves = gisaxs.get("halves")
    if halves:
        parts.append(tr("halves: {halves}").format(halves=halves_text(halves["side"])))
    spacing = gisaxs.get("spacing")
    if spacing and not structure:
        gap = "" if current_language() == "zh" else " "  # a Chinese full-width bracket needs no space before it
        kind = spacing.get("kind")
        parts.append(f"2π/q* = {spacing_number(spacing)} nm" + (
            "" if kind == "maximum" else gap + tr("(broad peak)" if kind == "broad_maximum" else "(shoulder)")))
    elif rise := gisaxs.get("rise_to_end"):
        parts.append(trf("2π/q* ≤ {d} nm (peak beyond the end of the cut)", d=f"{rise['bound_nm']:.3g}"))
    fit = gisaxs.get("fit") or {}
    _index, best = chosen_solution(fit)
    failed = failed_fit(report) if best is not None else ""
    if failed:  # no value of it is a measurement: none in the line (the Results tab says what to try)
        parts.append(trf(POOR_SUMMARY, model=model_name(best.get("model")), chi2=gisaxs_chi2(best.get("chi2")))
                     if failed == "poor" else trf(UNCONVERGED_SUMMARY, model=model_name(best.get("model"))))
    elif best is not None:
        # Every radius with its population, by weight; what limits a value said beside it (``guided_populations``).
        values = {"populations": population_text(best, undecided_values(fit["solutions"], best), radius_error(fit)),
                  "chi2": gisaxs_chi2(best["chi2"])}
        weight = chance(best, fit["solutions"], render=trf)
        if best.get("alone") or not weight:
            parts.append(trf("best fit {populations} (χ²ᵣ {chi2})", **values))
        else:
            template = ("{populations} ({weight}, χ²ᵣ {chi2})" if fit_names.weight_key(best) == "bic_weight" else
                        "most probable fit {populations} ({weight}, χ²ᵣ {chi2})")
            parts.append(trf(template, weight=weight, **values))
        if tentative := tentative_text(fit, best):  # another model has weight ≥ ASK_PROBABILITY: said in plain words
            parts[-1] += ("；" if current_language() == "zh" else "; ") + tentative
    return listed(parts) if parts else tr("the horizontal cut is ready")  # Chinese: its own comma


def outcome_text(report: dict) -> str:
    """One line that names the technique: which halves, the spacing and the best fit."""
    return f"GISAXS — {outcome_summary(report)}" + ("。" if current_language() == "zh" else ".")


class GisaxsResults(QWidget):
    """Sections of the Results tab for a GISAXS report."""

    refineRequested = pyqtSignal()
    """Open the prepared curve in Fitting."""
    solutionRequested = pyqtSignal(dict)
    """… with the selected solution drawn (Fit details ▸ Show in Fitting)."""

    def __init__(self, report: dict, parent: Optional[QWidget] = None, *,
                 details: Optional[Callable[[], AdvancedSection]] = None, aside: Optional[QVBoxLayout] = None,
                 folder: Optional[Callable[[], object]] = None):
        """``details`` makes the (empty) Fit details section to put under the table; ``aside``: where the cut and the
        length scale go (the Results tab's Details), else above the fit; ``folder``: where Analyze's Export writes
        for the frame, where a save dialog starts."""
        super().__init__(parent)
        self.setObjectName("guidedGisaxs")
        self.report = report
        self.fit = (report.get("gisaxs") or {}).get("fit") or {}
        self.fit_plot: Optional[CurvePlot] = None
        self.fit_table = None
        self._make_details = details
        self._folder = folder
        self.fit_details: Optional[AdvancedSection] = None
        self.solution_details: Optional[SolutionDetails] = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self._aside = aside if aside is not None else layout
        self._cut(self._aside)
        self._spacing(self._aside)
        self._fit(layout)

    # -- sections ----------------------------------------------------------------------

    def _heading(self, text: str, layout: QVBoxLayout):
        heading = label(tr(text), self)
        heading.setProperty("gimapInspectorTitle", True)
        layout.addWidget(heading)
        return heading

    def _cut(self, layout: QVBoxLayout) -> None:
        gisaxs = self.report.get("gisaxs") or {}
        cuts = gisaxs.get("cuts") or {}
        self._heading("Horizontal cut", layout)
        rows = cut_rows(self.report)  # the pixels the cut uses, both ends included, as in Analyze's Cuts card
        if cuts.get("horizontal_source") == "yoneda" and cuts.get("yoneda_above_any"):  # no band: a point to check
            layout.addWidget(badge(trf(ABOVE_ANY_BADGE, alpha=_number(cuts.get("yoneda_alpha_f_deg")), rows=rows),
                                   WARN, self))
        elif cuts.get("horizontal_source") == "yoneda":
            layout.addWidget(badge(
                tr("At the Yoneda band (αf = {alpha}°), rows {rows}.").format(
                    alpha=_number(cuts.get("yoneda_alpha_f_deg")), rows=rows),
                GOOD, self,
            ))
        elif cuts.get("horizontal_source") == "horizon":
            layout.addWidget(badge(tr("No Yoneda band found: the cut sits just above the horizon. Check αi."), WARN, self))
        else:
            layout.addWidget(label(tr("Set by hand: rows {rows}.").format(rows=rows), self))
        symmetry = gisaxs.get("symmetry")
        if symmetry:
            shift = float(symmetry.get("shift_px") or 0.0)
            layout.addWidget(label(trf("Beam centre on the symmetry axis: x = {x} px ({shift} px).",
                                       x="—" if symmetry.get("x_px") is None else f"{float(symmetry['x_px']):.2f}",
                                       shift=f"{shift:+.2f}"), self))
        halves = gisaxs.get("halves")
        if halves:  # the decision on the line, its reason in the tooltip
            chosen = label(trf("Halves: {halves}", halves=halves_label(halves["side"], current_language())), self,
                           role="muted")
            chosen.setObjectName("guidedHalves")
            chosen.setToolTip(words(halves["reason"]))
            layout.addWidget(chosen)
            layout.addWidget(label(tr("For analysis only. Horizontal exports keep signed qy."), self, role="muted"))

    def _spacing(self, layout: QVBoxLayout) -> None:
        spacing = (self.report.get("gisaxs") or {}).get("spacing")
        self._heading("Length scale 2π/q*", layout)
        if spacing is None:
            layout.addWidget(label(tr("No side maximum or change of slope away from qy = 0 in the measured range: the model "
                                       "fit gives the distance between particles."), self))
            return
        values = {"d": spacing_number(spacing), "q": f"{spacing['q']:.4g}"}
        if spacing.get("reading") == "form factor":  # the fit answered what the note below asks to check
            layout.addWidget(badge(tr(FORM_FACTOR_LINE), NOTE, self))
        # A note either way: a length the curve shows, which a form factor or the beam tail makes as well.
        ordered = (self.report.get("gisaxs") or {}).get("structure") or {}
        if ordered and not ordered.get("tentative"):  # (a broad maximum of rings too)
            layout.addWidget(badge(trf(  # one d to quote: the structure's, from all its reflections
                "2π/q* = {d} nm at the strongest maximum of the cut (|qy| = {q} Å⁻¹): the ordered structure gives d "
                "and the lattice length from all its reflections.", **values), NOTE, self))
        elif spacing.get("kind") == "maximum":
            layout.addWidget(badge(trf(
                "2π/q* = {d} nm at the peak of the cut (|qy| = {q} Å⁻¹): not necessarily the particle spacing.",
                **values), NOTE, self))
        elif spacing.get("kind") == "broad_maximum":
            layout.addWidget(badge(trf(
                "2π/q* = {d} nm at a broad peak of the cut (|qy| = {q} Å⁻¹): not necessarily the particle spacing.",
                **values), NOTE, self))
        else:
            layout.addWidget(badge(trf(
                "2π/q* = {d} nm at a shoulder of the cut (|qy| = {q} Å⁻¹, no resolved peak): not necessarily the "
                "particle spacing.", **values), NOTE, self))
        outer = spacing.get("outer_maximum")
        if outer:
            layout.addWidget(badge(trf(OUTER_LINE, q=f"{outer['q']:.4g}", d=f"{outer['distance_nm']:.3g}"), NOTE, self))

    def _fit(self, layout: QVBoxLayout) -> None:
        solutions = self.fit.get("solutions") or []
        by_bic = bool(solutions) and fit_names.weight_key(solutions[0]) == "bic_weight"
        self._heading("Fit of I(qy)", layout).setToolTip(tr(BIC_TIP if by_bic else FIT_TIP))
        ordered = (self.report.get("gisaxs") or {}).get("structure")
        if not solutions and ordered:  # (no particle model describes them: the reason, and no way to one)
            said = (RINGS_NOT_FITTED, RINGS_NOT_FITTED_TIP) if ordered.get("rings") else \
                (ORDERED_NOT_FITTED, ORDERED_NOT_FITTED_TIP)
            layout.addWidget(label(tr(said[0]), self))
            layout.addWidget(label(tr(said[1]), self))
            return
        refine = QPushButton(tr("Refine in Fitting"), self)
        refine.setObjectName("guidedRefineFit")
        refine.setToolTip(tr("Open the prepared curve (the halves chosen) in Fitting and fit it with a model you choose."))
        refine.clicked.connect(self.refineRequested)
        if not solutions:
            layout.addWidget(label(tr("Not fitted here. Open the prepared curve in Fitting to fit it with a model."), self))
            layout.addWidget(refine)
            return
        self.fit_plot = CurvePlot("", self, log_y=True, log_x=True)
        self.fit_plot.setObjectName("guidedFitPlot")
        self.fit_plot.set_labels("|qy| (Å⁻¹)", "Intensity")
        self.fit_plot.setMinimumHeight(FIT_PLOT_HEIGHT)
        save_plot = QToolButton(self.fit_plot)
        save_plot.setObjectName("guidedSaveFitPlot")
        save_plot.setText(tr("Save Plot…"))
        save_plot.setToolTip(tr(SAVE_PLOT_TIP))
        save_plot.clicked.connect(lambda: self.save_plot())
        self.fit_plot.header_layout.insertWidget(1, save_plot)
        layout.addWidget(self.fit_plot)
        rows, bounded, named, curve_named = [], [], [], []
        # h only when a solution has one (heights given in Fitting): the horizontal cut fixes R, not the height
        heights = any(population_values(row, "h") != "—" for row in solutions)
        columns = [column for column in COLUMNS if heights or column[0] != "h"]
        for row in solutions:
            undetermined = undetermined_values(row, solutions, self.fit)  # (as the card and report.md say them)
            details = _details(row, solutions, undetermined)
            bounds = bound_words(row)  # a value at a bound is not determined by the curve: ⚠ on its cell too
            ended = {item.get("parameter") for item in row.get("at_bounds") or ()}
            ended |= {key for key, _index in undetermined}
            particle = bound_names(row, particles=True)  # (the background's, the tail's: said apart, not as ⚠)
            flagged = bool(row.get("warnings")) or not row.get("converged", True) or bool(particle)
            rows.append([(model_name(row["model"]) + (" ⚠" if flagged else ""), details), (_probability(row), details),
                         *((population_values(row, key, undetermined, "{value}") + (" ⚠" if key in ended else ""),
                            details)
                           for key, _name in columns),
                         (gisaxs_chi2(row["chi2"]), details)])
            if bounds:
                bounded.append(trf("{rank}: {bounds}", rank=row.get("rank"), bounds=_joined(bounds)))
                if particle:
                    named.append(trf("{rank}: {bounds}", rank=row.get("rank"), bounds=_joined(particle)))
                curve = bound_names(row, particles=False)
                if curve:
                    curve_named.append(trf("{rank}: {bounds}", rank=row.get("rank"), bounds=_joined(curve)))
        kept = [index for index, header in enumerate(FIT_HEADERS) if heights or header[0] != "h"]
        headers, copy_headers = [FIT_HEADERS[i] for i in kept], [FIT_COPY_HEADERS[i] for i in kept]
        if by_bic:
            headers[1], copy_headers[1] = (fit_names.BIC_WEIGHT, BIC_TIP), fit_names.BIC_WEIGHT
        self.fit_table = table(headers, rows, self, "guidedFitTable", numbers=tuple(range(1, len(headers))),
                               copy_headers=copy_headers)
        self.fit_table.setMinimumHeight(min(260, 60 + 30 * len(rows)))
        self.fit_table.itemSelectionChanged.connect(self._show_solution)
        layout.addWidget(self.fit_table)
        separator = "；" if current_language() == "zh" else "; "
        if named:  # the particles' values at a bound by rank (the table is too narrow for them): a warning
            bounds_label = label("⚠ " + trf(BOUNDS_WARNING, rows=separator.join(named)), self, role="warning")
            bounds_label.setObjectName("guidedFitBounds")
            bounds_label.setToolTip(trf(BOUNDS_WHOLE, rows=separator.join(bounded)))  # which bound
            layout.addWidget(bounds_label)
        if curve_named:  # the background's, the beam tail's, the resolution's: a plain line
            curve_label = label(trf(CURVE_BOUNDS, rows=separator.join(curve_named)), self, role="muted")
            curve_label.setObjectName("guidedFitCurveBounds")
            curve_label.setToolTip(trf(BOUNDS_WHOLE, rows=separator.join(bounded)))
            layout.addWidget(curve_label)
        index, best = chosen_solution(self.fit)
        others = rivals(solutions, best)
        if others:  # the answer's Model line and To check say it too: a plain line under the table
            models = _joined(f"{model_name(row['model'])} ({weight_text(model_probability(row))})" for row in [best, *others])
            layout.addWidget(label(trf(BIC_NOTE if by_bic else PROBABLE_NOTE, models=models), self, role="muted"))
        self._heading("Points fitted", self._aside)
        self._aside.addWidget(label(fit_point_summary(self.fit), self))
        buttons = FlowLayout()
        save_curve = QPushButton(tr("Save Fitted Curve…"), self)
        save_curve.setObjectName("guidedSaveFitCurve")
        if "fit_sigma" in (self.fit.get("data") or {}):
            save_curve.setToolTip(tr("CSV columns give q (Å⁻¹), I, marginal σ, fitted I and the σ used for fitting."))
        else:
            save_curve.setToolTip(tr("CSV: q (Å⁻¹), I, σ of the fitted curve and the fit the run reports at the same q."))
        save_curve.clicked.connect(self.save_curve)
        save_table = QPushButton(tr("Save Fit Table…"), self)
        save_table.setObjectName("guidedSaveFitTable")
        save_table.setToolTip(tr("CSV: every solution with its BIC weight, parameters (nm), intervals and χ²ᵣ."
                                 if by_bic else "CSV: every solution with its probability, parameters (nm), intervals and χ²ᵣ."))
        save_table.clicked.connect(self.save_table)
        for button in (save_curve, save_table, refine, self._lognormal_button(index, best)):
            if button is not None:
                buttons.addWidget(button)
        layout.addLayout(buttons)
        if self._make_details is not None:
            self.fit_details = self._make_details()
            self.fit_details.setParent(self)
            self.solution_details = SolutionDetails(self.fit_details)
            self.solution_details.showRequested.connect(self.solutionRequested)
            self.fit_details.add_widget(self.solution_details)
            layout.addWidget(self.fit_details)
        self.fit_table.selectRow(index)  # the solution the run reports

    def _lognormal_button(self, index: int, best: dict) -> Optional[QPushButton]:
        """Refine with Log-normal Sizes: when σR/R of the solution the run reports ended on its upper bound."""
        broad = any(item.get("parameter") == "sigma_R" and item.get("bound") == "upper"
                    for item in best.get("at_bounds") or ())
        row = candidate_row(self.fit, index) if broad else None
        if row is None:
            return None
        button = QPushButton(tr("Refine with Log-normal Sizes"), self)
        button.setObjectName("guidedRefineLognormal")
        button.setToolTip(tr(LOGNORMAL_TIP))
        button.clicked.connect(lambda: self.solutionRequested.emit({**row, "sizes": "lognormal_median"}))
        return button

    # -- interaction -------------------------------------------------------------------

    def _show_solution(self) -> None:
        if self.fit_plot is None:
            return
        index = max(0, self.fit_table.currentRow())
        data = self.fit.get("data") or {}
        q = np.abs(np.asarray(data.get("q_inv_angstrom") or (), dtype=float))
        order = np.argsort(q)
        curves = [("data", q[order], np.asarray(data.get("intensity") or (), dtype=float)[order])]
        fitted = (self.fit.get("curves") or [])
        if index < len(fitted):
            model = fit_on(q[order], fitted[index])
            curves.append((f"fit {index + 1}: {model_name(self.fit['solutions'][index]['model'])}", q[order], model))
        self.fit_plot.set_curves(curves, markers=[True] + [False] * (len(curves) - 1))  # (measured: points)
        if self.solution_details is not None:
            self.solution_details.show_solution(self.fit, index)

    def _path(self, path: Optional[str], title: str, suffix: str, filters: str) -> str:
        """``path``, or one chosen in a dialog (``<stem>_<suffix>``) that starts where Analyze's Export writes."""
        folder = self._folder() if self._folder is not None else None
        return path or ask_save_path(self, title, self.report.get("frame"), suffix, filters, folder)[0]

    def _written(self, path: str, write: Callable[[], object]) -> Optional[str]:
        """Write, then say so with Open Folder; a failure (an error, or an exporter that returns False) is a toast too."""
        try:
            if write() is False:
                raise OSError(tr("the file was not written"))
        except OSError as exc:
            save_failed_toast(self, path, exc.strerror or str(exc))
            return None
        saved_toast(self, path)
        return path

    def save_curve(self, path: Optional[str] = None) -> Optional[str]:
        header, columns = fit_curve_table(self.fit)
        path = self._path(path, "Save Fitted Curve", "gisaxs_fit_curve.csv", "CSV (*.csv)")
        if not path:
            return None
        return self._written(path, lambda: np.savetxt(
            path, columns, delimiter=",", header=export_text(header), comments="# ", encoding="utf-8"))

    def save_table(self, path: Optional[str] = None) -> Optional[str]:
        path = self._path(path, "Save Fit Table", "gisaxs_fit_solutions.csv", "CSV (*.csv)")
        if not path:
            return None

        def write() -> None:
            with open(path, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(export_text(fit_solutions_csv(self.fit)))

        return self._written(path, write)

    def save_plot(self, path: Optional[str] = None) -> Optional[str]:
        """The solution selected in the table as a publication figure (``gisaxs_fit_figure``: the fitted points with
        σ, the residuals under them, the state of the fit in the title), PNG, TIFF, SVG or PDF by the file suffix."""
        if self.fit_plot is None:
            return None
        from src.gimap.shared.figures import FIGURE_FILE_FILTER

        from .gisaxs_fit_figure import write_fit_figure

        path = self._path(path, "Save Fit Plot", "gisaxs_fit.png", FIGURE_FILE_FILTER)
        if not path:
            return None
        index = max(0, self.fit_table.currentRow()) if self.fit_table is not None else None
        return self._written(path, lambda: write_fit_figure(self.fit, index, path) is not None)

    def dispose(self) -> None:
        if self.fit_plot is not None:
            self.fit_plot.dispose()


__all__ = ["BOUNDS_WARNING", "BOUNDS_WHOLE", "CURVE_BOUNDS", "FIT_TIP", "GisaxsResults", "POOR_SUMMARY",
           "UNCONVERGED_SUMMARY", "bound_names", "cut_rows", "failed_fit", "outcome_text", "pixel_span"]

"""The Results step: how good the fit is, every value with its error, the solutions of the other
methods, and saving (the points with the model and its terms plus a JSON record, the plot, the model;
the solutions: ``solutions_export.py``; the figure: ``figure_export.py``).

± of a value is its least-squares error after a fit; with a solution of Predict parameters in Model (no fit since),
half the width of the solution's 68 % posterior interval (``solution_texts.predict_uncertainty``, said in its tooltip).
"""

from __future__ import annotations

from .export_context import model_state

import errno
import json
import math
import os
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QFileDialog, QHeaderView, QTableWidgetItem

from src.gimap.app.presentation.i18n import tr, trf

from src.gimap.shared import fit_names
from src.gimap.shared.numbers import format_number
from ...application.fit_quality import MISFITS, POOR_FIT, UNFINISHED_FIT, caution, solution_caution
from ...application.fit_uncertainty import NO_ORDER, disordered_distances, island_heights, rod_lengths
from ...application.solution_export import (at_bound_paths, intervals_by_path, posterior_by_path,
                                              second_search_paths, sizeless_paths, unconstrained_paths)
from ...application.single_fit import (
    GRAZING,
    SIDES,
    INFO,
    export_header,
    export_table,
    grazing,
    qz_plus_r,
    derived_values,
    fit_record,
    model_to_dict,
    parameter_info,
)
from ...application.fit_nxcansas import fit_curves, write_curves
from ..views.step_widgets import fold_rows, show_line
from .method_hint import note_text
from .plotting import from_q

OTHER_MODEL = ("The substrate or the angles in Model changed after the search (an edit or Undo): the solutions below "
               "were found with the ones before. Predict parameters searches with these.")
from . import predict_texts
from .session import path_name
from .solution_texts import (
    LOOSE_TERM_TIP, LOOSE_TIP, PLUS_HEADER_TIP, numbered_labels, precise_data_text, predict_uncertainty, refined_text,
    sides_cell,
)
from ...application.models import InSituSourceFrame
from ...application.curve_sources import source_stem

QZ_PLUS_R = "q₊R of the spheres (q₊ = kᵢ + k_f): {values}"
PLOT_FILTER = "PNG image (*.png);;SVG vector (*.svg);;PDF (*.pdf)"
SAVE_DATA_FILTER = "CSV (*.csv);;NXcanSAS (*.h5)"
"""Save Data and Fit: the table with every term, or NXcanSAS for SasView and other NeXus programs."""
BY_NUMBER = "Sizes by number | by intensity: {values}"
THICKNESS = "Thickness 2R of the cylinders (their diameter; R is the radius): {values}"
THICKNESS_FAMILIES = ("cylinder", "vertical_cylinder", "lying_cylinder")


def _three(value: float) -> str:
    """Three significant digits, trailing zeros kept (5.00, 12.3, 123)."""
    text = f"{value:#.3g}"
    return text[:-1] if text.endswith(".") else text
ISLAND_HEIGHT = "Island height H = (H/R)·R, its ± from R and H/R with their correlation: {values}"
HEIGHT_OPEN = "not determined"
HEIGHT_AT_BOUND = "not determined (R or H/R at a bound)"
HEIGHT_POOR = "not determined (poor fit)"
"""The height of a fit whose χ²ᵣ is above 10 or that did not converge: the value of this fit follows in brackets,
without ± (as Single analysis gives such a fit's values)."""


ROD_LENGTH_OPEN = ("Length L of particle {n}: not determined. A curve from q_min = {q} nm⁻¹ shows the length of rods "
                   "up to about 2π/q_min = {limit} nm; these rods are longer. Run the χ² profile of L (Uncertainty and "
                   "Report…) for the lower limit to report, often well above {limit} nm; R is not affected, and a "
                   "curve to lower q shows longer rods.")
ROD_LENGTH_LOOSE = ("Length L of particle {n}: not determined ({value} nm); the curve changes little with L. Check the "
                    "χ² profile of L (Uncertainty and Report…); if the rods' length is known (SEM, AFM), enter it and "
                    "untick fit on L.")
ROD_LENGTH_BEYOND = ("Length L of particle {n} = {value} nm lies beyond 2π/q_min = {limit} nm: the curve shows it only "
                     "through its lowest points; check the χ² profile of L (Uncertainty and Report…) before reporting "
                     "it.")


def length_lines(lengths) -> list[str]:
    """The lines of rods whose length the curve does not determine, or determines only beyond 2π/q_min
    (``fit_uncertainty.rod_lengths``); none for a length within what the curve shows. Not determined: open towards
    long rods from L ≥ 2π/(2 q_min) on (the upper bound too), else loose (a short L, or one at its lower bound)."""
    lines = []
    for index, length, sigma, determined, longest in lengths:
        if not determined and length >= 0.5 * longest:
            lines.append(trf(ROD_LENGTH_OPEN, n=index + 1, limit=f"{longest:.3g}", q=f"{2 * math.pi / longest:.3g}"))
        elif not determined:
            shown = format_number(length, sigma) if math.isfinite(sigma) else f"{length:.3g}"
            lines.append(trf(ROD_LENGTH_LOOSE, n=index + 1, value=shown))
        elif length > longest:
            lines.append(trf(ROD_LENGTH_BEYOND, n=index + 1, value=format_number(length, sigma),
                             limit=f"{longest:.3g}"))
    return lines


LOG_RMSE_DEFINITION = ("log RMSE = √(mean of (ln I − ln model)²) over the fitted points: the typical relative misfit "
                       "(0.1 ≈ 10 %), without σ")
LENGTH_AT_LEAST = "not determined (longer than ~{limit} nm)"
LENGTH_LOOSE_VALUE = "not determined ({value} nm)"
LENGTH_PROFILED = "not determined (> {limit} nm, χ² profile)"
NO_ORDER_VALUE = "not determined ({value} nm)"
"""D of a population whose σnn/D ended at its upper limit (``fit_uncertainty.disordered_distances``)."""
SEARCHED_VALUE = "not determined (this fit {value} nm; second search {other} nm)"
SEARCHED_TIP = ("{name}: a second search of the same model found a solution that fits about as well with {other} nm "
                "(BIC {difference} higher): the curve does not decide between the two values.")
SEARCHED_BETTER_TIP = ("{name}: a second search of the same model found a solution that fits better with {other} nm "
                       "(BIC {difference} lower): the curve does not decide between the two values.")
"""A value the second search places elsewhere (``solution_export.second_search_paths``, Physics and Methods 9.13):
not determined first, both values in the cell, the narrow interval of this fit not shown."""
SIZELESS_VALUE = "not determined (this fit {value} nm)"
SIZELESS_TIP = ("{name} belongs to particles whose radius {radius} is not determined (see its row): their distance is "
                "not determined either. Next: fix {radius} at a value you know (TEM, SEM) and refine again.")
"""The D of particles whose R is not determined (``solution_export.sizeless_paths``): said when D has no reason
of its own (another value, no neighbour order, a bound, a spread over its range: those first, as Methods)."""
SPREAD_HELD_CELL = "{plus} (σL/L {spread} held)"
AT_BOUND_CELL = "{name} stopped at a bound of its range: widen the range or fix it."


def length_cells(entry, value: str, plus: str, why: str, limit=None) -> tuple[str, str, str]:
    """The table's value, ± and tooltip of a lying cylinder's L (an entry of ``fit_uncertainty.rod_lengths``): *not
    determined* first, with the length the rods are at least (``limit``, the lower limit of a χ² profile of L, once it
    has run; else 2π/q_min) or the loose value, or a caution beyond 2π/q_min; the line of ``length_lines`` as the
    tooltip. Unchanged when the curve shows L."""
    lines = length_lines([entry])
    if not lines:
        return value, plus, why
    _index, length, sigma, determined, longest = entry
    if determined:
        return value, (plus + " ⚠").strip(), lines[0]
    if length >= 0.5 * longest:
        if limit is not None:
            shown = f"{limit:.0f}" if 1000 <= abs(limit) < 1e6 else f"{limit:.3g}"  # as the profile writes it
            return trf(LENGTH_PROFILED, limit=shown), "⚠", lines[0]
        return trf(LENGTH_AT_LEAST, limit=f"{longest:.3g}"), "⚠", lines[0]
    shown = format_number(length, sigma) if math.isfinite(sigma) else f"{length:.3g}"
    return trf(LENGTH_LOOSE_VALUE, value=shown), "⚠", lines[0]


ROD_SPREAD_HELD = ("Length L of particle {n} assumes σL/L = {spread} (held): another spread of lengths can change L "
                   "by much more than its ±, even twofold. The curve reaches only q_min·L = {reach}, too high to fit "
                   "the spread (about 3 or less is needed): enter the spread from microscopy (SEM, TEM), or report "
                   "the range of L from fits with σL/L 0.1 and 0.3.")
ROD_SPREAD_FREE = ("Length L of particle {n} assumes σL/L = {spread} (held): another spread of lengths can change L "
                   "by much more than its ±, even twofold. The curve reaches q_min·L = {reach}, low enough to fit the "
                   "spread: tick fit on σL/L and Refine, or enter it from microscopy.")
SPREAD_REACH = 3.0
"""q_min·L up to which the curve shows the spread of lengths well enough to fit it (Physics and Methods 9.10)."""


def spread_lines(model, lengths) -> list[str]:
    """For each length the curve determines (``fit_uncertainty.rod_lengths``) with σL/L held: the assumption it rests
    on, and how to remove it."""
    lines = []
    for index, length, _sigma, determined, longest in lengths:
        spread = model.components[index].params["sigma_L"]
        if not determined or spread.free or spread.tie:
            continue
        reach = 2.0 * math.pi * length / longest if math.isfinite(longest) and longest > 0 else math.inf
        lines.append(trf(ROD_SPREAD_FREE if reach <= SPREAD_REACH else ROD_SPREAD_HELD, n=index + 1,
                         spread=f"{spread.value:.2g}", reach=f"{reach:.2g}"))
    return lines


def height_lines(heights, poor: bool = False) -> list[str]:
    """The line of the islands' heights (``fit_uncertainty.island_heights``); a value not determined says so first,
    also every value of a ``poor`` fit (χ²ᵣ above 10, not converged)."""
    parts = []
    for index, height, sigma, bound in heights:
        if poor or bound or not math.isfinite(sigma):
            words = HEIGHT_POOR if poor else HEIGHT_AT_BOUND if bound else HEIGHT_OPEN
            parts.append(f"{index + 1}: " + tr(words) + f" ({height:.3g} nm)")
        else:
            parts.append(f"{index + 1}: {height:.4g} ± {sigma:.2g} nm")
    return [trf(ISLAND_HEIGHT, values="; ".join(parts))] if parts else []
WHICH_R = ("Which radius to report: R of the table, {meanings}, with its ±, the size law and its width. The two "
           "means above describe the same sizes for comparison: by number as a microscope counts, by intensity "
           "(weighted by V²) as the curve sees them.")
R_MEANING = {"gaussian": "the mean by number", "lognormal_median": "the median by number",
             "schulz": "the mean by number", "intensity_gauss": "the centre of the distribution by intensity",
             "number_gauss": "the mean by number", "lognormal": "the mean by number"}
"""What the fitted R of each size law is (``manual_sizes.LABELS``)."""
R_CUT = ("the centre of the Gaussian by number (at this width the Gaussian is cut at R = 0, so its mean by number above "
         "is larger)")
"""R of a Gaussian by number wider than R/4: the cut at R = 0 (Physics and Methods 9.2) moves its mean above R."""
LEAST_SQUARES_TIP = "The refined value, the one Model uses. Report it with its 68 % interval (Fit details…)."
MEDIAN_TIP = ("Posterior median: the middle of the values that describe the curve about as well; hover over a value "
              "for its central 68 % interval. Far from the least-squares value, the curve pins the value down "
              "poorly: report the interval, not the value alone.")


TERM_ABSENT = ("{name} is 0, its lower limit: the curve shows no such term. To leave it out, untick fit on {name}; its "
               "width and exponent then do not count, and the errors no longer depend on their starting values.")
BACKGROUND_AT_ZERO = ("Background is 0, its lower limit. If a background frame or the solvent was subtracted from "
                      "the curve, the constant left can lie below zero: lower Background's limit in Model (Ranges).")

def _item(text: str, tip: str = "") -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if tip:
        item.setToolTip(tip)
    return item


def folder_action(path) -> tuple:
    """The toast's “Open Folder” after a file was written."""
    folder = str(Path(path).resolve().parent)
    return tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(folder))


def start_folder(*folders) -> Path:
    """Where a save dialog starts: the first of ``folders`` that is there, else the person's home folder —
    never a bare file name, which is the working folder of the program (for the portable version, the
    folder it is installed in)."""
    for folder in folders:
        if folder and Path(str(folder)).is_dir():
            return Path(str(folder))
    return Path.home()


def write_plot(item, path) -> None:
    """A pyqtgraph plot as a one-column figure — PNG or TIFF at 600 dpi, SVG or PDF — on the light plot palette in
    either theme (``plot_export.export_plot``); ``OSError`` when the file could not be written."""
    from src.gimap.app.presentation.components.plot_export import export_plot

    export_plot(item, path)


def _part(path: Path) -> Path:
    """Where a file is written before it takes its name (``x.csv.part``)."""
    return path.with_name(path.name + ".part")


def _quietly(action, *paths) -> None:
    try:
        action(*paths)
    except OSError:
        pass


def _refuse_read_only(*paths: Path) -> None:
    """``PermissionError`` before anything is written when an earlier file of these names is read-only
    (renaming it would succeed on Windows, so a file the person protected would be replaced)."""
    for path in paths:
        if path.exists() and not os.access(path, os.W_OK):
            raise PermissionError(errno.EACCES, tr("The file is read-only"), str(path))


def _aside(path: Path) -> Path:
    """A free name to set an earlier file aside under, ``x.csv.old`` (or ``x.csv.1.old`` …): a stray one
    of an interrupted save is never overwritten — it may hold the only copy — and never blocks a save."""
    earlier = path.with_name(path.name + ".old")
    number = 0
    while earlier.exists() or earlier.is_symlink():
        number += 1
        earlier = path.with_name(f"{path.name}.{number}.old")
    return earlier


def write_text_whole(path, text: str) -> None:
    """``text`` into ``path`` under a temporary name first: a failed save leaves an earlier file as it was."""
    path = Path(path)
    _refuse_read_only(path)
    part = _part(path)
    try:
        part.write_text(text, encoding="utf-8")
        os.replace(part, path)
    except OSError:
        _quietly(os.remove, part)
        raise


def record_path_of(path) -> Path:
    """The record beside a saved table: ``x.json`` (a table named ``x.json``: ``x.record.json``)."""
    path = Path(path)
    record_path = path.with_suffix(".json")
    return path.with_name(path.stem + ".record.json") if record_path == path else record_path


def write_pair(path, write_table, record: dict) -> Path:
    """The table (``write_table(target)``) and its JSON record next to it: both or neither. Both are
    written under temporary names first and take their names only then; an earlier table of the same
    name is set aside until the new record is in place. A failed save so leaves an earlier pair as it
    was and no new file; a read-only earlier table or record is refused before anything is written.
    Returns the record's path; ``OSError`` on failure."""
    path = Path(path)
    record_path = record_path_of(path)
    _refuse_read_only(path, record_path)  # a protected table or record stays as it is
    table_part, record_part, earlier = _part(path), _part(record_path), _aside(path)
    text = json.dumps(record, indent=2, ensure_ascii=False)
    set_aside = placed = False
    try:
        write_table(table_part)
        record_part.write_text(text, encoding="utf-8")
        if path.exists():
            os.replace(path, earlier)  # fails while the table is open elsewhere: nothing has changed yet
            set_aside = True
        os.replace(table_part, path)
        placed = True
        os.replace(record_part, record_path)
    except OSError:
        if set_aside:
            _quietly(os.replace, earlier, path)  # the earlier table again
        elif placed:
            _quietly(os.remove, path)
        _quietly(os.remove, table_part)
        _quietly(os.remove, record_part)
        raise
    if set_aside:
        _quietly(os.remove, earlier)
    return record_path


def value_cells(key: str, value: float, error, free: bool) -> tuple[str, str]:
    """The value with its unit, and “± error” (no unit) or “fixed”: the unit stays in the value column."""
    unit = INFO[key].unit
    number = format_number(value, error, value_only=True)
    if error is None or not math.isfinite(error) or error < 0:
        return f"{number} {unit}".strip(), "" if free else tr("fixed")
    return f"{number} {unit}".strip(), "± " + format_number(error, error, value_only=True)


CORRELATED_SHOWN = 2
MORE_PAIRS = "and {count} more (hover)"
ANALYZE_CHI2 = ("χ²ᵣ of Analyze's fit (Predict parameters), over the points Analyze fitted. Fit (Refine) gives it for "
                "the points here.")


PAIRED = (".csv", ".h5", ".json")
"""Save Curve and Parameters writes the table (CSV or NXcanSAS) and its JSON record as a pair."""


def free_name(folder: Path, name: str) -> str:
    """``name``, or ``<stem>_2<suffix>``, ``_3``… when ``folder`` already has that file (for a table: the table or
    its record, ``PAIRED``): the second fit of a curve is offered files of its own, the plot of the first fit
    keeps the first fit's name."""
    stem, suffix = Path(name).stem, Path(name).suffix
    kinds = PAIRED if suffix.lower() in PAIRED else (suffix,)

    def taken(candidate: str) -> bool:
        return any((Path(folder) / f"{candidate}{kind}").exists() for kind in kinds)

    if not taken(stem):
        return name
    return next((f"{stem}_{k}{suffix}" for k in range(2, 1000) if not taken(f"{stem}_{k}")), name)


class FitResultsMixin:
    """Needs the page's widgets, ``session``, ``_status``, ``_log`` and ``_data``."""

    def setup_results(self) -> None:
        self.parameters_table.setHorizontalHeaderLabels(["", tr("value"), "±", tr("posterior median")])
        self.parameters_table.horizontalHeaderItem(2).setToolTip(tr(PLUS_HEADER_TIP))
        self.solutions_table.setHorizontalHeaderLabels(["#", tr("model"), "R (nm)", "D (nm)", "χ²", "p"])
        self.use_solution_button.clicked.connect(self.use_selected_solution)
        self.globals_toggle.toggled.connect(lambda _shown: self._fold_globals())
        self.solutions_table.cellDoubleClicked.connect(lambda _row, _column: self.use_selected_solution())
        self.solutions_table.itemSelectionChanged.connect(
            lambda: self.use_solution_button.setEnabled(self.solutions_table.currentRow() >= 0))
        for action, button, slot in (
            (self.export_data_action, self.export_data_step_button, self.export_data_dialog),
            (self.export_plot_action, self.export_plot_step_button, self.export_plot_dialog),
            (self.save_model_action, self.save_model_button, self.save_model_dialog),
        ):
            action.triggered.connect(slot)
            button.clicked.connect(slot)

    # -- render -----------------------------------------------------------------------------

    @staticmethod
    def _state_text(result) -> str:
        if getattr(result, "start_kept", False):  # nothing tried was better than the start: not a minimum found
            return tr("did not improve on the start values")
        if caution(result) in MISFITS:
            return tr("Optimizer converged · poor fit")
        return tr("converged") if result.converged else tr("stopped") if result.stopped else tr("not converged")

    @staticmethod
    def _chi_name(result) -> str:
        return "χ²ᵣ" if result.weighting == "sigma" else "var ln I"

    @classmethod
    def _quality_text(cls, result) -> str:
        """The whole of it, said once: in the Results box (the rail has the points and free values on their rows)."""
        return tr("{chi} {value} · {points} points · {free} free · {state}").format(
            chi=cls._chi_name(result), value=f"{result.chi2_reduced:.3g}", points=result.points, free=result.free,
            state=cls._state_text(result))

    @classmethod
    def _rail_quality(cls, result) -> str:
        """The Fit row of the rail: “χ²ᵣ 1.39 · converged”."""
        if caution(result) in MISFITS:
            return tr("poor fit") + f" · χ²ᵣ {result.chi2_reduced:.3g}"
        return trf("{chi} {value} · {state}", chi=cls._chi_name(result), value=f"{result.chi2_reduced:.3g}",
                   state=cls._state_text(result))

    def _rail_points(self, count: int) -> str:
        """The Curve row of the rail: the points in the fit; after Predict parameters, how many of them it fitted
        (it leaves out those below the network's q window)."""
        session = self.session
        best = session.solutions[0] if session.solutions and session.result is None \
            and session.solutions_are_current() else None
        if best is not None and best.points and best.points[0] != best.points[1]:
            return trf("{fitted} of {given} points fitted", fitted=best.points[0], given=best.points[1])
        if session.result is None and not session.solutions:
            return trf("{points} points in range", points=count)
        return tr("{points} points fitted").format(points=count)

    def solution_caution(self) -> str:
        """``fit_quality.caution`` of the solution of Predict parameters in Model, on the points it fitted: a poor
        fit or residuals on one side along stretches of the curve; "" for any other state (a fit, an edit after the
        search)."""
        session = self.session
        if session.result is not None or not session.solutions or not session.solutions_are_current():
            return ""
        current = next((s for s in session.solutions if s.model == session.model), None)
        if current is None:
            return ""
        return solution_caution(session.model, from_q(self._data(), self.window_start()), current.chi2)

    def render_results(self) -> None:
        self.compare_saved_fit_button.setVisible(self.session.saved_fit is not None)
        self._render_model_results()
        self.render_result_actions()  # next steps, what the fit did by itself, the folds (result_actions.py)
        notes = self.warnings_label.text()
        self.fit_notes_button.setVisible(bool(notes or not self.actions_label.isHidden()))
        self.fit_notes_button.setText(tr("Review fit warnings…") if "⚠" in notes else tr("Fit details…"))
        self.refresh_equivalent_selector()
        self.refresh_uncertainty()  # the Uncertainty and Report window (uncertainty.py)

    def _render_model_results(self) -> None:
        header = self.parameters_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # (the names are short: never cut to “R”)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        session = self.session
        result = session.result
        # What ± is, on the column itself: half the 68 % interval of Predict, or the least-squares 1σ of a fit
        shown = result is None and any(s.model == session.model for s in session.solutions)  # a solution in Model
        plus = "± 68 %" if shown else "± 1σ" if result is not None else "±"
        self.parameters_table.setHorizontalHeaderLabels(["", tr("value"), plus, tr("posterior\nmedian")])
        self.parameters_table.horizontalHeaderItem(2).setToolTip(tr(PLUS_HEADER_TIP))
        old_search = session.solutions_searched() and not session.solutions_are_current()
        search_note = ["⚠ " + tr(OTHER_MODEL if not session.searched_for_model() else
                                 "The halves, the fitting range or the left-out points changed after the search: "
                                 "the χ² of the solutions is of the points before.")] if old_search else []
        if result is None and session.solutions:
            self.quality_label.setText(trf("{solutions} below. Refine reports fit quality and uncertainties where estimable.",
                                           solutions=predict_texts.count_solutions(len(session.solutions)))
                                       + self._incomplete_note())
            current = next((s for s in session.solutions if s.model == session.model), None)
            misfit = self.solution_caution()  # a fit that misses the curve is said first, as after Refine
            if current and (misfit or any(flag.split(":")[0] in fit_names.GRAZING_FLAGS for flag in current.flags)):
                self.quality_label.setText(tr("Needs attention") + " · " + current.label)
            sizes = self._size_lines() if current else []  # which radius to report, as after Refine
            self.warnings_label.setText("\n".join((["⚠ " + tr(misfit)] if misfit else []) + self.posterior_lines()
                                                   + sizes + search_note))
            self.warnings_label.setToolTip("")
            # The rail and the box below give the count: the line under the heading says only a stale search.
            show_line(self.step_intro["results"], tr("Changed after the fit: Fit again") if old_search else "")
        elif result is None:
            saved = session.saved_fit
            if saved is None:
                self.quality_label.setText(tr("No fit yet."))
            else:
                text = trf("Saved model from {name} · {count} points", name=saved.path.name, count=saved.count)
                if saved.quality is not None:
                    metric = "χ²ᵣ" if saved.weighting == "sigma" else "var ln I"
                    text += f" · {metric} {saved.quality:.3g}"
                if saved.quality_warning:
                    text += "\n⚠ " + tr(saved.quality_warning)
                self.quality_label.setText(text)
            self.warnings_label.setText("")
            self.warnings_label.setToolTip("")
            show_line(self.step_intro["results"], "")  # the box below and the rail's “After a fit” say it
        else:
            origin = refined_text(session.refined_from, session.solutions) if session.result_is_current() else ""
            if session.result_is_current():  # after Refine with the other coupling: what the first one gave
                origin = "\n".join(filter(None, (origin, self.coupling_compared_text(result))))
            self.quality_label.setText(tr(
                "{quality}\nlog RMSE {rmse} · {evaluations} evaluations · {seconds} s · {method}"
            ).format(quality=self._quality_text(result), rmse=f"{result.log_rmse:.3g}", evaluations=result.evaluations,
                     seconds=f"{result.seconds:.1f}", method=tr("Search the ranges") if result.method == "global" else tr("Refine"))
                + (f"\n{origin}" if origin else ""))
            if session.curve is not None and session.curve.signed and session.result_selection:
                fitted_side = session.result_selection[0]
                self.quality_label.setText(self.quality_label.text() + "\n" + tr(dict(SIDES)[fitted_side]))
            if not session.result_is_current():
                self.quality_label.setText("⚠ " + tr("Changed after the fit: Fit again") + "\n" + self.quality_label.text())
            elif warning := caution(result):
                self.quality_label.setText(self.quality_label.text() + "\n⚠ " + tr(warning)
                                           + ("\n" + self.poor_fit_next(result)[0] if warning in MISFITS else ""))
            elif note := precise_data_text(result):
                self.quality_label.setText(self.quality_label.text() + "\n" + note)
            self._correlated_tip = ""
            self.warnings_label.setText("\n".join(self._size_lines() + self._height_lines(result)
                                                   + self._length_lines(result) + self._grazing_lines()
                                                   + self._warnings(result) + search_note))
            self.warnings_label.setToolTip(self._correlated_tip)
            show_line(self.step_intro["results"], "")  # the box right below has it all (and a stale fit: its warnings)
        self.quality_label.setToolTip("" if result is None and not session.solutions
                                      else predict_texts.chi2_definition() + "\n" + tr(LOG_RMSE_DEFINITION))
        self._fill_parameters(result if session.result_is_current() else None)
        self._fill_solutions()

    def _warnings(self, result) -> list[str]:
        lines = []
        if not self.session.result_model_is_current():
            lines.append("⚠ " + tr("The model was changed after this fit: the errors belong to the fitted values."))
        if not self.session.result_selection_is_current():
            lines.append("⚠ " + tr("The fitting range or the left-out points changed after this fit: "
                                   "Fit again for its quality and errors."))
        notes = self._fit_notes if self._fit_notes and self._fit_notes.get("result") is result else None
        if notes is not None:  # what the fit could not resolve by itself; terms at 0 it leaves alone (fit_edges)
            lines.extend("⚠ " + note_text(note.to_dict(), self._path_name) for note in notes["remaining"])
            lines.extend("⚠ " + text for text in (self.zero_term_text(path, result.model) for path in result.at_bounds)
                         if text)
        else:
            for path in result.at_bounds:
                lines.append("⚠ " + self._bound_line(path, result.model))
        lines.extend(self.flag_lines(result))  # values the curve does not determine, a beam tail at an edge
        if result.correlated:
            pairs = [f"{self._path_name(first)} ↔ {self._path_name(second)} ({rho:+.2f})"
                     for first, second, rho in result.correlated]
            shown = "; ".join(pairs[:CORRELATED_SHOWN])
            if len(pairs) > CORRELATED_SHOWN:  # the rest in the tooltip: a long list hides everything else
                shown += " " + trf(MORE_PAIRS, count=len(pairs) - CORRELATED_SHOWN)
            lines.append("⚠ " + tr("Strongly correlated, so the data do not separate them (fix one, or read their "
                                   "errors as a range): {pairs}.").format(pairs=shown))
            self._correlated_tip = "\n".join(pairs)
        if warning := caution(result):
            lines.append("⚠ " + tr(warning))
        elif precise_data_text(result):
            pass  # (said under the quality, with how close the model follows the curve)
        elif result.weighting == "sigma" and result.model.weighting == "file" and result.chi2_reduced > 3:
            lines.append("⚠ " + tr("χ²ᵣ well above 1: the model misses features of the curve, or σ is underestimated."))
        other_points = predict_texts.refine_points_line(result, self.session.solutions)
        if other_points:  # Predict left out the points below the network's q window: another χ²ᵣ for the same values
            lines.append(other_points)
        return lines

    def zero_term_text(self, path, model) -> str:
        """For ``path`` of a fit's ``at_bounds`` and its fitted ``model``: what a term on its lower limit 0 means and
        what to do (an amplitude: the curve does not show the term; Background: it may want to lie below zero); ""
        for any other bound. The fit stops near the limit, not on it: the nearer limit is the one it is at."""
        try:
            parameter = model.get(path)
        except (KeyError, IndexError, TypeError):
            return ""
        if not (parameter.lower == 0.0 and (not math.isfinite(parameter.upper)
                                            or parameter.value - parameter.lower <= parameter.upper - parameter.value)):
            return ""
        if path in (("globals", "res_amplitude"), ("globals", "diffuse_amplitude")):
            return trf(TERM_ABSENT, name=self._path_name(path))
        return tr(BACKGROUND_AT_ZERO) if path == ("globals", "background") else ""

    def _bound_line(self, path, model) -> str:
        """What a value on a bound of its range means, and what to do (``zero_term_text``; otherwise a wider range or
        to fix it)."""
        return self.zero_term_text(path, model) or tr(AT_BOUND_CELL).format(
            name=self._path_name(path))

    def _unused(self, path: tuple, parameter) -> bool:
        if path[0] != "globals" or parameter.free:
            return False
        return parameter.value == 0 or (path[1] in GRAZING and grazing(self.session.model) is None)

    def _size_lines(self) -> list[str]:
        """Each particle's mean radius and relative spread by number (as a microscope counts) and by intensity (V²,
        what dominates the curve), as information (Physics and Methods, section 9.3)."""
        parts = []
        for index, component in enumerate(self.session.model.components, start=1):
            values = derived_values(component)
            if values["R_number_mean_nm"] is None:
                text = f"{index}: R " + tr("not defined (the distribution rises towards small R)")
            else:
                text = f"{index}: R {_three(values['R_number_mean_nm'])} nm, σR/R {values['sigma_R_number_rel']:.2g}"
            text += f" | R {_three(values['R_intensity_mean_nm'])} nm, σR/R {values['sigma_R_intensity_rel']:.2g}"
            parts.append(text)
        if not parts:
            return []
        components = self.session.model.components
        meanings = [tr(self._r_meaning(component)) for component in components]
        said = meanings[0] if len(meanings) == 1 else "; ".join(f"{i}: {m}" for i, m in enumerate(meanings, start=1))
        return [trf(BY_NUMBER, values="; ".join(parts)), trf(WHICH_R, meanings=said)] + self._thickness_lines()

    def _thickness_lines(self) -> list[str]:
        """The thickness 2R of cylinders, with its ± when the fit is current: what microscopy calls their size."""
        result = self.session.result if self.session.result_is_current() else None
        parts = []
        for index, component in enumerate(self.session.model.components):
            if component.family not in THICKNESS_FAMILIES:
                continue
            radius, sigma = component.value("R"), (result.errors.get((index, "R")) if result is not None else None)
            shown = (format_number(2.0 * radius, 2.0 * sigma) if sigma is not None and math.isfinite(sigma)
                     else _three(2.0 * radius))
            parts.append(f"{index + 1}: {shown} nm")
        return [trf(THICKNESS, values="; ".join(parts))] if parts else []

    @staticmethod
    def _r_meaning(component) -> str:
        """What R of the table is for this component; a Gaussian by number cut at R = 0 has a larger mean."""
        mean, radius = derived_values(component)["R_number_mean_nm"], component.value("R")
        if component.law in ("gaussian", "number_gauss") and mean is not None and abs(mean - radius) > 0.005 * radius:
            return R_CUT
        return R_MEANING.get(component.law, "the mean by number")

    def _height_lines(self, result) -> list[str]:
        """The height of the islands of a fit that took H/R (Physics and Methods, section 9.14): a value the curve does
        not determine says so first."""
        if not self.session.result_is_current():
            return []
        return height_lines(island_heights(self.session.model, result),
                            poor=caution(result) in (POOR_FIT, UNFINISHED_FIT))

    def _rod_lengths(self, result) -> list:
        """``fit_uncertainty.rod_lengths`` of the current fit (Physics and Methods, section 9.14)."""
        data = self.session.data() if result is not None and self.session.result_is_current() else None
        if data is None or not data.q.size:
            return []
        return rod_lengths(self.session.model, result, float(np.min(data.q)))

    def _length_lines(self, result) -> list[str]:
        """Rods whose length the curve does not show, and the spread of lengths a length rests on."""
        lengths = self._rod_lengths(result)
        return length_lines(lengths) + spread_lines(self.session.model, lengths)

    def _grazing_lines(self) -> list[str]:
        """q₊R of the spheres, as information (the range of each sphere model is in the Physics Manual)."""
        values = qz_plus_r(self.session.model)
        if not values:
            return []
        shown = ", ".join(f"{index + 1}: {value:.2f}" for index, value in values)
        return [trf(QZ_PLUS_R, values=shown)]

    def _path_name(self, path: tuple) -> str:
        return path_name(self.session.model, path)

    def _incomplete_note(self) -> str:
        if not any(getattr(solution, "incomplete", False) for solution in self.session.solutions):
            return ""
        if any("bic" in s.flags for s in self.session.solutions):
            return "\n⚠ " + tr("Incomplete. BIC weights refer to the finished solutions.")
        return "\n⚠ " + tr("Incomplete: Predict was stopped; these are the solutions it finished, their probabilities "
                           "over those alone.")

    def _fill_parameters(self, result) -> None:
        rows = []
        predicted = None if result is not None else next(  # a solution of Predict in Model: ± from its interval
            (s for s in self.session.solutions if s.model == self.session.model and s.intervals), None)
        posterior = posterior_by_path(predicted) if predicted else {}
        reported = intervals_by_path(predicted) if predicted else {}
        loose = unconstrained_paths(predicted) if predicted else set()
        ended = at_bound_paths(predicted) if predicted else set()  # said beside the value, as after Refine
        searched = second_search_paths(predicted) if predicted else {}
        sizeless = sizeless_paths(predicted) if predicted else {}
        self.parameters_table.setColumnHidden(3, predicted is None)
        self.parameters_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.parameters_table.horizontalHeaderItem(1).setText(tr("least-squares\nvalue") if predicted else tr("value"))
        self.parameters_table.horizontalHeaderItem(1).setToolTip(tr(LEAST_SQUARES_TIP) if predicted else "")
        self.parameters_table.horizontalHeaderItem(3).setToolTip(tr(MEDIAN_TIP))
        lengths = {(entry[0], "L"): entry for entry in self._rod_lengths(result)}
        unordered = set(disordered_distances(self.session.model, result, ended))
        for path, parameter in self.session.model.parameters():
            if self._unused(path, parameter):
                continue  # an unused term (no resolution peak, no background, spheres at q_z = 0)
            error = None if result is None else result.errors.get(path)
            full = path_name(self.session.model, path, full=True)
            component = None if path[0] == "globals" else self.session.model.components[path[0]]
            full += "\n" + tr(parameter_info(component, path[1]).tip)
            why = ""
            if predicted is not None and parameter.free:
                error, why = predict_uncertainty(predicted, reported.get(path), posterior.get(path, {}))
            value, plus = value_cells(path[1], parameter.value, error, parameter.free)
            if predicted is not None and parameter.free and plus.startswith("±"):  # a lopsided interval: both sides
                sides = sides_cell(parameter.value, reported.get(path), posterior.get(path, {}))
                if sides is not None:  # (the reason or source of the interval stays in the tooltip, below the sides)
                    plus, why = sides[0], "\n".join(part for part in (sides[1], why) if part)
            if why and not plus:
                plus = "–"
            if result is not None and parameter.free and not plus:  # a free value the fit gives no error for
                plus, why = "–", predict_texts.no_error_reason(path, parameter, result, self.session.model)
            plus, why = self.flag_cell(path, result, plus, why)
            if path in lengths:  # L of a lying cylinder: not determined first (Physics and Methods 9.14)
                value, plus, why = length_cells(lengths[path], value, plus, why,
                                                self.profile_lower_limit(path, result))
                held = spread_lines(self.session.model, [lengths[path]])
                if held and plus.startswith("±"):  # the spread it rests on, beside the ±
                    spread = self.session.model.components[path[0]].value("sigma_L")
                    plus = trf(SPREAD_HELD_CELL, plus=plus, spread=f"{spread:.2g}")
                    why = why + "\n" + held[0] if why else held[0]
            if path in searched and parameter.free and path not in unordered and math.isfinite(searched[path][0]):
                other, difference = searched[path]  # another value fits about as well: not determined first
                value = trf(SEARCHED_VALUE, value=f"{parameter.value:.3g}", other=f"{other:.3g}")
                tip = SEARCHED_BETTER_TIP if difference < 0 else SEARCHED_TIP
                plus, why = "⚠", trf(tip, name=self._path_name(path), other=f"{other:.3g}",
                                     difference=f"{abs(difference):.1f}")
            hidden = path in searched
            if (path in sizeless and parameter.free and not hidden and path not in unordered and path not in ended
                    and path not in loose):  # D of particles of no determined size: not determined first
                value = trf(SIZELESS_VALUE, value=f"{parameter.value:.3g}")
                plus, why = "⚠", trf(SIZELESS_TIP, name=self._path_name(path),
                                     radius=self._path_name(sizeless[path]))
                hidden = True
            if path in unordered:  # D without neighbour order: not determined first (Physics and Methods 9.5)
                value = trf(NO_ORDER_VALUE, value=f"{parameter.value:.3g}")
                plus, why = "⚠", trf(NO_ORDER, name=self._path_name(path)) + ("\n" + why if why else "")
                hidden = True  # (its median and interval would read as a measured precision)
            if path in ended and parameter.free and path not in unordered:  # Predict: the value ended on a bound
                plus = plus + " ⚠" if plus.startswith(("±", "+")) else "⚠ " + tr("at a bound")
                bound = self.zero_term_text(path, self.session.model) or trf(AT_BOUND_CELL, name=self._path_name(path))
                why = bound + ("\n" + why if why else "")
            elif path in loose and parameter.free and plus and path not in unordered and path not in searched:
                tip = LOOSE_TERM_TIP if path[0] == "globals" else LOOSE_TIP  # (σ_q, the tail: no TEM for those)
                plus, why = plus + " ⚠", trf(tip, name=self._path_name(path)) + ("\n" + why if why else "")
            rows.append(((self._path_name(path), full), value, (plus, why),
                         None if hidden else posterior.get(path)))  # (its narrow interval would mislead)
        self.parameters_table.setRowCount(len(rows))
        self._row_paths = [path for path, parameter in self.session.model.parameters()
                           if not self._unused(path, parameter)]
        for line, ((name, full), value, (plus, why), sampled) in enumerate(rows):
            self.parameters_table.setItem(line, 0, _item(name, full))
            self.parameters_table.setItem(line, 1, _item(value))
            self.parameters_table.setItem(line, 2, _item(plus, why))
            median = (fit_names.interval_values(sampled["median"], sampled.get("low68"), sampled.get("high68"))[0]
                      if sampled else "—")
            interval = (fit_names.interval_text(sampled["median"], sampled["low68"], sampled["high68"])
                        if sampled and "low68" in sampled else "")
            self.parameters_table.setItem(line, 3, _item(median, interval))
        self._fold_globals()

    def _fold_globals(self) -> None:
        """Every row shown but the background and resolution ones, which fold under a toggle; the page scrolls."""
        rows = [line for line, path in enumerate(self._row_paths) if path[0] == "globals"]
        fold_rows(self.parameters_table, self.globals_toggle, rows, trf("Background and resolution ({n})", n=len(rows)))

    def _fill_solutions(self) -> None:
        solutions = self.session.solutions
        self.solutions_title.setVisible(bool(solutions))
        self.solutions_table.setVisible(bool(solutions))
        self.use_solution_button.setVisible(bool(solutions))
        curve = self.session.curve
        searched = self.session.solutions_searched()  # its χ²ᵣ computed here (run.py); else Analyze's fit
        predicted = any(s.points or s.probability is not None for s in solutions) or not searched
        chi = "χ²ᵣ" if predicted or curve is None or curve.sigma is not None else "var ln I"
        bic = any("bic" in s.flags for s in solutions)
        weight = tr(fit_names.BIC_WEIGHT) if bic else "p"
        self.solutions_table.setHorizontalHeaderLabels(["#", tr("model"), "R (nm)", "D (nm)", chi, weight])
        for column, tip in ((2, tr(predict_texts.SIZES_TIP)), (3, tr(predict_texts.SIZES_TIP)),
                            (4, predict_texts.chi2_definition() if chi == "χ²ᵣ" else ""), (5, weight if bic else tr(predict_texts.P_TIP))):
            self.solutions_table.horizontalHeaderItem(column).setToolTip(tip)
        self.solutions_table.setColumnHidden(5, not any(s.probability is not None for s in solutions))
        shown = tuple(solutions)
        fresh = shown != getattr(self, "_solutions_shown", None)
        self._solutions_shown = shown
        self.solutions_table.setRowCount(len(solutions))
        labels = numbered_labels(solutions)
        for line, solution in enumerate(solutions):
            radii, distances = predict_texts.sizes_cells(solution.model, solution)  # every population, by radius
            tip = tr("From {source}.").format(source=tr(solution.source))
            for extra in (predict_texts.points_text(solution.points), predict_texts.differing_tip(solution, solutions)):
                if extra:
                    tip += " " + (extra if extra.endswith(".") else trf(predict_texts.POINTS, points=extra))
            if not searched:
                tip += " " + tr(ANALYZE_CHI2)
            if solution.deviation > 0.01:
                tip += " " + tr("This model differs from the solution by up to {percent} %.").format(
                    percent=f"{100 * solution.deviation:.3g}")
            alone = solution.tried == 1 and len(solutions) == 1  # one composition tried: p is no finding
            if alone and not bic:
                tip += " " + tr(predict_texts.ONLY_ONE)
            if getattr(solution, "incomplete", False):
                tip += " " + (tr("Incomplete. BIC weights refer to the finished solutions.") if bic else
                              tr("Incomplete: Predict was stopped; its probability is over the solutions finished."))
            cells = (str(line + 1), labels[line], radii, distances,
                     f"{solution.chi2:.3g}" if math.isfinite(solution.chi2) else "—",
                     "—" if solution.probability is None or (alone and not bic) else f"{solution.probability:.2f}")
            for column, text in enumerate(cells):
                self.solutions_table.setItem(line, column, _item(text, tip))
        if fresh or self.solutions_table.currentRow() < 0:  # new solutions: the one in Model is selected
            line = next((line for line, solution in enumerate(solutions) if solution.model == self.session.model), -1)
            if line >= 0:
                self.solutions_table.selectRow(line)
        self.use_solution_button.setEnabled(0 <= self.solutions_table.currentRow() < len(solutions))

    def use_selected_solution(self) -> None:
        line = self.solutions_table.currentRow()
        if not 0 <= line < len(self.session.solutions):
            return
        solutions = list(self.session.solutions)
        self.session.use_solution(line)
        self._model_changed(editor=True)
        self._status(lambda: tr("{model} is in Model (Undo brings the previous one back).").format(
            model=numbered_labels(solutions)[line]), "ok")

    # -- save -------------------------------------------------------------------------------

    def _save_path(self, title: str, name: str, filters: str):
        """Asks where to save, starting in the folder of the last save, else of the last curve opened, else
        of this curve, else the home folder (Save Model works without a curve)."""
        curve = self.session.curve
        folder = start_folder(self._remembered("save_folder"), self._remembered("folder"),
                              InSituSourceFrame.from_token(curve.path).path.parent
                              if curve is not None and curve.path else None)
        path, _ = QFileDialog.getSaveFileName(self, tr(title), str(folder / free_name(folder, name)), filters)
        if path:
            self._remember(save_folder=str(Path(path).parent))
        return path

    def _stem(self) -> str:
        curve = self.session.curve
        return (source_stem(curve.path) if curve.path else Path(curve.name).stem) if curve is not None else "fit"

    def export_data_dialog(self, path=None):
        if self.reviewing_unit() or not self.commit_fit_inputs():
            return None
        data = self._data()
        if data is None or not data.q.size:
            self._status(tr("Open a curve first."), "warning")
            return None
        if not path:
            folder = self._curve_folder(self.session.curve)
            prefix = folder.replace("/", "_") + "_" if folder else ""
            path = self._save_path("Save Curve and Parameters…", f"{prefix}{self._stem()}_fit.csv", SAVE_DATA_FILTER)
        if not path:
            return None
        names, table = export_table(self.session.model, data)
        record = fit_record(self.session.model, data, self.session.curve, side=self.session.side,
                            q_range=self.session.q_range,
                            result=self.session.result if self.session.result_is_current() else None,
                            excluded=self.session.excluded, curve_table=(names, table))
        record.update(self.solutions_record(record))
        record["displayed_model_state"] = model_state(self.session)
        saved = self.session.saved_fit
        if saved is not None:
            record["parent_fit_record"] = {"path": str(saved.path), "sha256": saved.sha256}
        if Path(path).suffix.lower() == ".h5":  # NXcanSAS: the points fitted and the model, q in 1/nm
            curves = fit_curves(self.session.model, data, record, self._stem())
            write = lambda target: write_curves(target, curves)  # noqa: E731
        else:
            lines = export_header(record, record_path_of(path).name)  # where the numbers come from, on the table
            write = lambda target: np.savetxt(  # noqa: E731
                target, table, delimiter=",", header="\n".join([*lines, ",".join(names)]), comments="", fmt="%.17g")
        try:
            record_path = write_pair(path, write, record)
            methods_path = self.write_methods_beside(path)  # the paragraphs of Copy Methods Text (methods_copy.py)
        except OSError as exc:
            return self._save_failed(exc)
        if methods_path is not None:
            self._status(lambda: trf("Saved {name}, its record {record} and the methods text {methods}.",
                                     name=Path(path).name, record=record_path.name, methods=methods_path.name),
                         "ok", action=folder_action(path))
            return path
        self._status(lambda: tr("Saved {name} and its record {record}.").format(name=Path(path).name, record=record_path.name),
                     "ok", action=folder_action(path))
        return path

    def export_plot_dialog(self, path=None):
        """The plot with its residuals as one figure (``figure_export.py``): PNG, SVG or PDF."""
        if self.reviewing_unit():
            return None
        if self.session.curve is None:
            self._status(lambda: tr("Open a curve to save a plot. For parameters alone, choose Save → Model…"), "warning")
            return None
        if not self.commit_fit_inputs():
            return None
        state = model_state(self.session)
        suffix = {"unfitted": "trial", "fitted": "fit"}.get(state, state)
        path = path or self._save_path("Save Plot", f"{self._stem()}_{suffix}.png", PLOT_FILTER)
        if not path:
            return None
        return self.write_figure(path)

    def save_model_dialog(self, path=None):
        if self.reviewing_unit() or not self.commit_fit_inputs():
            return None
        path = path or self._save_path("Save Model", f"{self._stem()}_model.json", "Fit model (*.json)")
        if not path:
            return None
        try:
            record = model_to_dict(self.session.model)
            record.update(record_type="model_preset", displayed_model_state=model_state(self.session))
            write_text_whole(path, json.dumps(record, indent=2))
        except OSError as exc:
            return self._save_failed(exc)
        self._status(lambda: tr("Saved {name}.").format(name=Path(path).name), "ok", action=folder_action(path))
        return path

    def _save_failed(self, exc: OSError) -> None:
        self._status(lambda: tr("Could not save: {error}").format(error=exc), "error")
        return None


__all__ = ["FitResultsMixin", "start_folder"]

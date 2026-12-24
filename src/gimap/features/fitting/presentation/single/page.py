"""The single-curve page of Fitting: Curve → Model → Fit → Results, the plot and the residuals.

Built like Analyze: the steps on the left (each says where it stands), the plot on the right — the
points (those outside the fitting range paler), the model over the whole curve and, on demand,
each of its terms; the orange band is the fitting range and can be dragged — and the residuals
below. Fitting itself (four methods, one Fit button) is in ``run.py``; results and export in
``results.py`` (the solutions: ``solutions_export.py``; the figure: ``figure_export.py``); a project in ``project.py``;
Undo and Redo in ``history.py``. A CSV whose header does not say which columns are q, I and σ is shown, and the
columns are asked for (``curve_columns_dialog.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Optional

import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QFileDialog, QInputDialog, QMenu, QShortcut, QWidget

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.peak_table import show_peak_table
from src.gimap.app.presentation.i18n import tr, trf
from ..unit_texts import read_error
from src.gimap.app.presentation.task_runner import TaskRunner

from ...application.fit_quality import caution
from ...application import COLUMNS_TO_CHOOSE, CURVE_SUFFIXES, LoadCurveRequest, is_curve_file
from ...application.models import InSituSourceFrame
from ...application.single_fit import (
    ANALYZE_SIDES,
    FAMILIES,
    SIDES,
    Curve,
    fit_scales,
    fitted_parameters,
    model_from_dict,
    model_from_solution,
    model_to_dict,
)
from ..curve_columns_dialog import choose_columns
from ..views.fit_page_view import FitPageView
from ..views.step_widgets import show_line
from .curve_info import CurveInfoMixin
from .curve_unit import CurveUnitMixin
from ...application.curve_units import CHOSEN, FROM_SETTING
from .drops import CurveDropMixin, SplitterMemoryMixin
from .exclusion import FitExclusionMixin
from .figure_export import FigureExportMixin
from .history import HistoryMixin
from .predict import PredictPageMixin
from .predict_texts import FIRST_RAIL, count_solutions, first_by
from .project import FitProjectMixin
from .solution_texts import numbered_labels
from .solutions_export import SolutionsExportMixin
from .method_hint import MethodHintMixin
from .methods_copy import FitMethodsCopyMixin
from .equivalent_solutions import EquivalentSolutionsMixin
from .result_actions import ResultActionsMixin
from .model_editor import FitModelEditor
from .plotting import FitPlotMixin
from .posterior_check import PosteriorCheckMixin
from .results import FitResultsMixin
from .run import FitRunMixin
from .saved_fit import compare_saved_fit, open_saved_fit
from .session import FitSession, Solution, model_label
from .tail_ranges import TailRangesMixin
from .background_sign import BackgroundSignMixin
from .uncertainty import UncertaintyMixin

CURVE_FILTER = "Curves ({});;All files (*)".format(" ".join(f"*{suffix}" for suffix in CURVE_SUFFIXES))
"""The curve files the reader takes (``application.CURVE_SUFFIXES``: .dat, .txt, .csv, NXcanSAS .h5)."""
NOT_CHOSEN = "{name} was not opened: its columns were not chosen."
TOAST_LEVELS = ("warning", "error")
"""Outcomes said in a notice as well as in the status line; an outcome without a button (Open Folder) that went
well is said in the status line only — one place, not two that overlap."""
CHOOSE_CURVE = "{name} holds {count} curves. Which one is to be fitted?"
"""An NXcanSAS file of several curves (Open Curve…, a dropped file): asked once, by the curves' titles."""
CHOOSE_MEASURED = "{name} holds {count} measured curves (and the models fitted to them). Which one is to be fitted?"
"""A file of fits (the points fitted and the model of each): only its measured curves are offered, the first chosen."""
PREFERENCES_KEY = "fitting_single_page"
LOGNORMAL_START = ("Sizes now a log-normal by number with the solution's mean and spread by number (Median R, σ(ln R)): "
                   "Refine runs from there. Undo brings the solution back.")
"""Results ▸ Refine with Log-normal Sizes (``show_solution`` with ``row["sizes"]``)."""
STARTING_MODEL = "Starting model, not set up yet"
"""The Model step while its model is the starting guess (nobody set it up, nor was it fitted)."""


def _saved_source(token):
    try:
        return InSituSourceFrame.from_token(str(token))
    except (ValueError, TypeError):
        return None  # damaged saved mappings must not prevent startup or bypass the reader's error report


SUBSTRATE_AFTER_PREDICT = ("Substrate changed after Predict parameters: Fit refines the values in Model on it; "
                           "Predict Parameters searches again with it.")


class FitPage(CurveDropMixin, SplitterMemoryMixin, QWidget, FitPageView, FitRunMixin, FitResultsMixin,
              FitExclusionMixin, PredictPageMixin, MethodHintMixin, EquivalentSolutionsMixin, ResultActionsMixin,
              CurveUnitMixin, CurveInfoMixin, FitPlotMixin, FitProjectMixin, SolutionsExportMixin, FigureExportMixin,
              HistoryMixin, UncertaintyMixin, PosteriorCheckMixin, TailRangesMixin, BackgroundSignMixin,
              FitMethodsCopyMixin):
    curveOpened = pyqtSignal(str)
    """The file of the curve now on the page (In-situ series takes its set-up from it)."""
    importCurvesRequested = pyqtSignal(object)
    """Preview selected files and explicitly choose their column layout for batch fitting."""
    seriesRequested = pyqtSignal(str, str)
    """Every curve of a folder (folder, file pattern) in In-situ series, each fitted from this page's model."""
    """Open 1D Predict for a list of curves."""

    def __init__(self, view_model, *, preferences=None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.view_model = view_model
        self.preferences = preferences
        self.session = FitSession()
        self._status_text: Optional[Callable[[], str]] = None
        """Makes the status line again in another interface language (``refresh_language``)."""
        self.tasks = TaskRunner(self)
        self.setup_ui(self)
        self.model_editor = FitModelEditor(self, commit_inputs=self.commit_fit_inputs)
        self.model_host.addWidget(self.model_editor)
        family_menu = QMenu(self.add_component_button)
        for key, (name, _keys) in FAMILIES.items():
            family_menu.addAction(tr(name), lambda family=key: self.model_editor.add_component(family))
        self.add_component_button.setMenu(family_menu)
        for key, text in SIDES:
            self.side_combo.addItem(tr(text), key)
        self.residual_plot.plot.setXLink(self.plot.plot)
        for button in (self.residual_plot.zoom_button, self.residual_plot.marks_button, self.residual_plot.reset_button):
            button.hide()
        self.residual_plot.legend.hide()
        self.setAcceptDrops(True)  # a curve file dropped here opens (``drops.py``)
        self.setup_component_plot()
        self._connect()
        self._gisaxs_cut = False
        self.setup_predict()
        self.setup_equivalent_solutions()
        self.setup_run()
        self.setup_results()
        self.setup_solutions_export()
        self.setup_uncertainty()  # correlations, χ² profile and the fit report (uncertainty.py)
        self.setup_methods_copy()  # Copy Methods Text (methods_copy.py)
        self.setup_posterior_check()  # the MCMC check of a solution or a fit (posterior_check.py)
        self.setup_result_actions()
        self.setup_exclusion()
        self.setup_curve_unit()  # the unit of q of files without one in their header (curve_unit.py)
        self._restore()
        self._render_all()

    def _connect(self) -> None:
        self.open_saved_fit_action.triggered.connect(lambda: open_saved_fit(self))
        self.compare_saved_fit_button.clicked.connect(lambda: compare_saved_fit(self))
        self.open_button.clicked.connect(self.open_curve_dialog)
        self.import_curves_action.triggered.connect(lambda: self.importCurvesRequested.emit([]))
        self.open_curve_step_button.clicked.connect(self.open_curve_dialog)
        self.open_folder_step_button.clicked.connect(lambda: self.seriesRequested.emit("", ""))
        self.load_model_action.triggered.connect(self.load_model_dialog)
        self.undo_button.clicked.connect(self.undo)
        self.redo_button.clicked.connect(self.redo)
        self.step_rail.stepChosen.connect(self.show_step)
        self.side_combo.activated.connect(lambda _index: self.set_side(self.side_combo.currentData()))
        self.range_min_spin.valueChanged.connect(lambda _value: self._range_typed())
        self.range_max_spin.valueChanged.connect(lambda _value: self._range_typed())
        self.whole_range_button.clicked.connect(lambda: self.set_range(None))
        self.plot.windowChanged.connect(self._band_dragged)
        self.plot.log_x_check.toggled.connect(self._log_x_toggled)
        self.plot.log_check.toggled.connect(lambda _on: self._redraw())
        self.show_ranges_check.toggled.connect(self.model_editor.set_show_ranges)
        self.model_editor.edited.connect(self._model_edited)
        self.model_editor.message.connect(lambda text, level: self._status(text, level))
        for keys, slot in (("Ctrl+Z", self.undo), ("Ctrl+Shift+Z", self.redo), ("Ctrl+Y", self.redo),
                           ("Ctrl+Return", self.run_fit)):  # File ▸ Open Data opens a curve while Fitting is shown
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)

    # -- steps ----------------------------------------------------------------------------

    def show_step(self, key: str) -> None:
        if self.reviewing_unit():
            key = "curve"
        self.step_rail.set_current(key)
        self.step_stack.setCurrentWidget(self.unit_wait_page if self.reviewing_unit() else self.step_pages[key])

    def _refresh_steps(self) -> None:
        session, data = self.session, self._data()
        self.refresh_predict_cut()
        curve = session.curve
        self._show_curve_identity(curve)
        # The rail says where each step stands; a step's own line only what it does not (the curve's name: the chip).
        check_file = self._curve_rail(curve, data)
        count = len(session.model.components)
        names = model_label(session.model)
        free = len(fitted_parameters(session.model))  # those the fit takes (an H/R the curve does not see: not)
        self.step_rail.set_state("model", "ok" if count else "warn", f"{names} · " + tr("{free} free").format(free=free))
        show_line(self.step_intro["model"], "" if session.edited else tr(STARTING_MODEL))  # its values: only a start
        result, solutions = session.result, session.solutions
        # Solutions count as a fit only when searched here, and only on the points they were searched on.
        searched, current = session.solutions_searched(), session.solutions_are_current()
        self.refresh_solutions_export()
        stale = tr("Changed after the fit: Fit again")
        if self.fit_running():
            self.step_rail.set_state("fit", "busy", tr("Fitting …"))
        elif result is not None and not session.result_is_current():
            self.step_rail.set_state("fit", "warn", stale)
        elif result is not None and result.stopped:
            self.step_rail.set_state("fit", "warn", tr("Stopped: the best values so far are kept"))
        elif result is not None:
            self.step_rail.set_state("fit", "warn" if caution(result) else "ok", self._rail_quality(result))
        elif searched and not current:
            self.step_rail.set_state("fit", "warn", stale)
        elif searched:
            best = solutions[0]
            self.step_rail.set_state("fit", "warn" if current and self.solution_caution() else "ok", trf(
                FIRST_RAIL[first_by(best)], solutions=count_solutions(len(solutions)),
                model=numbered_labels(solutions)[0],
                chi="χ²ᵣ" if best.points or curve is None or curve.sigma is not None else "var ln I",
                value=f"{best.chi2:.3g}" if np.isfinite(best.chi2) else "—"))
        elif solutions:  # a solution of Analyze: its χ² is Analyze's, not of a fit here
            self.step_rail.set_state("fit", "pending", tr("From Analyze: Fit to refine it"))
        elif check_file:
            self.step_rail.set_state("fit", "warn", tr("Check the curve first"))
        else:
            self.step_rail.set_state("fit", "pending", tr("Ready to fit") if curve is not None
                                    else tr("Choose a method, then Fit"))
        if result is not None:
            current_result = session.result_is_current()
            review = current_result and caution(result)
            self.step_rail.set_state("results", "ok" if current_result and not review else "warn",
                                     tr("Needs attention") if review else "" if current_result else stale)
        elif searched:
            misfit = current and self.solution_caution()
            self.step_rail.set_state("results", "ok" if current and not misfit else "warn",
                                     tr("Needs attention") if misfit else
                                     (tr("1 solution") if len(solutions) == 1 else
                                      trf("{solutions} to compare", solutions=count_solutions(len(solutions))))
                                     if current else stale)
        else:
            self.step_rail.set_state("results", "pending", tr("After a fit"))
        self.refresh_history_buttons()  # with the step each would take (history.py)
        if self._starting_model_visible():
            if curve is None:
                self.step_rail.set_state("model", "pending", tr("Choose a model after opening a curve"))
            elif count:
                self.step_rail.set_state("model", "pending", trf("Starting model · {model}", model=names))
                show_line(self.step_intro["model"], tr("Check the particle shape, then go to Fit to choose a method."))
        pending = self._show_unit_review()
        ready = curve is not None and not pending and not self.fit_running()
        self.fit_button.setEnabled(ready)
        self.fit_step_button.setEnabled(ready)
        self._refresh_method_hint()

    # -- the curve ------------------------------------------------------------------------

    def open_curve_dialog(self) -> None:
        start = str(self._remembered("folder") or "")
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Open One or More Curves"), start,
                                                CURVE_FILTER + ";;" + tr("Saved fit records (*.json)"))
        curves = [path for path in paths if is_curve_file(Path(path))]
        if len(curves) > 1:  # several: the import preview, as for several dropped files
            self.importCurvesRequested.emit(curves)
        elif paths:
            self.open_curve_file(curves[0] if curves else paths[0])

    def open_curve_file(self, path) -> bool:
        """Open Curve… and a dropped file: an NXcanSAS file of several curves asks which one (by their titles)."""
        if show_peak_table(self, [path]):
            return True
        if Path(path).suffix.lower() == ".json":
            return open_saved_fit(self, path)
        titles, measured = (), ()
        if Path(path).suffix.lower() not in (".dat", ".txt"):
            try:
                preview = self.view_model.inspect_curve_table(path)
                titles, measured = preview.curve_titles, preview.measured_curves
            except (OSError, ValueError, RuntimeError):
                titles = ()  # open_curve says why the file cannot be read
        fits = len(measured) < len(titles)  # a file of fits: its measured curves, not the models beside them
        if len(titles) > 1 and len(measured) == 1:
            path = InSituSourceFrame(Path(path), frame_index=measured[0]).token
        elif len(titles) > 1 and measured:
            items = [f"{index + 1}: {titles[index]}" for index in measured]
            chosen, ok = QInputDialog.getItem(self, tr("Choose a Curve"), trf(
                CHOOSE_MEASURED if fits else CHOOSE_CURVE, name=Path(path).name, count=len(measured)), items, 0, False)
            if not ok:
                return False
            path = InSituSourceFrame(Path(path), frame_index=measured[items.index(chosen)]).token
        self._needs_columns = False
        self._opening_file = True
        try:
            if self.open_curve(path):
                return True
        finally:
            self._opening_file = False
        if not getattr(self, "_needs_columns", False):
            return False
        chosen = choose_columns(self, path, self.view_model.inspect_curve_table, self.unit_setting())
        if chosen is None:
            self._status(lambda: tr(NOT_CHOSEN).format(name=Path(path).name), "warning")
            return False
        columns, unit = chosen
        return self.open_curve(InSituSourceFrame(Path(path), columns=columns).token, unit=unit, chosen=True)

    def open_curve(self, path, side: Optional[str] = None, *, unit: Optional[str] = None, chosen=False,
                   substrate=None, shape: Optional[Mapping] = None) -> bool:
        """Load a curve file (Analyze's cuts: q in Å⁻¹, signed); ``side`` as Analyze names it. Its q is read in the
        unit its header states, else in ``unit`` (the one it was saved with) or the setting (``curve_unit.py``)."""
        path = Path(path)
        source = _saved_source(path)
        name = source.display_name if source is not None else path.name.split("::gimap", 1)[0]
        manual = getattr(self, "_opening_file", False)
        request = LoadCurveRequest(path, unit or self.unit_setting(), keep_missing_sigma=True)
        outcome = self.view_model.read_series_curve(request) if manual else self.view_model.load_curve(request)
        self._needs_columns = outcome.error is not None and outcome.error.message == COLUMNS_TO_CHOOSE
        if outcome.error is not None:  # (columns to choose: Open Curve… asks next, open_curve_file)
            self._status(lambda: tr("Could not open {name}: {reason}").format(name=name, reason=read_error(outcome.error.message)),
                         "info" if outcome.error.message == COLUMNS_TO_CHOOSE else "error")
            return False
        loaded = outcome.value
        if chosen and loaded.q_unit_from == FROM_SETTING:
            from dataclasses import replace
            loaded = replace(loaded, q_unit_from=CHOSEN)
        curve = self._loaded_curve(loaded, path, name)
        if manual and loaded.q_unit_from == FROM_SETTING:
            self.cancel_unit_review()
            self._review_unit(curve, loaded, source, side)
            return True
        if manual or chosen:
            self.view_model.accept_loaded_curve(name, loaded)
        return self._show_loaded_curve(curve, loaded, source, side, unit, substrate, shape)

    def show_imported_curve(self, source, loaded):
        from dataclasses import replace
        if loaded.q_unit_from == FROM_SETTING:
            loaded = replace(loaded, q_unit_from=CHOSEN)
        curve = self._loaded_curve(loaded, source.token, source.display_name)
        self.view_model.accept_loaded_curve(curve.name, loaded)
        return self._show_loaded_curve(curve, loaded, source, None, None)

    @staticmethod
    def _loaded_curve(loaded, path, name, *, verified_sha256=None):
        made = (getattr(loaded, "observation", None) or {}).get("curve_source") or {}
        if made.get("format") == "NXcanSAS" and int(made.get("curves_in_file") or 1) > 1:  # which of its curves
            name = f"{Path(str(made.get('path'))).name} · curve {made.get('curve')}"  # a name, as records keep it
        return Curve.from_arrays(loaded.q, loaded.intensity, loaded.error, name=name, path=str(path),
                                 unit=loaded.q_source_unit, dq=loaded.dq, unit_from=getattr(loaded, "q_unit_from", ""),
                                 rows_left_out=getattr(loaded, "rows_left_out", 0), columns=made.get("columns"),
                                 verified_sha256=verified_sha256)

    def _show_loaded_curve(self, curve, loaded, source, side, unit, substrate=None, shape=None) -> bool:
        self._clear_open_notice()
        self.cancel_unit_review()
        path, name = curve.path, curve.name
        self.discard_fit_edits()
        self._track_starting_model(curve)
        self._halt_fit()  # a fit of the curve before stops; what it brings back is not kept (run.py)
        self.session.set_curve(curve)
        self._project_digest = None
        self.reset_cut_flags()  # even the same path can hold a new cut
        self._cut_record = (curve, dict(getattr(loaded, "observation", None) or {}))
        self.follow_cut_geometry(getattr(loaded, "observation", None), name, substrate)  # αi, αf, λ (and substrate)
        self.follow_given_shape(shape)  # (the particle shape the automatic analysis of the frame was given)
        if side is not None and curve.signed:  # a curve with one side has no halves to choose from
            self.session.side = ANALYZE_SIDES.get(side, side if side in dict(SIDES) else "mean")
        tail_note = self.tail_for_background(getattr(loaded, "observation", None))  # (tail_ranges.py)
        opening = [(tail_note, {})] if tail_note else []
        data = self._data()
        if data is not None and data.q.size >= 3:
            self.follow_tail(data)  # the beam tail's ranges nobody chose follow this curve (tail_ranges.py)
        if sign := self.background_for_subtraction(getattr(loaded, "observation", None), data):  # (background_sign)
            opening.append(sign)
        if not self.session.edited and data is not None and data.q.size >= 3:
            self.session.model = fit_scales(self.session.model, data)  # the starting model at the curve's level
        self._initial_model = self.session.model
        self._follow_saved_unit()
        self._remember(folder=str(source.path.parent), curve={"path": str(path), "side": self.session.side,
                                                       "unit": curve.source_unit})
        self._render_all()
        self._log(tr("Opened {name}: {points} points").format(name=name, points=curve.q.size))
        self._curve_opened_step(getattr(loaded, "observation", None))  # Predict first for a GISAXS cut (method_hint)
        self._remember_curve()
        note = self._saved_unit_note(unit)  # a header that states another unit than the one saved
        self._opened_status(self._curve_title(curve), note, opening=opening)  # (curve_info.py)
        self.curveOpened.emit(str(path))
        return True

    def set_side(self, side: str) -> None:
        self.session.side = side
        self.session.result = None
        self._remember_curve()
        self._render_all()

    def _remember_curve(self) -> None:
        curve = self.session.curve
        if curve is not None and curve.path and not self.reviewing_unit():
            self._remember(curve={"path": curve.path, "side": self.session.side, "unit": curve.source_unit, "chosen": curve.unit_from == CHOSEN,
                                  "q_range": None if self.session.q_range is None else list(self.session.q_range),
                                  "excluded": sorted(self.session.excluded)})

    def set_range(self, q_range, *, record: bool = True, coalesce: bool = False) -> None:
        """``record=False``: set again from a project or the last session (not a step of Undo); ``coalesce``:
        a drag or typing, one step of Undo with the range changes just before it."""
        self.session.set_range(q_range, record=record, coalesce=coalesce)
        self._remember_curve()
        self._render_all()

    def _range_typed(self) -> None:
        low, high = self.range_min_spin.value(), self.range_max_spin.value()
        if high > low:
            self.set_range((low, high), coalesce=True)

    def _band_dragged(self, low: float, high: float) -> None:
        self.set_range((max(low, 0.0), high), coalesce=True)

    def _log_x_toggled(self, on: bool) -> None:
        self.residual_plot.log_x_check.setChecked(on)
        self._redraw()

    def _data(self):
        try:
            return self.session.data()
        except ValueError:
            return None

    # -- the model ------------------------------------------------------------------------

    def _model_edited(self, model) -> None:
        old = self.session.model
        if self.session.set_model(model, label=("an edit in Model", {})):
            self._model_changed()
            if (model.substrate != old.substrate and self.session.solutions_searched() and self.method() != "predict"
                    and self.predict_available()):  # after Predict the method is Refine: said, with the way back
                self._status(lambda: tr(SUBSTRATE_AFTER_PREDICT), "info",
                             action=(tr("Predict Parameters"), self._predict_after_poor_fit))
            if (model.resolution_mode, model.weighting) != (old.resolution_mode, old.weighting):
                try:
                    self.session.data()
                except ValueError as exc:
                    self._status(tr(str(exc)), "warning")

    def _model_changed(self, *, editor: bool = False) -> None:
        if editor:
            self.discard_fit_edits()
            result = self.session.result if self.session.result_is_current() else None
            self.model_editor.set_model(self.session.model, result.errors if result else {},
                                        result.at_bounds if result else ())
        self._remember(model=model_to_dict(self.session.model))
        self._fill_curve_card()
        self._redraw()
        self._refresh_steps()
        self.render_results()

    def set_model(self, model, *, message=None, label: tuple = ()) -> None:
        """``message``: the status line (or a function that makes it), when one is wanted; ``label``: what the
        change is, named by Undo (``Snapshot.label``)."""
        if self.session.set_model(model, label=label):
            self._model_changed(editor=True)
        if message:
            self._status(message, "ok")

    def show_solution(self, row: dict) -> bool:
        """A solution of Analyze's automatic analysis (Results ▸ Show in Fitting) as the model."""
        try:
            model, deviation = model_from_solution(row, self.session.model)
        except (ValueError, KeyError, TypeError) as exc:
            self._status(lambda reason=str(exc): tr("Could not use this solution: {reason}").format(reason=reason), "error")
            return False
        self.session.solutions = [Solution(model, float(row.get("best_chi2_weighted") or np.nan), "Analyze", deviation)]
        self.session.predict_run = {"reproduction": row["reproduction"]} if row.get("reproduction") else None
        self.session.solutions_selection = None  # not searched here: its χ² is Analyze's, of Analyze's points
        self.session.result = None  # as when a solution is chosen in Results: a new start
        self.session.refined_from, self.session.model_from = None, 0
        self.set_model(model, label=("Analyze's solution in Model", {}))
        self._refresh_steps()  # also when the model was already this one
        self.render_results()
        self.show_step("model")
        if row.get("sizes") == "lognormal_median":  # Results ▸ Refine with Log-normal Sizes: a start, refined at once
            self._status(lambda: tr(LOGNORMAL_START), "ok")
            self.run_fit("local")
            return True
        if model.predict_level is not None and np.isfinite(deviation) and deviation > 1e-6:
            self._status(lambda: trf("This model differs from the solution by up to {percent} %.",
                                     percent=f"{100 * deviation:.3g}"), "warning")
        else:
            self._status(lambda: self._deviation_text(model_label(model), deviation),
                         "ok" if deviation <= 0.01 else "warning")
        return True

    @staticmethod
    def _deviation_text(label: str, deviation: float) -> str:
        if not np.isfinite(deviation) or deviation <= 0.01:
            return tr("{model} is in Model; this model draws the same curve.").format(model=label)
        return tr("{model} is in Model as a start: this model differs from the solution by up to {percent} % "
                  "(the upright cylinder here weights radii by R⁴). Fit to refine it.").format(
            model=label, percent=f"{100 * deviation:.3g}")

    def load_model_dialog(self) -> None:
        if self.reviewing_unit():
            return
        import json

        path, _ = QFileDialog.getOpenFileName(self, tr("Load Model"), str(self._remembered("folder") or ""),
                                              "Fit model (*.json);;All files (*)")
        if not path:
            return
        try:
            model = model_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._status(lambda reason=str(exc): tr("Could not load the model: {reason}").format(reason=reason), "error")
            return
        self.session.model_from = None
        self.set_model(model, message=lambda: tr("Loaded the model from {name}.").format(name=Path(path).name),
                       label=("the model from {name}", {"name": Path(path).name}))

    # -- the plot -------------------------------------------------------------------------

    def _render_all(self, *, preserve_view: bool = False) -> None:
        session = self.session
        curve = session.curve
        if self.reviewing_unit():
            self._refresh_steps()
            return
        self._show_left_out()
        self.side_combo.setCurrentIndex(max(0, self.side_combo.findData(session.side)))
        signed = curve is not None and curve.signed
        self.open_curve_step_button.setVisible(curve is None)  # afterwards: Open Curve… in the command bar
        self.open_folder_step_button.setVisible(curve is None)  # afterwards: Results ▸ Fit Every Curve in This Folder…
        self.open_hint.setVisible(curve is None)
        for control in self.range_controls:
            control.setVisible(curve is not None)
        self.side_combo.setVisible(signed)
        self.side_label.setVisible(signed)
        self._fill_curve_card()
        result = session.result if session.result_is_current() else None  # errors only of a fit that still holds
        self.model_editor.set_model(session.model, result.errors if result else {}, result.at_bounds if result else ())
        self._redraw(preserve_view=preserve_view)
        self._refresh_steps()
        self.render_results()

    # -- status, log, preferences ---------------------------------------------------------

    def _status(self, text, level: str = "info", action=None):
        """The status line and the log; a toast for outcomes (``action``: e.g. Open Folder after a save).
        ``text``: the line, or a function that makes it — made again after a switch of the interface language."""
        self._status_text = text if callable(text) else None
        text = text() if callable(text) else text
        self.status_label.setText(text)  # one line, shortened to fit; its tooltip has it whole
        self._log(text)
        if (level in TOAST_LEVELS or (level == "ok" and action is not None)) and self.isVisible():
            return show_toast(self.window(), text, level=level, action=action, refresh=self._status_text)

    def _log(self, text: str) -> None:
        from datetime import datetime

        self.log_view.appendPlainText(f"[{datetime.now():%H:%M:%S}] {text}")

    def _remembered(self, key: str):
        stored = self.preferences.get(PREFERENCES_KEY, {}) if self.preferences is not None else {}
        return stored.get(key) if isinstance(stored, dict) else None

    def _remember(self, **values) -> None:
        if self.preferences is None:
            return
        stored = self.preferences.get(PREFERENCES_KEY, {})
        stored = dict(stored) if isinstance(stored, dict) else {}
        stored.update(values)
        self.preferences.set(PREFERENCES_KEY, stored)

    def _restore(self) -> None:
        """The model, method, choices and panel widths of last time; the last curve is opened again once shown."""
        self._keep_splitter()
        stored = self._remembered("model")
        if isinstance(stored, dict):
            try:
                model = model_from_dict(stored)
            except (ValueError, KeyError, TypeError):
                model = None
            if model is not None and model != self.session.model:
                self.session.model = model
                self.session.edited = True  # the person's model of last time, not a starting guess
        self.set_method(self._remembered("method"), remember=False)
        self.show_ranges_check.setChecked(bool(self._remembered("show_ranges")))
        self.show_ranges_check.toggled.connect(lambda on: self._remember(show_ranges=bool(on)))
        last = self._remembered("curve")
        saved = _saved_source(last["path"]) if isinstance(last, dict) and last.get("path") else None
        if isinstance(last, dict) and last.get("path") and saved is None:
            self._status(tr("Invalid curve source token."), "warning")
        if saved is not None and saved.path.is_file():
            last = {**last, "method": self.method()}
            QTimer.singleShot(0, lambda: self._reopen(last))

    def _reopen(self, last: dict) -> None:
        if self.session.curve is not None:  # a curve arrived meanwhile (Send to Fitting)
            return
        if self.open_curve(last["path"], last.get("side"), unit=last.get("unit"), chosen=last.get("chosen", False)):
            self.session.excluded = {float(value) for value in last.get("excluded") or ()}
            q_range = last.get("q_range")
            if isinstance(q_range, list) and len(q_range) == 2:
                self.set_range(q_range, record=False)  # as last time: not a step of Undo
            else:
                self._exclusions_changed()
            if last.get("method") is not None:
                self.set_method(last["method"])

    def refresh_language(self) -> None:
        """After a switch of the interface language (``i18n.language_changed``): what this page composed with
        ``tr`` at run time — the steps, the curve card, the model's cards, the legends, the results — again."""
        self.model_editor.refresh_language()
        self._show_method_buttons()
        self._render_all(preserve_view=True)
        self._refresh_residual_tooltip()
        if self._status_text is not None:
            self.status_label.setText(self._status_text())
        self.refresh_progress()  # a fit that runs: its line again (run.py)

    def dispose(self) -> None:
        self.stop_fit()
        self.dispose_checks()  # an MCMC check, the window of a fit of several curves
        self.tasks.shutdown(2000)
        self.plot.dispose()
        self.residual_plot.dispose()


__all__ = ["FitPage"]

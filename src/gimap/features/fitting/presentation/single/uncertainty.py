"""The Uncertainty and Report window (``views/fit_uncertainty_view.py``) and the flags of the Results step.

* Errors and correlations: every free value with its 1σ error from the covariance of the last Refine or Search (and
  the linked values, propagated), the correlation matrix as a heat map with its values, the pairs with |r| > 0.9;
* χ² profile: one parameter fixed at a grid of values, the others fitted again, Δχ² with the Δχ² = 1 interval
  (``application.fit_uncertainty.chi2_profile``; in the background, Stop keeps what is done);
* Fit report: Markdown, HTML or text (``application.fit_report``), to copy or save.

The Results step's table and warnings name the values the curve does not determine and a beam tail at an edge.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, QSignalBlocker, pyqtSignal
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import QApplication, QTableWidgetItem

from src.gimap.app.presentation.components.curve_plot import CURVE_COLORS, Marker
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared import fit_names
from src.gimap.shared.numbers import format_number

from ...application.fit_quality import caution
from ...domain.fit_profile import ONE_SIDED_95
from ...application.fit_report import FORMATS, format_of, reach_values, report, suffix
from ...application.fit_uncertainty import (
    SHOWN_CORRELATION,
    chi2_profile,
    correlation,
    parameter_name,
    profile_values,
    strong_pairs,
    DIFFUSE,
    tail_flags,
    tail_reach,
    TAIL_CAUTION,
    TAIL_REACH_NOTE,
    sensitive_tail_errors,
    undetermined,
)
from ..views.fit_uncertainty_view import build_uncertainty_dialog
from .profile_export import ProfileExportMixin
from .session import path_name
from .solution_texts import precise_data_text

NO_FIT = ("Fit first (Refine or Search): the errors and the correlations are those of the last fit, of the values it "
          "found. Predict parameters gives its intervals in Fit details.")
NO_FIT_PREDICTED = ("The ± in Results is half the 68 % interval of the Predict parameters solution, or its two sides "
                    "(+ / −) when the value lies far from the middle (Fit details…). Refine or Search gives "
                    "least-squares errors and the correlations here.")
SUMMARY = ("{chi} {value} over {points} points, {free} free values. Errors: 1σ from the covariance (JᵀJ)⁻¹·s², "
           "s² = Σr²/(N − p); linked values by propagation.")
PAIRS = "Strongly correlated (|r| > {limit}): {pairs}"
NO_PAIRS = "No pair of free values is correlated beyond |r| = {limit}."
PROFILE_RESULT = ("68 % interval from Δχ² = 1 (Δχ² in units of the best fit's χ²ᵣ): {low} – {high}{unit} "
                  "(best {best}; ± from the covariance {error}).")
PROFILE_LOWER = ("Lower limit {low}{unit} (1σ, 84 % one-sided; from Δχ² = 1 in units of the best fit's χ²ᵣ); no "
                 "upper limit: Δχ² stays below 1 up to {top}{unit}, the end of the grid. Report “> {low}{unit}”, not "
                 "the best fit ({best}{unit}): Δχ² hardly changes above the limit.")
PROFILE_UPPER = ("Upper limit {high}{unit} (1σ, 84 % one-sided; from Δχ² = 1 in units of the best fit's χ²ᵣ); no "
                 "lower limit: Δχ² stays below 1 down to {bottom}{unit}, the end of the grid. Report “< {high}{unit}”, "
                 "not the best fit ({best}{unit}): Δχ² hardly changes below the limit.")
STRICT_LOWER = "At 95 % one-sided (Δχ² = 2.71): > {value}{unit}."
STRICT_UPPER = "At 95 % one-sided (Δχ² = 2.71): < {value}{unit}."
SPARSE_GRID = ("The nearest grid points lie at {a} and {b}{unit}: more points (up to 41) place the limit more "
               "precisely.")
SPARSE = 1.25
"""Ratio of the grid points either side of a one-sided limit above which more points are suggested."""
ABOVE_NOTE = "{count} of {total} points lie above Δχ² = {top}, outside the view (zoom out to see them)."
PROFILE_NONE = ("Not determined: Δχ² stays below 1 over the whole grid ({bottom} – {top}{unit}). Widen the grid "
                "(its range follows the value's range in Model) or fix the value from other knowledge.")
NOT_CONVERGED = "not converged"
UNCONVERGED_NOTE = ("The grid fits at {name} = {values}{unit} did not converge (hollow points): their Δχ² can be too "
                    "high. They are not next to a limit.")
UNCONVERGED_NEXT = ("The grid fits at {name} = {values}{unit} did not converge (hollow points): their Δχ² can be too "
                    "high, and one is next to a limit. Refine, then run the profile again.")
BOUND_NOTE = "{names} reached a bound in the fit or on the grid: the interval depends on that limit."
HELD_SPREAD = "It holds for σL/L = {spread} (held): another spread of lengths moves it."
BOUND_NEAR = 4.0
"""Δχ² up to which a grid fit's bounds count for the interval: farther points do not set a crossing."""
OFF_AT_ZERO = (("globals", "res_amplitude"), ("globals", "diffuse_amplitude"))
VIEW_TOP = 10.0
"""Δχ² above which grid points do not set the profile's automatic view: the Δχ² = 1 crossing stays visible."""
PROFILE_ABOVE = "Δχ² > {top}, outside the view"
FOUND_BETTER = "A point of the grid fits better than the fit itself (Δχ² below 0): Refine again from there."
BETTER = 0.1
UNDETERMINED_TIP = "Not determined by the curve: the error is not finite or above 10× the value"
TAIL_LINE = "⚠ Beam tail: {name} {what}. Narrow the tail's range, fix it, or switch it off (A = 0, fixed)."
DIFFUSE_LINE = ("⚠ Diffuse term: {name} {what}. Narrow its range, fix it, or switch the term off (Diffuse A = 0, "
                "fixed).")
UNDETERMINED_LINE = "⚠ Not determined by the curve (error not finite or above 10× the value): {names}."
REPORT_FILTER = "Markdown (*.md);;HTML (*.html);;Text (*.txt)"


def _end(value: float) -> str:
    """An end of the grid: three digits, without an exponent up to 10⁶."""
    return f"{value:.0f}" if 1000 <= abs(value) < 1e6 else f"{value:.3g}"


class _ProfileProgress(QObject):
    changed = pyqtSignal(float, str)


def _heat(value: float) -> tuple[QColor, QColor]:
    """(background, text) of a correlation: blue for −1, white for 0, red for +1; grey when not defined."""
    if not math.isfinite(value):
        return QColor(170, 170, 170), QColor(0, 0, 0)
    strength = min(abs(value), 1.0)
    target = (178, 24, 43) if value > 0 else (33, 102, 172)
    colour = QColor(*(int(round(255 + (channel - 255) * strength)) for channel in target))
    return colour, QColor(255, 255, 255) if strength > 0.6 else QColor(0, 0, 0)


class UncertaintyMixin(ProfileExportMixin):
    """Needs the page's widgets, ``session``, ``tasks``, ``_data``, ``_status``, ``_save_path`` and ``zero_term_text``
    (results.py)."""

    def setup_uncertainty(self) -> None:
        build_uncertainty_dialog(self, self)
        self._profile_stop = threading.Event()
        self._profile_context = None
        self.profile_plot.set_empty_text("", bare=True)
        self.profile_parameter.currentIndexChanged.connect(self._clear_profile)
        self.profile_points.valueChanged.connect(self._clear_profile)
        self._profile_signal = _ProfileProgress(self)
        self._profile_signal.changed.connect(self._profile_progress)
        for key in FORMATS:
            self.report_format.addItem({"markdown": "Markdown", "html": "HTML", "text": tr("Plain text")}[key], key)
        self.uncertainty_button.clicked.connect(self.show_uncertainty)
        self.report_format.currentIndexChanged.connect(lambda _i: self._render_report())
        self.report_copy.clicked.connect(lambda: QApplication.clipboard().setText(self._report_text()))
        self.report_save.clicked.connect(lambda: self.save_report_dialog())
        self._profile_result = None
        self.profile_save.clicked.connect(lambda: self.save_profile_dialog())
        self.profile_open_folder.clicked.connect(self._open_profile_folder)
        self._profile_folder = self._profile_error = None
        self.profile_run.clicked.connect(self.run_profile)
        self.profile_stop.clicked.connect(self._profile_stop.set)

    def _current_result(self):
        result = self.session.result
        return result if result is not None and self.session.result_is_current() else None

    def _clear_profile(self) -> None:
        if self._profile_context is None:
            return
        self._profile_context = self._profile_result = None
        self._profile_folder = self._profile_error = None
        self.profile_delivery.hide()
        self.profile_save.setEnabled(False)
        self._profile_stop.set()
        self.profile_plot.set_curves([])  # discard the data used by Copy Data as well
        self.profile_plot.set_labels("", "Δχ²")
        self.profile_result.setText(tr("Run Profile to calculate the interval for this selection."))

    def _check_profile(self) -> None:
        if self._profile_context is not None:
            curve, result, _path = self._profile_context
            if curve is not self.session.curve or result is not self._current_result():
                self._clear_profile()

    def refresh_uncertainty(self) -> None:
        self._check_profile()
        if hasattr(self, "_check_context"):
            self._validate_check()
            if self.uncertainty_dialog.isVisible():
                self.render_check()
        self.uncertainty_button.setVisible(self.session.curve is not None)
        if self.uncertainty_dialog.isVisible():
            self.render_uncertainty()

    def show_uncertainty(self) -> None:
        self.render_uncertainty()
        dialog = self.uncertainty_dialog
        if dialog.isMinimized():
            dialog.showNormal()
        else:
            dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    # -- errors and correlations ------------------------------------------------------------------

    def render_uncertainty(self) -> None:
        self._render_profile_save()
        result = self._current_result()
        model = self.session.model
        self._check_profile()
        selected = self.profile_parameter.currentData()
        with QSignalBlocker(self.profile_parameter):
            self.profile_parameter.clear()
            if result is not None:
                for path in result.covariance_paths:
                    self.profile_parameter.addItem(f"{parameter_name(path)} · {path_name(model, path, full=True)}", path)
                index = self.profile_parameter.findData(selected)
                if index >= 0:
                    self.profile_parameter.setCurrentIndex(index)
        if self.profile_parameter.currentData() != selected:
            self._clear_profile()
        if result is None:
            predicted = any(s.model == self.session.model and s.intervals for s in self.session.solutions)
            self.uncertainty_summary.setText(tr(NO_FIT_PREDICTED if predicted else NO_FIT))
            for table in (self.uncertainty_values, self.correlation_table):
                table.setRowCount(0)
            self.correlation_table.setColumnCount(0)
            self.correlation_pairs.setText("")
            self.profile_run.setEnabled(False)
        else:
            chi = "χ²ᵣ" if result.weighting == "sigma" else "var ln I"
            self.uncertainty_summary.setText(trf(SUMMARY, chi=chi, value=f"{result.chi2_reduced:.3g}",
                                                 points=result.points, free=result.free))
            if warning := caution(result):
                self.uncertainty_summary.setText("⚠ " + tr(warning) + "\n" + self.uncertainty_summary.text())
            elif note := precise_data_text(result):
                self.uncertainty_summary.setText(note + "\n" + self.uncertainty_summary.text())
            if sensitive_tail_errors(result):
                self.uncertainty_summary.setText(self.uncertainty_summary.text() + "\n⚠ " + tr(TAIL_CAUTION))
            self._fill_values(model, result)
            self._fill_matrix(model, result)
            self.profile_run.setEnabled(bool(result.covariance_paths) and not self.tasks.is_busy())
        self._render_report()

    def _fill_values(self, model, result) -> None:
        rows = [(path, p) for path, p in model.parameters() if (p.free and path in result.errors) or p.tie]
        table = self.uncertainty_values
        table.setRowCount(len(rows))
        loose = set(undetermined(result))
        for line, (path, parameter) in enumerate(rows):
            error = result.errors.get(path)
            relative = (f"{100 * error / abs(parameter.value):.3g} %" if error is not None and math.isfinite(error)
                        and parameter.value else "—")
            mark = " ⚠" if path in loose or path in result.at_bounds else ""
            cells = (path_name(model, path, full=True, unit=True), parameter_name(path) + (f" = {parameter.tie}"
                     if parameter.tie else ""), format_number(parameter.value, error, value_only=True),
                     format_number(error, error, value_only=True) + mark, relative)
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if mark and column == 3:
                    item.setToolTip(tr(UNDETERMINED_TIP) if path in loose else tr("at a bound"))
                table.setItem(line, column, item)

    def _fill_matrix(self, model, result) -> None:
        paths, matrix = correlation(result)
        table = self.correlation_table
        names = [parameter_name(path) for path in paths]
        table.setRowCount(len(paths))
        table.setColumnCount(len(paths))
        table.setHorizontalHeaderLabels(names)
        table.setVerticalHeaderLabels(names)
        for i in range(len(paths)):
            for j in range(len(paths)):
                value = float(matrix[i, j])
                item = QTableWidgetItem("—" if not math.isfinite(value) else f"{value:+.2f}")
                background, text = _heat(value)
                item.setBackground(QBrush(background))
                item.setForeground(QBrush(text))
                item.setToolTip(f"r({names[i]}, {names[j]}) = {value:+.4f}" if math.isfinite(value) else
                                tr("not defined: the curve does not see this direction"))
                table.setItem(i, j, item)
        pairs = strong_pairs(result)
        self.correlation_pairs.setText(
            trf(PAIRS, limit=f"{SHOWN_CORRELATION:g}", pairs="; ".join(
                f"{parameter_name(a)} ↔ {parameter_name(b)} ({r:+.3f})" for a, b, r in pairs)) if pairs
            else trf(NO_PAIRS, limit=f"{SHOWN_CORRELATION:g}"))

    # -- the χ² profile ----------------------------------------------------------------------------

    def run_profile(self) -> None:
        result, data = self._current_result(), self._data()
        path = self.profile_parameter.currentData()
        if result is None or data is None or path is None or self.tasks.is_busy():
            return
        path = tuple(path)
        self._clear_profile()
        context = self._profile_context = (self.session.curve, result, path)
        try:
            values = profile_values(result.model, path, result.errors.get(path), self.profile_points.value())
        except ValueError as exc:
            self.profile_result.setText(str(exc))
            return
        self._profile_stop.clear()
        self.profile_run.setEnabled(False)
        self.profile_stop.show()
        self.profile_progress.setRange(0, 100)
        self.profile_progress.setValue(0)
        self.profile_progress.show()
        self.profile_result.setText(tr("Fitting the other values at each point of the grid …"))
        model, signal = result.model, self._profile_signal
        job = lambda: chi2_profile(model, data, path, values, progress=signal.changed.emit,  # noqa: E731
                                   stop=self._profile_stop.is_set)
        self.tasks.submit("profile", job, on_done=lambda done: self._profile_done(done, context),
                          on_error=lambda message, _details="": self._profile_failed(message, context))

    def _profile_progress(self, fraction: float, _line: str) -> None:
        self.profile_progress.setValue(int(100 * fraction))

    def _profile_finish(self, context) -> bool:
        self._check_profile()
        self.profile_stop.hide()
        self.profile_progress.hide()
        self.profile_run.setEnabled(self._current_result() is not None and self.profile_parameter.count() > 0)
        return context is self._profile_context

    def _profile_failed(self, message: str, context) -> None:
        if self._profile_finish(context):
            self.profile_result.setText(trf("The profile failed: {reason}", reason=message))

    def _profile_done(self, profile, context) -> None:
        if not self._profile_finish(context):
            return
        _, result, _path = context
        x, delta = np.asarray(profile.values, float), profile.delta
        self._profile_result = None
        self.profile_save.setEnabled(False)
        name = parameter_name(profile.path)
        from ...application.single_fit import INFO
        unit = INFO[profile.path[-1]].unit
        self.profile_plot.set_labels(f"{name} ({unit})" if unit else name, "Δχ²")
        self._draw_profile(profile, x, delta)
        if profile.stopped or not np.isfinite(delta).all():
            self.profile_result.setText(tr("Profile incomplete. Run it again before reading an interval or saving."))
            return
        self._profile_result = profile
        self.profile_save.setEnabled(True)
        unit = f" {unit}" if unit else ""
        text = self._profile_text(profile, result, unit)
        if np.nanmin(delta) < -BETTER:  # a point of the grid, the others fitted again, beat the fit
            text += " " + tr(FOUND_BETTER)
        text += self._unconverged_note(profile, result, unit)
        bounded = self._profile_bounds(profile, result, delta)
        if bounded:
            text += " " + trf(BOUND_NOTE, names=", ".join(path_name(result.model, tuple(path)) for path in bounded))
        above = int(np.sum(delta > VIEW_TOP))
        if above and np.sum(delta <= VIEW_TOP) >= 3:
            text += " " + trf(ABOVE_NOTE, count=above, total=delta.size, top=f"{VIEW_TOP:g}")
        self.profile_result.setText(text)
        if profile.path[-1] == "L":  # the table's L of a lying cylinder gives the limit too
            self._fill_parameters(result if self.session.result_is_current() else None)

    def profile_lower_limit(self, path, result):
        """The one-sided lower limit (Δχ² = 1) of ``path`` from the last complete profile of ``result``, else None."""
        profile, context = getattr(self, "_profile_result", None), getattr(self, "_profile_context", None)
        if profile is None or context is None or context[1] is not result or tuple(profile.path) != tuple(path):
            return None
        low, high = profile.interval()
        return low if high is None else None

    @staticmethod
    def _neighbours(values: np.ndarray, delta: np.ndarray, limit: float) -> tuple[float, float]:
        """The grid points either side of a limit, among the finite ones."""
        good = np.isfinite(delta)
        below, above = values[good & (values <= limit)], values[good & (values >= limit)]
        return (float(below.max()) if below.size else limit), (float(above.min()) if above.size else limit)

    def _unconverged_note(self, profile, result, unit: str) -> str:
        """The grid fits that did not converge, and whether one of them is next to a limit."""
        values, delta = np.asarray(profile.values, float), profile.delta
        failed = [value for value, trial in zip(values, profile.trials)
                  if trial is not None and trial.status != "converged"]
        if not failed:
            return ""
        near, sides = set(), profile.interval()
        strict = profile.interval(ONE_SIDED_95) if None in sides else (None, None)  # a one-sided limit has its 95 %
        for limit in sides + strict:
            if limit is not None:
                near.update(self._neighbours(values, delta, limit))
        shown = ", ".join(_end(value) for value in failed)
        return " " + trf(UNCONVERGED_NEXT if near.intersection(failed) else UNCONVERGED_NOTE,
                         name=path_name(result.model, tuple(profile.path)), values=shown, unit=unit)

    @staticmethod
    def _profile_bounds(profile, result, delta) -> list:
        """The values at a bound that can move the interval: in the fit (not a term's amplitude at 0, which only
        switches the term off) or in a grid fit near the crossings (Δχ² ≤ ``BOUND_NEAR``)."""
        def absent(path) -> bool:
            try:
                return tuple(path) in OFF_AT_ZERO and result.model.get(tuple(path)).value <= 0.0
            except (KeyError, IndexError, TypeError):
                return False
        near = [path for trial, d in zip(profile.trials, delta) if trial is not None and d <= BOUND_NEAR
                for path in trial.bounds]
        paths = [tuple(path) for path in tuple(result.at_bounds) + tuple(near)]
        return [path for path in dict.fromkeys(paths) if path != tuple(profile.path) and not absent(path)]

    def _draw_profile(self, profile, x, delta) -> None:
        """The grid's Δχ², grid fits that did not converge hollow; points above ``VIEW_TOP`` do not set the view (a
        steep side would flatten the crossing), unless too few points are left. Copy Data gives every point."""
        if not x.size:
            self.profile_plot.set_curves([])
            return
        good = np.array([trial is None or trial.status == "converged" for trial in profile.trials], bool)
        if good.size != x.size:
            good = np.ones(x.size, bool)
        low = np.isfinite(delta) & (delta <= VIEW_TOP)
        if low.sum() < 3:
            low = np.ones(x.size, bool)
        above = trf(PROFILE_ABOVE, top=f"{VIEW_TOP:g}")
        curves, markers, legend, auto, colors = [], [], [], [], []
        for keep, name, marker, color in ((good, "Δχ²", True, CURVE_COLORS[0]),
                                          (~good, tr(NOT_CONVERGED), Marker("o", 7.0, True), CURVE_COLORS[2])):
            inside, outside = keep & low, keep & ~low
            for part, label, shown in ((inside, name, True), (outside, f"{name}, {above}", False)):
                if part.any():
                    curves.append((label, x[part], delta[part]))
                    markers.append(marker)
                    legend.append(shown)  # the points out of view: a note under the graph
                    auto.append(shown)
                    colors.append(color)
        curves.append(("Δχ² = 1", np.array([x.min(), x.max()]), np.ones(2)))
        self.profile_plot.set_curves(curves, colors + [CURVE_COLORS[3]], markers=markers + [None],
                                     legend=legend + [True], auto_range=auto + [True])

    def _profile_text(self, profile, result, unit: str) -> str:
        """The answer first: an interval, a one-sided limit with what to report, or not determined."""
        low, high = profile.interval()
        error = result.errors.get(profile.path)
        values = np.asarray(profile.values, float)
        _, lo_text, hi_text = fit_names.interval_values(profile.best_value, low, high)
        best = format_number(profile.best_value, error, value_only=True)
        ends = dict(bottom=_end(values.min()), top=_end(values.max()), unit=unit, best=_end(profile.best_value))
        strict_low, strict_high = profile.interval(ONE_SIDED_95)
        if low is not None and high is not None:
            text = trf(PROFILE_RESULT, low=lo_text, high=hi_text, unit=unit, best=best,
                       error=format_number(error, error, value_only=True))
        elif low is not None:
            text = trf(PROFILE_LOWER, low=lo_text, **ends)
            text += self._one_sided_notes(values, profile.delta, low, strict_low, STRICT_LOWER, unit)
        elif high is not None:
            text = trf(PROFILE_UPPER, high=hi_text, **ends)
            text += self._one_sided_notes(values, profile.delta, high, strict_high, STRICT_UPPER, unit)
        else:
            text = trf(PROFILE_NONE, **ends)
        index, key = profile.path[0], profile.path[-1]
        if key == "L" and isinstance(index, int) and index < len(result.model.components):
            spread = result.model.components[index].params.get("sigma_L")
            if spread is not None and not spread.free and not spread.tie:
                text += " " + trf(HELD_SPREAD, spread=f"{spread.value:.2g}")
        return text

    def _one_sided_notes(self, values, delta, limit, strict, strict_text, unit) -> str:
        """The 95 % one-sided limit, and a hint for more points when the grid is sparse around the limit."""
        text = " " + trf(strict_text, value=_end(strict), unit=unit) if strict is not None else ""
        a, b = self._neighbours(values, delta, limit)
        if a > 0 and b / a > SPARSE:
            text += " " + trf(SPARSE_GRID, a=_end(a), b=_end(b), unit=unit)
        return text

    # -- the report ---------------------------------------------------------------------------------

    def _report_text(self, fmt=None) -> str:
        data = self._data()
        if data is None or not data.q.size:
            return ""
        return report(self.session.model, data, self.session.curve, side=self.session.side, q_range=self.session.q_range,
                      result=self._current_result(), excluded=self.session.excluded,
                      solutions=self.session.solutions if self.session.solutions_are_current() else (),
                      check_blocks=self.check_report_blocks(), fmt=fmt or self.report_format.currentData() or "markdown")

    def _render_report(self) -> None:
        fmt = self.report_format.currentData() or "markdown"
        text = self._report_text(fmt)
        if fmt == "html":
            self.report_view.setHtml(text)
        else:
            self.report_view.setPlainText(text)
        self.report_save.setEnabled(bool(text))

    def save_report_dialog(self, path=None):
        from .results import folder_action, write_text_whole

        fmt = self.report_format.currentData() or "markdown"
        path = path or self._save_path("Save Report", f"{self._stem()}_fit_report{suffix(fmt)}", REPORT_FILTER)
        if not path:
            return None
        text = self._report_text(format_of(path, fmt))
        if not text:
            self._status(tr("Open a curve first."), "warning")
            return None
        try:
            write_text_whole(path, text)
        except OSError as exc:
            return self._save_failed(exc)
        self._status(lambda: tr("Saved {name}.").format(name=Path(path).name), "ok", action=folder_action(path))
        return path

    # -- flags in the Results step ------------------------------------------------------------------

    def flag_lines(self, result) -> list[str]:
        """Warnings of the values the curve does not determine and of a beam tail at an edge (``beam_tail``)."""
        lines = []
        if sensitive_tail_errors(result):
            tail_off = ("globals", "res_amplitude")  # at 0: its own line (results) says the same and what to do
            said = (tail_off in tuple(getattr(result, "at_bounds", ()) or ())
                    and bool(self.zero_term_text(tail_off, result.model)))
            if not said:
                lines.append("⚠ " + tr(TAIL_CAUTION))
        tail = tail_flags(result)
        for path, why in tail:
            lines.append(trf(DIFFUSE_LINE if path[1] in DIFFUSE else TAIL_LINE, name=self._path_name(path),
                             what=tr("is at an edge of its range") if why == "bound" else tr("is not determined")))
        named = {path for path, _why in tail}
        loose = [self._path_name(path) for path in undetermined(result) if path not in named]
        if loose:
            lines.append(trf(UNDETERMINED_LINE, names=", ".join(loose)))
        lines.extend(self._tail_reach_lines(result))
        return lines

    def _tail_reach_lines(self, result) -> list[str]:
        """A tail whose shoulder lies beyond the first fitted point (``beam_tail.tail_reach``), on these points."""
        session = getattr(self, "session", None)
        if session is None or not session.result_selection_is_current():
            return []
        data = session.data()
        q = np.abs(np.asarray(data.q, float)) if data is not None else np.zeros(0)
        q = q[np.isfinite(q) & (q > 0)]
        reach = tail_reach(result.model, float(q.min())) if q.size else math.nan
        if not math.isfinite(reach):
            return []
        return ["⚠ " + trf(TAIL_REACH_NOTE, **reach_values(result.model, float(q.min()), reach))]

    def flag_cell(self, path, result, plus: str, why: str) -> tuple[str, str]:
        """Mark uncertainty cells for unconstrained values and values at a fit bound."""
        if result is not None and path in undetermined(result):
            return (plus or "–") + " ⚠", tr(UNDETERMINED_TIP)
        if result is not None and path in result.at_bounds:
            label = plus + " ⚠" if plus.startswith(("±", "+")) else "⚠ " + tr("at a bound")
            return label, self.zero_term_text(path, result.model) or why or tr("At a bound of the fit range.")
        return plus, why


__all__ = ["UncertaintyMixin"]

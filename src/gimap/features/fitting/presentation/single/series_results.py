"""The Results step of the In-situ series: the table of every frame, what the run came to, and saving.

The table gets one row when a frame is done (filling the whole table again at every frame, with columns
that measured themselves at every cell, froze the window for minutes) and keeps its columns as wide as
their text: the frame, χ²ᵣ, every fitted value ± 1σ, where the frame's fit started (``start_texts.py``), its
flags, then the points the frame was fitted on and what they are. A frame without a fit says why across its row; a frame not to be trusted as it is (not converged, a
poor fit, stopped) is in the warning colour, with the reason on hover. The card above says how many frames
are in each state and what they were fitted on. Saving writes the table with a JSON record of the run, or a
plot with a title that says what it shows; results that were not saved are asked about before they go.
"""

from __future__ import annotations

import csv
from bisect import bisect_left
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSignalBlocker, QTimer
from PyQt5.QtGui import QBrush
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox, QTableWidgetItem

from src.gimap.app.presentation.components.plot_export import PLOT_FILE_FILTER
from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import current_language, tr, translate, trf
from src.gimap.app.presentation.theme import theme_manager
from src.gimap.shared.numbers import format_number

from ...application.single_fit import FAMILIES
from ...application.series_methods import frame_list
from ...application.series_fit import (
    POOR_CHI2,
    file_name,
    flag_paths,
    flagged_fit,
    parameter_columns,
    poor_fit,
    series_counts,
    series_header,
    series_record,
    series_table,
)
from ..views.fit_series_view import RESULTS_WIDTH
from .results import folder_action, record_path_of, start_folder, write_pair, write_plot, write_text_whole
from .series_stages import CHI2
from .series_trend import paired_choice, paired_label
from .series_selection import CHOICE_TIPS, INTERVAL_NOTE, choice_cells, choice_headers, selection_summary
from .series_text import HALF_TEXT, STATE_COLOR, STATE_MARK
from .session import path_name
from .start_texts import START, START_TIP, start_text, start_tip

POOR_FRAMES = "Poor fit (χ²ᵣ above {limit} or one-sided residuals): frames {frames}"
"""The frames whose fit a single fit's Results would call poor (``series_fit.poor_fit``)."""

FLAGGED_LINE = "Flagged (a value not determined, or the beam tail at an edge of its range): frames {frames}"
FLAGGED_FRAME = "Flagged: {values}"
FLAG_WHY = {"bound": "at an edge of its range", "undetermined": "not determined"}
BACKGROUND_ONLY = ("Only terms of the background are flagged: the particle values are fitted, but with a term at an "
                   "edge their ± can come out too small; compare them with the neighbouring frames.")
STALE = "Changed after the fit: Start again"
"""The halves, the fitting range or the left-out points are no longer those of the run."""
UNTOUCHED = "The model was the starting guess of Single analysis: it was never set up or fitted there."
FLAGS_TIP = ("What to know before trusting the row: failed, not converged, a poor fit, values at a bound of their range, "
             "the beam tail at an edge, a value the curve does not determine (none of them breaks the chain)")
PLOTS_MIN_WIDTH = 460
"""The plots keep at least this width when the steps panel widens for the table."""
NAMED_FRAMES = 8
"""How many frame numbers a sentence lists before it says “…”."""


def frame_numbers(indices) -> str:
    """“3, 7, 11–14”: frame numbers for a sentence, a run of frames from its first to its last
    (``series_methods.frame_list``: the last frame of a run is never left out); of many runs, the first few."""
    runs = frame_list([index + 1 for index in indices]).split(", ") if indices else []
    return ", ".join(runs[:NAMED_FRAMES]) + (" …" if len(runs) > NAMED_FRAMES else "")

TO_SINGLE_TIP = ("Open the selected curve and its fitted model in Single analysis; that model is then the "
                 "one the next Start begins from (Undo there brings the previous one back)")
TO_SINGLE_WAIT = ("Available once the selected curve has been read, and not while the curves are listed or the series "
                  "is fitted")


class FitSeriesResultsMixin:
    """Needs the series page: ``fits``, ``paths``, ``folder``, ``_start_model``, ``_settings``, ``_unit``,
    ``_frame_state()``, ``_select()``, ``_status()``, the widgets of the Results step."""

    def _connect_results(self) -> None:
        self._table_frames: list[int] = []
        """The frame of every row of the table, in ascending order."""
        self._table_model = None
        self._table_language = None
        self._unsaved = False
        """Frames were fitted since the table was last saved."""
        self._untouched_start = False
        """The run started from a model nobody set up (the starting guess of Single analysis)."""
        self._side_from = ""
        self._run_listing: Optional[dict] = None
        self._narrow_sizes = None
        """The splitter as the person left it, while the Results step has widened the steps panel."""
        self._width_timer = QTimer(self)
        self._width_timer.setSingleShot(True)
        self._width_timer.setInterval(0)
        self._width_timer.timeout.connect(self._refit_steps_width)
        self._moved_on_results = False
        """The person set the splitter while Results was shown: a resized window leaves it alone."""
        self._asking = False
        self.results_table.currentCellChanged.connect(lambda row, *_: self._select_table_row(row))
        self.trend_combo.currentIndexChanged.connect(lambda _index: self._show_trend_column())
        self.to_single_button.clicked.connect(self._open_in_single)
        self.quick_table_button.clicked.connect(self.save_table_action.trigger)
        self.quick_trend_button.clicked.connect(self.save_trend_action.trigger)
        self.review_frame_button.clicked.connect(self._review_first_warning)
        self.save_table_action.triggered.connect(lambda: self.save_table())
        self.save_report_action.triggered.connect(lambda: self.save_report())
        self.save_methods_action.triggered.connect(lambda: self.copy_series_methods())
        self.save_trend_action.triggered.connect(lambda: self._save_plot(self.trend_plot, "trend"))
        self.save_frame_action.triggered.connect(lambda: self._save_plot(self.frame_plot, "frame"))
        self.splitter.splitterMoved.connect(self._splitter_moved)

    # -- the table --------------------------------------------------------------------------

    def _table_is_stale(self) -> bool:
        """The table is not of these fits (another run, a project, a language): to be filled again."""
        rows = len(self.fits) if self._start_model is not None else 0
        return (self._table_model is not self._start_model or len(self._table_frames) != rows
                or self._table_language != current_language())

    def _rebuild_results(self) -> None:
        """The whole table again: at Start, after a project or a switch of the language or the theme."""
        table, model = self.results_table, self._start_model
        table.setUpdatesEnabled(False)
        blocker = QSignalBlocker(table)
        try:
            table.clearSpans()
            table.setRowCount(0)
            self._table_frames = []
            if model is not None:
                columns = parameter_columns(model)
                choices = choice_headers(self._settings)
                first_parameter = 2 + len(choices)
                table.setColumnCount(len(columns) + len(choices) + 6)
                table.setHorizontalHeaderLabels(["#", "χ²ᵣ"] + [tr(key) for key in choices]
                                                + [path_name(model, path, unit=True) for path, _name in columns]
                                                + [tr(START), tr("Flags"), tr("Points"), tr("Halves")])
                for column, key in enumerate(choices, start=2):
                    table.horizontalHeaderItem(column).setToolTip(tr(CHOICE_TIPS[key]))
                for column, (path, _name) in enumerate(columns, start=first_parameter):
                    table.horizontalHeaderItem(column).setToolTip(path_name(model, path, unit=True, full=True))
                table.horizontalHeaderItem(table.columnCount() - 4).setToolTip(tr(START_TIP))
                table.horizontalHeaderItem(table.columnCount() - 3).setToolTip(tr(FLAGS_TIP))
                table.horizontalHeaderItem(table.columnCount() - 2).setToolTip(tr("The points the frame was fitted on"))
                table.horizontalHeaderItem(table.columnCount() - 1).setToolTip(
                    tr("What those points are: the mean of both halves of the cut, or one half"))
                header = table.horizontalHeader()
                for column in range(table.columnCount()):
                    table.setColumnWidth(column, header.sectionSizeHint(column))
                self._table_frames = sorted(self.fits)
                table.setRowCount(len(self._table_frames))
                for row, index in enumerate(self._table_frames):
                    self._fill_row(row, self.fits[index], columns)
        finally:
            del blocker
            table.setUpdatesEnabled(True)
        self._table_model, self._table_language = model, current_language()
        self._mark_table_row(self._selected)

    def _show_result_row(self, frame) -> None:
        """One frame's row: added where it belongs, or made again (a curve fitted again by Watch)."""
        rows = len(self._table_frames)
        if self._table_model is not self._start_model or rows not in (len(self.fits), len(self.fits) - 1) \
                or self._table_language != current_language():
            self._rebuild_results()
            return
        table = self.results_table
        row = bisect_left(self._table_frames, frame.index)
        blocker = QSignalBlocker(table)
        if row == rows or self._table_frames[row] != frame.index:
            table.insertRow(row)
            self._table_frames.insert(row, frame.index)
        self._fill_row(row, frame, parameter_columns(self._start_model))
        del blocker

    def _fill_row(self, row: int, frame, columns) -> None:
        table = self.results_table
        last = table.columnCount() - 1
        choices = choice_cells(frame, choice_headers(self._settings))
        has_attempt = bool(frame.predict_attempts or frame.selection)
        first_parameter = 2 + len(choices)
        for col in (1, first_parameter):
            if table.columnSpan(row, col) > 1:
                table.setSpan(row, col, 1, 1)
        span = None
        if not frame.ok:  # no values: why, across the row
            skipped = getattr(frame, "other_angle", "")
            mark = STATE_MARK["other angle" if skipped else "failed"]
            reason = f"{mark} {self._reason_text(skipped or frame.error)}"
            cells = [str(frame.index + 1), "", *choices, reason] if has_attempt else [str(frame.index + 1), reason]
            span = first_parameter if has_attempt else 1
        else:
            result = frame.result
            cells = [str(frame.index + 1), f"{result.chi2_reduced:.3g}" if np.isfinite(result.chi2_reduced) else "—",
                     *choices]
            for path, _name in columns:
                value, error = result.model.get(path).value, result.errors.get(path, np.nan)
                cells.append(format_number(value, error))
            cells += [start_text(frame), self.flags_cell(frame), str(frame.points),
                      tr(HALF_TEXT.get(frame.halves_used, frame.halves_used))]
        token = STATE_COLOR.get(self._frame_state(frame.index)[0])
        brush = None if token is None else QBrush(theme_manager().color(token))
        tip = self._frame_tip(frame)
        started = first_parameter + len(columns)
        for column in range(last + 1):
            item = QTableWidgetItem(cells[column] if column < len(cells) else "")
            item.setToolTip(tip + "\n" + start_tip(frame) if column == started and frame.ok else tip)
            if brush is not None:
                item.setForeground(brush)
            table.setItem(row, column, item)
        if span is not None:
            table.setSpan(row, span, 1, last - span + 1)
        if len(frame.predict_attempts) > 1:
            table.resizeRowToContents(row)
        model = table.model()
        for column in range(last + 1) if span is None else range(span):
            width = table.sizeHintForIndex(model.index(row, column)).width() + 2
            if width > table.columnWidth(column):
                table.setColumnWidth(column, width)

    def _frame_tip(self, frame) -> str:
        """What a row is, on hover: the file, the points and what they are, and why it is not a plain result."""
        lines = [f"{frame.index + 1} · {file_name(frame.path, self.folder)}"]
        if frame.points:
            made_of = trf("{points} points", points=frame.points) + " · " + tr(HALF_TEXT.get(frame.halves_used, frame.halves_used))
            if frame.halves_used == "mean" and frame.averaged < frame.points:
                made_of += " (" + trf("{single} from one half alone", single=frame.points - frame.averaged) + ")"
            if frame.left_out:
                made_of += " · " + trf("{count} left out", count=frame.left_out)
            lines.append(made_of)
        state, detail = self._frame_state(frame.index)
        if state != "done" and detail:
            lines.append(detail)
        if frame.ok and frame.state != "ok" and frame.reason:
            lines.append(tr(frame.reason))
        if flagged_fit(frame):
            flags = flag_paths(frame)
            model = frame.result.model
            values = ", ".join(f"{path_name(model, path, full=True)} ({tr(FLAG_WHY[why])})" for path, why in flags)
            lines.append(trf(FLAGGED_FRAME, values=values))
            if all(path[0] == "globals" for path, _why in flags):
                lines.append(tr(BACKGROUND_ONLY))
        return "\n".join(lines)

    def _select_table_row(self, row: int) -> None:
        if 0 <= row < len(self._table_frames):
            self._select(self._table_frames[row], follow=True)

    def _mark_table_row(self, index) -> None:
        """The table's current row follows the frame that is shown (selected in the list, or just fitted)."""
        table = self.results_table
        row = bisect_left(self._table_frames, index) if index is not None else len(self._table_frames)
        if row < len(self._table_frames) and self._table_frames[row] == index and table.currentRow() != row:
            blocker, bar = QSignalBlocker(table), table.horizontalScrollBar()
            across = bar.value()
            table.setCurrentCell(row, max(table.currentColumn(), 0))
            bar.setValue(across)  # the row comes into view; the columns stay where the person scrolled them
            del blocker

    def _show_trend_column(self) -> None:
        """The column of the value the trend follows comes into view."""
        key, model, table = self.trend_combo.currentData(), self._start_model, self.results_table
        if model is None or not table.rowCount():
            return
        start = 2 + len(choice_headers(self._settings))
        column = 1 if key == CHI2 else next(
            (position for position, (path, _name) in enumerate(parameter_columns(model), start=start) if path == key), None)
        if column is None:
            return
        # By the column's place, not by a cell: the cell of a row without a fit spans the table.
        left, bar = table.columnViewportPosition(column), table.horizontalScrollBar()
        beyond = left + table.columnWidth(column) - table.viewport().width()
        if left < 0 or beyond > 0:
            bar.setValue(bar.value() + (left if left < 0 else min(beyond, left)))

    def _fit_steps_width(self, key: str) -> None:
        """The steps panel is wide enough for the table while Results is shown — half of a wide window — and
        as the person left it on the other steps (also when there is no room: the plots keep theirs)."""
        sizes = self.splitter.sizes()
        total = sum(sizes)
        if len(sizes) != 2 or total <= 0:
            return
        own = self._narrow_sizes[0] if self._narrow_sizes is not None else sizes[0]
        wide = max(RESULTS_WIDTH, total // 2)
        if key == "results" and own < wide and total - wide >= PLOTS_MIN_WIDTH:
            if self._narrow_sizes is None:
                self._narrow_sizes = sizes
            self.splitter.setSizes([wide, total - wide])
        elif self._narrow_sizes is not None:
            self.splitter.setSizes([own, total - own])
            self._narrow_sizes = None

    def _splitter_moved(self, *_args) -> None:
        """The person's own width: it holds on every step, and is not widened again while Results stays shown."""
        self._narrow_sizes = None
        self._moved_on_results = self.step_rail.current() == "results"

    def _refit_steps_width(self) -> None:
        """After the window was resized (once the splitter has its new width)."""
        if not self._moved_on_results:
            self._fit_steps_width(self.step_rail.current())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        timer = getattr(self, "_width_timer", None)  # (none yet while the page is being built)
        if timer is not None and (self._narrow_sizes is not None or self.step_rail.current() == "results"):
            timer.start()

    # -- what the run came to ---------------------------------------------------------------

    def _results_stale(self) -> bool:
        """A run is done, and the points it fitted are no longer those the page would fit now."""
        if self.running or self._start_model is None or not self.fits:
            return False
        now, run = self._stage_settings(), self._settings
        return (now.side, now.q_range, now.excluded) != (run.side, run.q_range, run.excluded)

    def _poor_frames(self) -> list[int]:
        return [index for index, frame in self.fits.items() if poor_fit(frame)]

    def _review_first_warning(self):
        if self._first_warning is not None:
            self._select(self._first_warning, follow=True)

    def _flagged_frames(self) -> list[int]:
        """Frames fitted with a value the curve does not determine or a beam tail at an edge (``flagged_fit``)."""
        return sorted(index for index, frame in self.fits.items() if flagged_fit(frame))

    def _counts_text(self) -> str:
        """“17 fitted · 1 failed”: the frames by what became of them (only the states that occur)."""
        counts = series_counts(list(self.fits.values()))
        parts = [trf("{count} fitted", count=counts["ok"] + counts["not_converged"])]
        for key, template in (("failed", "{count} failed"), ("not_converged", "{count} not converged"),
                              ("stopped", "{count} stopped"), ("other_angle", "{count} at another αi")):
            if counts[key]:
                parts.append(trf(template, count=counts[key]))
        poor = self._poor_frames()
        if poor:
            parts.append(trf("{count} poor fits", count=len(poor)))
        flagged = self._flagged_frames()
        if flagged:
            parts.append(trf("{count} flagged", count=len(flagged)))
        return " · ".join(parts)

    def _points_text(self, settings, source: str) -> str:
        """“q < 0 half (as in Single analysis); |q| 0.1–1.5 nm⁻¹ · 3 left out”: the points of a run."""
        return trf("{side}; {range}", side=self.halves_text(settings.side, source), range=self._range_text(settings))

    def _fitted_on_text(self) -> str:
        """The halves, range and left-out points of the run, and how many points its frames were fitted on."""
        text = self._points_text(self._settings, self._side_from)
        points = [frame.points for frame in self.fits.values() if frame.ok]
        if points:
            low, high = min(points), max(points)
            text += " · " + (trf("{points} points per frame", points=low) if low == high else
                             trf("{low}–{high} points per frame", low=low, high=high))
        return text

    def _refresh_results(self, listed: list) -> None:
        """The Results step's state in the rail, its card, and the table when it is of other fits."""
        if self._table_is_stale():
            self._rebuild_results()
        frames = list(self.fits.values())
        started = self._start_model is not None
        summary = selection_summary(self._settings) if started else ""
        self.selection_summary.setVisible(bool(summary))
        has_intervals = summary and any(f.selection and f.selection.intervals for f in frames)
        self.selection_summary.setText(summary + ("\n" + tr(INTERVAL_NOTE) if has_intervals else ""))
        self.save_button.setVisible(bool(self.fits))
        self.result_actions.setVisible(bool(self.fits))
        self.result_actions.setEnabled(not self._listing_busy)
        self.quick_trend_button.setEnabled(self.trend_plot.has_curves())
        self._first_warning = next((i for i in sorted(self.fits) if self._frame_state(i)[0] in STATE_COLOR), None)
        self.review_frame_button.setVisible(self._first_warning is not None)
        if self._first_warning is not None:
            self.review_frame_button.setText(trf("Review frame {frame}", frame=self._first_warning + 1))
            self.review_frame_button.setToolTip(self.flags_cell(self.fits[self._first_warning]))
        self._refresh_open_frame()
        self.save_button.setEnabled(not self._listing_busy)
        self.results_card.setVisible(started)  # before the first Start the rail's “After Start” says it
        if not started:
            self.results_summary.setText("")
            self.step_rail.set_state("results", "pending", tr("After Start"))
            return
        counts = series_counts(frames)
        poor, stale = self._poor_frames(), self._results_stale()
        lines = [self._counts_text(), self._fitted_on_text()]
        if poor:
            lines.append(trf(POOR_FRAMES, limit=f"{POOR_CHI2:g}", frames=frame_numbers(poor)))
        flagged = self._flagged_frames()
        if flagged:
            lines.append(trf(FLAGGED_LINE, frames=frame_numbers(flagged)))
        if self._untouched_start:
            lines.append(tr(UNTOUCHED))
        if stale:
            lines.append(tr(STALE))
        self.results_summary.setText("\n".join(lines))
        if self.running:
            waiting = self._waiting_for_curves()
            self.step_rail.set_state("results", "busy", trf("{done} frames · waiting for new curves", done=len(frames))
                                     if waiting else trf("{done} of {total} frames", done=self._frames_done,
                                                         total=self._frames_to_do()))
        elif not frames:
            self.step_rail.set_state("results", "pending", tr("After Start"))
        else:
            trouble = (counts["failed"] or counts["not_converged"] or counts["stopped"] or poor or flagged
                       or self._untouched_start)
            self.step_rail.set_state("results", "warn" if trouble or stale else "ok", tr(STALE) if stale else lines[0])

    def _can_open_selected(self):
        index = self._selected
        if self._listing_busy or self.running or index is None or not 0 <= index < len(self.paths):
            return False
        path = self.paths[index]
        return (self._curves.get(index) is not None or
                (path not in (self._read_errors or {}) and (path, self._preview_unit()) in self._preview_curves))

    def _refresh_open_frame(self):
        self.to_single_button.setVisible(bool(self.paths))
        ready = bool(self._can_open_selected())
        self.to_single_button.setEnabled(ready)
        # a greyed button says why: a click on it does nothing, and nobody should guess whether it was taken
        self.to_single_button.setToolTip(tr(TO_SINGLE_TIP if ready else TO_SINGLE_WAIT))

    def _open_in_single(self) -> None:
        if not self._can_open_selected():
            self._status(tr("Select a readable curve first."), "warning")
            return
        frame = self.fits.get(self._selected)
        if not self._started():
            self._settings = self._stage_settings()
        self.openFrameRequested.emit(self.paths[self._selected], frame.result.model if frame is not None and frame.ok else None)

    # -- results that were not saved --------------------------------------------------------

    def results_kept(self) -> None:
        """A project was saved with the fits of every frame (``series_results_state``): they are no longer lost
        when they go, and nobody is asked to save them as a table. A run in progress is not in the project."""
        if not self.running:
            self._unsaved = False

    def _may_drop_results(self) -> bool:
        """Before the fits go (a new Start, other curves): asks when frames were fitted and not saved.
        ``False``: keep them (Cancel, or Save that did not write)."""
        if self._asking:
            return False
        if not self._unsaved or not any(frame.fitted for frame in self.fits.values()):
            return True  # nothing fitted to the end: where a stopped fit was is no result to save
        self._asking = True
        try:
            answer = QMessageBox.question(
                self, tr("In-situ series"),
                tr("The results of the last run are not saved.\nSave the table of every frame first?"),
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        finally:
            self._asking = False
        if answer == QMessageBox.Save:
            return self.save_table() is not None
        return answer == QMessageBox.Discard

    # -- saving -------------------------------------------------------------------------------

    def save_table(self, path=None):
        if self._listing_busy or not self.fits or self._start_model is None:
            return None
        path = path or QFileDialog.getSaveFileName(self, tr("Save Table of Every Frame"),
                                                   str(start_folder(self.folder) / "series_fit.csv"), "CSV (*.csv)")[0]
        if not path:
            return None
        frames = list(self.fits.values())
        header, rows = series_table(frames, self._start_model, details=True, folder=self.folder, flags=True,
                                    predict_columns=self._settings.method == "predict" or self._settings.start == "chain")

        record = self._series_record()
        comments = series_header(record, record_path_of(Path(path)).name)

        def write(target) -> None:
            with open(target, "w", newline="", encoding="utf-8") as stream:
                stream.write("".join(line + "\n" for line in comments))
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)

        try:
            write_pair(path, write, record)  # both, or neither
        except OSError as exc:
            self._status(lambda error=str(exc): tr("Could not save: {error}").format(error=error), "error")
            return None
        self._unsaved = False
        self._status(lambda name=Path(path).name: tr("Saved {name} and its record.").format(name=name), "ok",
                     action=folder_action(path))
        return path

    def _series_record(self):
        listing = dict(self._run_listing or {})
        if self._untouched_start:
            listing["model"] = UNTOUCHED
        return series_record(self._start_model, self._settings, self.folder, self.pattern_edit.text(),
                             list(self.fits.values()), q_unit=self._unit, side_from=self._side_from, listing=listing)

    def series_methods_text(self, language: Optional[str] = None) -> str:
        """The Methods and Results paragraphs of the series in ``language`` (``None``: the program's); ``""`` before
        a frame is fitted (``application.series_methods``)."""
        from ...application.series_methods import series_methods_text

        if self._start_model is None or not self.fits:
            return ""
        chinese = (language or current_language()) == "zh"
        return series_methods_text(self._start_model, self._settings, list(self.fits.values()),
                                   translate=(lambda text: translate(text, "zh") or text) if chinese else str)

    def copy_series_methods(self) -> None:
        from ...application.series_methods import NO_SERIES_RESULT
        from .methods_copy import COPIED, FitMethodsWindow

        text = self.series_methods_text()
        if not text:
            self._status(lambda: tr(NO_SERIES_RESULT), "warning")
            return
        QApplication.clipboard().setText(text)

        def show() -> None:
            window = getattr(self, "_series_methods_window", None)
            if window is not None:
                window.close()
                window.deleteLater()
            self._series_methods_window = FitMethodsWindow(self.window(), text, SERIES_METHODS_NOTE)
            self._series_methods_window.show()

        show_toast(self.window(), tr(COPIED["zh" if current_language() == "zh" else "en"]), level="ok",
                   action=(tr("Show"), show))

    def save_report(self, path=None):
        from ...application.series_report import series_report

        if self._listing_busy or not self.fits or self._start_model is None:
            return None
        path = path or QFileDialog.getSaveFileName(self, tr("Save Series Report"),
                                                   str(start_folder(self.folder) / "series_fit.md"),
                                                   tr("Markdown (*.md)"))[0]
        if not path:
            return None
        try:
            write_text_whole(path, series_report(self._series_record(), methods=self.series_methods_text()))
        except OSError as exc:
            self._status(lambda error=str(exc): tr("Could not save: {error}").format(error=error), "error")
            return None
        self._status(lambda: tr("Saved {name}.").format(name=Path(path).name), "ok", action=folder_action(path))
        return path

    def _plot_words(self, name: str) -> tuple[str, str]:
        """``(file name, title)`` of a saved plot: which value through which series, or which frame — and on
        which points. The words of the title are English, as the axes of a figure are."""
        if name == "trend":
            folder = self._folder_name()  # which sample: the files are in the saved table and record
            key, model = self.trend_combo.currentData(), self._start_model
            if model is None or not any(frame.ok for frame in self.fits.values()) or key is None:
                return "series_trend", ""
            if paired_choice(key):
                title = paired_label(model, key[0], translate=False)
                return f"series_trend_{key[0] + 1}_R_D_nm", f"{model_label_plain(model)}: {title} · {folder}"
            column = "chi2_reduced" if key == CHI2 else dict(parameter_columns(model)).get(key, "value")
            value = "χ²ᵣ" if key == CHI2 else path_name(model, key, unit=True, translate=False)
            return f"series_trend_{column}", f"{model_label_plain(model)}: {value} · {folder}"
        index = self._selected
        if index is None or not 0 <= index < len(self.paths) or not self.frame_plot.has_curves():
            return "series_frame", ""
        return f"series_frame_{index + 1:05d}", f"{index + 1} · {file_name(self.paths[index], self.folder)}"

    def _save_plot(self, plot, name: str, path=None):
        if self._listing_busy:
            return None
        start = start_folder(self.folder, self._remembered("folder"))  # no series yet: not the program's folder
        stem, title = self._plot_words(name)
        path = path or QFileDialog.getSaveFileName(self, tr("Save Plot"), str(start / f"{stem}.png"),
                                                   PLOT_FILE_FILTER)[0]
        if not path:
            return None
        try:
            if title:
                plot.plot.setTitle(title)  # in the picture only: on the page the plot's header says it
                plot.plot.layout.activate()  # its row now, not at the next turn of the event loop (half a title)
            write_plot(plot.plot, path)
        except OSError as exc:
            self._status(lambda error=str(exc): tr("Could not save: {error}").format(error=error), "error")
            return None
        finally:
            if title:
                plot.plot.setTitle(None)
        self._status(lambda name=Path(path).name: tr("Saved {name}.").format(name=name), "ok", action=folder_action(path))
        return path


SERIES_METHODS_NOTE = "Copied to the clipboard. Series report… also writes it at the top of the report."

def model_label_plain(model) -> str:
    """The families of a model in English (the title of a figure), whatever the interface language."""
    return " + ".join(FAMILIES[component.family][0] for component in model.components) or "no particle"


__all__ = ["FitSeriesResultsMixin", "PLOTS_MIN_WIDTH", "STALE", "UNTOUCHED", "frame_numbers", "model_label_plain"]

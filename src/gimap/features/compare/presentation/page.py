"""The Compare page: several series side by side (layout in ``views/compare_page_view.py``).

Series come from Analyze (its Series map: Send to Compare there, or Add ▸ The Series Map of Analyze) or
from curve files (a folder, a Batch Export of Analyze, chosen files: ``series_input``). Every change — a series added, removed or renamed, the q range, shape only, the end
frames — compares again in the background (a second or two); the steps say where things stand.
One user action gives one notice: adding a series (or opening a project) toasts when its comparison is
ready; a change of the settings only updates the status line and the steps. Errors and written files
always toast. Errors of the files and the comparison are said in the interface language (``errors``);
reading curve files (the status line counts them), dropped folders and curve files, and Remove All with its
Undo, are in ``series_input``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import QEvent, QPoint, QSignalBlocker, Qt, QTimer
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QShortcut, QTableWidgetItem, QWidget

from src.gimap.app.presentation.components import Toast, show_toast, visible_toasts
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.stage_text import axis_symbol
from src.gimap.app.presentation.task_runner import TaskRunner
from src.gimap.app.presentation.theme import theme_manager

from ..application import CompareService, CompareSettings, SeriesData
from .errors import error_text
from .render import LONE_TEXT, CompareRenderMixin, difference_text
from .samples import CompareSamplesMixin, samples_only
from .save_all import CompareSaveAllMixin
from .time_axis import CompareTimeMixin, time_entry
from .series_input import CompareInputMixin, same_series
from .views.compare_page_view import RANGE_DECIMALS, RANGE_LIMITS, ComparePageView

PREFERENCES_KEY = "compare_page"
DELAY_MS = 300
"""Quiet time after a change before comparing again."""


class ComparePage(CompareSaveAllMixin, CompareTimeMixin, CompareSamplesMixin, CompareRenderMixin, CompareInputMixin, QWidget,
                  ComparePageView):
    def __init__(self, service: CompareService, *, task_runner: Optional[TaskRunner] = None, preferences=None,
                 analyze_map: Optional[Callable[[], Optional[tuple]]] = None,
                 compare_sputter: Optional[Callable[[], None]] = None,
                 route_folders: Optional[Callable[[list[Path]], bool]] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setup_ui(self)
        self.service = service
        self.tasks = task_runner or TaskRunner(self)
        self.preferences = preferences
        self._analyze_map = analyze_map
        self._route_folders = route_folders
        self.sputter_action.setVisible(compare_sputter is not None)
        if compare_sputter is not None:
            self.sputter_action.triggered.connect(compare_sputter)
        else:
            self.add_button.menu().removeAction(self.sputter_action)
        self.series: list[SeriesData] = []
        self.comparison = None
        self._compared: list[SeriesData] = []
        self._compared_settings: Optional[CompareSettings] = None
        """The series ``comparison`` was made from (``series`` may have changed since: saving waits)."""
        self._failure: Optional[tuple] = None
        """``(series, reason, settings)`` of the last failed comparison."""
        self._q_range: Optional[tuple] = None
        self._running = False
        self._again = False
        self._announce = False
        """A series was added (or a project opened): toast when the comparison is ready."""
        self._status_text: Optional[Callable[[], str]] = None
        """Makes the status line again in another interface language (``refresh_language``)."""
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DELAY_MS)
        self._timer.timeout.connect(self.recompute)
        self._init_reading()
        self._connect()
        self.setAcceptDrops(True)  # a folder or curve files dropped anywhere on the page (``series_input``)
        self.show_step("series")
        self.refresh()
        self._render()  # the empty state

    def _connect(self) -> None:
        self.step_rail.stepChosen.connect(self.show_step)
        self.add_samples_action.triggered.connect(lambda: self.add_samples())
        self.add_map_action.triggered.connect(self.add_from_analyze)
        self.add_folder_action.triggered.connect(lambda: self.add_folder())
        self.add_files_action.triggered.connect(lambda: self.add_files())
        self.add_store_action.triggered.connect(lambda: self.add_store())
        self.add_button.menu().aboutToShow.connect(self._menu_shown)
        self.empty_state.actionRequested.connect(self._add_menu_at_empty_state)
        self.remove_button.clicked.connect(self.remove_selected)
        self.delete_shortcut = QShortcut(QKeySequence(QKeySequence.Delete), self.series_table)
        self.delete_shortcut.setContext(Qt.WidgetWithChildrenShortcut)  # a name being edited keeps its Delete key
        self.delete_shortcut.activated.connect(self.remove_selected)
        self.clear_button.clicked.connect(self.clear_all)
        self.series_table.itemChanged.connect(self._renamed)
        self._connect_result_controls()
        self._connect_samples()
        self.save_all_action.triggered.connect(lambda: self.save_all())
        theme_manager().changed.connect(self._restyle)

    def set_analyze_source(self, provider: Optional[Callable[[], Optional[tuple]]]) -> None:
        """``provider()`` → ``(series_map, name)`` of Analyze's current Series map, or ``None``."""
        self._analyze_map = provider

    def show_step(self, key: str) -> None:
        self.step_rail.set_current(key)
        self.step_stack.setCurrentWidget(self.step_pages[key])

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.FontChange and self.comparison is not None:
            QTimer.singleShot(0, self._refit_names)  # a new font size: the names would be cut at the old width

    def _restyle(self, *_args) -> None:
        """Another theme: the series' names in colours readable on it."""
        try:
            self._color_names()
        except RuntimeError:  # the page is already gone
            self._disconnect_theme()

    def _disconnect_theme(self) -> None:
        try:
            theme_manager().changed.disconnect(self._restyle)
        except (TypeError, RuntimeError):  # not connected
            pass

    def refresh_language(self) -> None:
        """After a switch of the interface language (``i18n.language_changed``): what this page composed with
        ``tr`` at run time — the chip, the steps, the summary, the tables, the details, the components, the
        plot titles, the empty state, the reason a comparison failed and the status line (made by a function
        whenever it holds a composed text or an error) — again."""
        self.refresh()
        self._render()
        if self._status_text is not None:
            self.status_label.setText(self._status_text())
        self._refresh_reading_language()

    # -- series ------------------------------------------------------------------------------

    def _unique(self, name: str, *, skip: Optional[int] = None) -> str:
        """``name``, or “name (2)” … when another series has it (``skip``: the row being renamed)."""
        names = {item.name for index, item in enumerate(self.series) if index != skip}
        names.update(entry.get("name", "") for entry in self._unloaded.values())
        if name not in names:
            return name
        index = 2
        while f"{name} ({index})" in names:
            index += 1
        return f"{name} ({index})"

    def add_series(self, data: SeriesData) -> SeriesData:
        """Adds ``data`` (its name made unique) and compares again; the same series twice is refused with
        a warning, and the one already there is returned."""
        for existing in self.series:
            if same_series(existing, data):
                self._status(lambda name=existing.name: tr("{name} is already in Compare.").format(name=name), "warning")
                return existing
        if data.paths and self._unloaded:
            expected = sorted(data.paths)
            for index, entry in self._unloaded.items():
                if sorted(entry["files"]) == expected:
                    del self._unloaded[index]
                    if not self._unloaded:
                        self._close_restore_notice()
                    break
        data = data.renamed(self._unique(data.name))
        self.series.append(data)
        self._announce = True  # one toast when its comparison is ready
        self._status(lambda name=data.name, rows=data.rows: tr("Added {name}: {frames} frames.").format(
            name=name, frames=rows) if rows > 1 else trf("Added {name}: one curve.", name=name))
        self.refresh()
        self._schedule()
        QTimer.singleShot(0, self._ask_units)  # files without a q unit: asked once (``reading``)
        return data

    def add_map(self, series_map, name: str) -> Optional[SeriesData]:
        """Analyze's Series map (Send to Compare)."""
        try:
            return self.add_series(self.service.series_from_map(series_map, name))
        except (ValueError, AttributeError) as exc:
            self._status(lambda error=str(exc): tr("Could not add the map: {error}").format(error=error_text(error)),
                         "error")
            return None

    def _menu_shown(self) -> None:
        self.add_map_action.setEnabled(self._analyze_map is not None and self._analyze_map() is not None)

    def _add_menu_at_empty_state(self) -> None:
        """The empty state's Add: the same menu as the command bar's, under its button."""
        button = self.empty_state.action_button
        self.add_button.menu().popup(button.mapToGlobal(QPoint(0, button.height())))

    def add_from_analyze(self) -> Optional[SeriesData]:
        found = self._analyze_map() if self._analyze_map is not None else None
        if found is None:
            self._status(lambda: tr("Build a map in Analyze ▸ Series first."), "warning")
            return None
        return self.add_map(*found)

    def _emptied(self) -> None:
        """No series left (Remove All, or the last one removed): the empty state, and the next series
        start from their whole range."""
        self.comparison = None
        self._compared, self._failure = [], None
        self._announce = False
        self._close_error_notice()
        self._q_range = None
        self._show_range(0.0, 0.0, limits=RANGE_LIMITS)
        self.status_label.setText("")  # the last comparison's line would be stale
        self._status_text = None
        self.refresh()
        self._render()

    def _renamed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if item.column() != 0 or not 0 <= row < len(self.series):
            return
        old, typed = self.series[row].name, item.text()
        name = " ".join(typed.split())  # a pasted line break or tab: one space
        notice = None
        if name and name != old:
            unique = self._unique(name, skip=row)  # two series of one name: the tables and the record mix them up
            if unique != name:
                notice = lambda typed=name, given=unique: tr("{name} is already a series: this one is {unique}.").format(
                    name=typed, unique=given)
            name = unique
        if (name or old) != typed:
            with QSignalBlocker(self.series_table):
                item.setText(name or old)  # an emptied name: the old one back
        if not name or name == old:
            return
        self.series[row] = self.series[row].renamed(name)
        self._sync_save()  # the comparison still has the old name until it is made again
        self._schedule()
        if notice is not None:
            self._status(notice)  # explain the chosen name after the generic pending-comparison status

    # -- settings ------------------------------------------------------------------------------

    def settings(self) -> CompareSettings:
        return CompareSettings(q_range=self._q_range, shape_only=self.shape_check.isChecked(),
                               end_frames=self.end_spin.value())

    def _range_edited(self) -> None:
        low, high = self.q_low_spin.value(), self.q_high_spin.value()
        self._q_range = (low, high)
        self._schedule()

    def whole_range(self) -> None:
        self._q_range = None
        self._schedule()

    def _show_range(self, low: float, high: float, *, limits: Optional[tuple] = None) -> None:
        """The compared range in the spins; ``limits``: how far they go (the common grid of the series),
        with a step of about a hundredth of it (0.01 Å⁻¹ for q, 1° for χ over 360°)."""
        for spin, value in ((self.q_low_spin, low), (self.q_high_spin, high)):
            with QSignalBlocker(spin):
                if limits is not None:
                    spin.setRange(*limits)
                    span = float(limits[1]) - float(limits[0])
                    if span > 0:
                        spin.setSingleStep(max(10.0 ** -RANGE_DECIMALS, 10.0 ** math.floor(math.log10(span / 100.0))))
                if spin.value() != float(value):
                    spin.setValue(float(value))

    # -- comparing ------------------------------------------------------------------------------

    def _schedule(self) -> None:
        self._timer.start()
        self.refresh()
        self._render()
        if not self.comparison_current() and self.series and not self._reading:
            self._status(lambda: tr("Comparing …"))

    def recompute(self) -> None:
        if self._disposed:
            return
        self._timer.stop()
        if self._reading:  # curve files are being read (``series_input``): once they are in, not in between
            self._timer.start()
            return
        if not self.series:
            self._emptied()
            return
        if self.lone_curve():  # nothing to compare it with yet: the empty state says so (``_show_waiting``)
            self.comparison, self._compared, self._failure = None, [], None
            self.refresh()
            self._render()
            self._status(lambda: tr(LONE_TEXT))
            return
        if self._running:
            self._again = True
            return
        self._running, self._again = True, False
        series, settings = list(self.series), self.settings()
        self.status_progress.show()
        self._status(lambda count=len(series): tr("Comparing {n} series …").format(n=count))
        self.tasks.submit("compare", lambda: self.service.compare(series, settings),
                          on_done=lambda comparison: self._computed(series, settings, comparison),
                          on_error=lambda message, _trace: self._failed(series, settings, message))

    def lone_curve(self) -> bool:
        """One sample and nothing else: a curve, with nothing to compare it with."""
        return len(self.series) == 1 and self.series[0].rows < 2

    def _finished(self) -> bool:
        self._running = False
        self.status_progress.hide()
        if self._again:
            self.recompute()
            return False
        return True

    def _current(self, series) -> bool:
        """``series`` are still the page's (no series added, removed, renamed or reopened meanwhile)."""
        return len(series) == len(self.series) and all(a is b for a, b in zip(series, self.series))

    def comparison_current(self) -> bool:
        """The result belongs to the current series and complete comparison settings."""
        return (not self._reading and self.comparison is not None and self._current(self._compared)
                and self._compared_settings == self.settings())

    def failure_reason(self) -> str:
        """Why the page's series (as they are) could not be compared; empty when they have not failed."""
        if self._failure is None or not self.series or not self._current(self._failure[0]) or self._failure[2] != self.settings():
            return ""
        return self._failure[1]

    def _computed(self, series, settings, comparison) -> None:
        if not self._finished():
            return  # changed meanwhile: comparing again
        if self._reading or not self._current(series) or settings != self.settings():  # superseded inputs
            self.refresh()
            return
        self.comparison, self._compared, self._failure = comparison, list(series), None
        self._compared_settings = settings
        self._close_error_notice()  # “Could not compare …” was about series that are compared now
        # A partial edit can finish before the user enters the second bound. Keep their first bound.
        low, high = settings.q_range or _outward(comparison.q.min(), comparison.q.max())
        self._show_range(low, high, limits=_outward(np.nanmin(comparison.q), np.nanmax(comparison.q)))
        self.refresh()
        self._render()
        announce, self._announce = self._announce, False
        level = "warning" if self._time_notice() else "ok"  # (the time axis went back to frames)
        self._status(lambda: " ".join(text for text in (self._compared_text(comparison), self._time_notice()) if text),
                     level, toast=announce)  # settings changes: status line only
        if self.step_rail.current() == "series":
            self.show_step("results")

    @staticmethod
    def _compared_text(comparison) -> str:
        count, groups = len(comparison.results), len(set(comparison.groups))
        if samples_only(comparison):
            return (trf("{n} samples compared: {k} groups.", n=count, k=groups) if groups > 1 else
                    trf("{n} samples compared.", n=count) if count < 3 else trf("{n} samples compared. No clear groups.", n=count))
        if count < 3:
            return tr("{n} series compared.").format(n=count)
        if groups > 1:
            return tr("{n} series compared: {k} groups.").format(n=count, k=groups)
        return tr("{n} series compared. No clear groups.").format(n=count)

    def _failed(self, series, settings, message: str) -> None:
        if not self._finished():
            return
        if self._reading or not self._current(series) or settings != self.settings():  # superseded inputs
            self.refresh()
            return
        self.comparison, self._compared, self._failure = None, [], (list(series), str(message), settings)
        self._announce = False
        self.refresh()
        self._render()
        self._status(lambda: tr("Could not compare: {reason}").format(reason=error_text(message)), "error",
                     comparison_error=True)

    def refresh(self) -> None:
        """The series table, the chip and what each step says."""
        self._show_unloaded()
        self.q_unit_button.setVisible(any(item.unstated_units for item in self.series))
        self.q_unit_button.setEnabled(not self._reading)
        with QSignalBlocker(self.series_table):
            self.series_table.setRowCount(len(self.series))
            for row, item in enumerate(self.series):
                origin, tip = self._series_origin(item)
                name = QTableWidgetItem(item.name)
                name.setToolTip(tip)
                self.series_table.setItem(row, 0, name)
                for column, text in ((1, str(item.rows)), (2, origin)):
                    cell = QTableWidgetItem(text)
                    cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                    cell.setToolTip(tip)
                    self.series_table.setItem(row, column, cell)
        frames = sum(item.rows for item in self.series)
        has = bool(self.series)
        self.sputter_button.setVisible(not has and self.sputter_action.isVisible())
        self.remove_button.setVisible(has)
        self.clear_button.setVisible(has or bool(self._unloaded))
        # No series: the chip is empty and the empty state on the right says what to do (Add's tooltip: how).
        only = has and all(item.rows < 2 for item in self.series)  # every row a sample (one curve)
        samples = tr("1 sample") if len(self.series) == 1 else trf("{n} samples", n=len(self.series))
        self.chip.setText(samples if only else
                          tr("{n} series · {frames} frames").format(n=len(self.series), frames=frames) if has else "")
        self.step_rail.set_state("series", "busy" if self._reading else "ok" if has else "pending",
                                tr("Reading curve files …") if self._reading else
                                samples if only else
                                tr("{n} series").format(n=len(self.series)) if has else tr("Add a series"))
        comparison = self.comparison if self.comparison_current() else None
        x_label = comparison.x_label if comparison is not None else (self.series[0].x_label if self.series else "q (Å⁻¹)")
        axis = axis_symbol(x_label)
        if comparison is None:
            if self._reading:
                self.step_rail.set_state("compare", "pending", tr("Reading curve files …"))
                self.step_rail.set_state("results", "pending", "")
            elif self.failure_reason():  # the series listed cannot be compared: say so, not “add a series”
                for key in ("compare", "results"):
                    self.step_rail.set_state(key, "error", tr("Could not compare"))
            elif self.lone_curve():
                self.step_rail.set_state("compare", "pending", tr("Add another sample"))
                self.step_rail.set_state("results", "pending", "")
            elif has:  # a comparison is on its way (one is always scheduled after a change)
                self.step_rail.set_state("compare", "pending", tr("Comparing …"))
                self.step_rail.set_state("results", "busy", tr("Comparing …"))
            else:  # said once, on the Compare row (the grey number of Results says it waits too)
                self.step_rail.set_state("compare", "pending", tr("After a series is added"))
                self.step_rail.set_state("results", "pending", "")
            self._show_waiting()
        else:
            span = f"{comparison.compared.min():.4g}–{comparison.compared.max():.4g}"
            self.step_rail.set_state("compare", "ok", tr("{axis} {span} · {what}").format(
                axis=axis, span=span, what=tr("shape") if comparison.shape_only else tr("shape and level")))
            self._set_result_step(comparison)
        self.range_label.setText(tr("{axis} range").format(axis=axis))
        tip = tr("The range of {label} compared; leave out a noisy edge or a detector artefact").format(label=x_label)
        for widget in (self.q_low_spin, self.q_high_spin, self.whole_range_button):
            widget.setEnabled(has)
        for spin in (self.q_low_spin, self.q_high_spin):
            spin.setToolTip(tip)
        shape_only = comparison.shape_only if comparison is not None else self.shape_check.isChecked()
        self.distance_label.setText(tr("How different (percent of intensity, shape):") if shape_only else
                                    tr("How different (percent of intensity, shape and level):"))
        self._sync_save()  # (what the steps do: the method line, the tables' tooltips)

    def _sync_save(self) -> None:
        """Save: shown once there is a comparison, and waiting (disabled) while the series have changed
        since — its tables would pair the comparison with other series."""
        self.save_button.setVisible(self.comparison is not None)
        self.save_button.setEnabled(self.comparison_current())

    @staticmethod
    def _results_detail(comparison) -> str:
        """The Results step's one line: what came out — how far two end states are apart, the groups from three
        series on (one series: that it was described)."""
        count, groups = len(comparison.results), len(set(comparison.groups))
        if count == 2 and samples_only(comparison):
            return trf("{value} % apart", value=difference_text(comparison.distance[0, 1]))
        if count == 2:
            return trf("End states {end} % apart", end=difference_text(comparison.distance[0, 1]))
        if count < 3:
            return tr("{n} series compared").format(n=count)
        return tr("{n} groups").format(n=groups) if groups > 1 else tr("No clear groups")

    # -- status, preferences, project ---------------------------------------------------------

    def _status(self, text, level: str = "info", *, toast: Optional[bool] = None, action=None,
                comparison_error=False, restore_error=False) -> None:
        """The status line; a toast for warnings and errors (``toast`` decides otherwise), shown wherever
        the user is in the window. ``action``: ``(title, callback)`` on the toast. ``text``: the line, or a
        function that makes it — made again after a switch of the interface language (a composed text, an
        error: always a function)."""
        self._status_text = text if callable(text) else None
        text = text() if callable(text) else text
        self.status_label.setText(text)
        if toast is None:
            toast = level in ("warning", "error")
        if toast and self.window().isVisible():
            if action is None:
                shown = show_toast(self.window(), text, level=level)
            else:
                shown = show_toast(self.window(), text, level=level, action=action)
            if level == "error" and comparison_error:
                self._error_notice = shown
            if level == "error" and restore_error:
                self._restore_notice = shown

    _restore_notice = None

    def _close_restore_notice(self) -> None:
        notice, self._restore_notice = self._restore_notice, None
        if isinstance(notice, Toast) and notice in visible_toasts(self.window()):
            notice.close()

    _error_notice = None
    """The notice of the last error (it stays until it is closed, or until a comparison succeeds)."""

    def _close_error_notice(self) -> None:
        notice, self._error_notice = self._error_notice, None
        if isinstance(notice, Toast) and notice in visible_toasts(self.window()):
            notice.close()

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

    def project_state(self, project_path=None) -> dict:
        """The settings and loaded series; project.save supplies a unique path for each array generation."""
        if self._reading:
            raise ValueError(tr("Wait for Compare imports to finish, or cancel them, before saving the project."))
        state = {"q_range": list(self._q_range) if self._q_range else None, "shape_only": self.shape_check.isChecked(),
                 "end_frames": self.end_spin.value(), "series": []}
        arrays = {}
        for index, item in enumerate(self.series):
            if item.paths:
                entry = {"name": item.name, "files": list(item.paths)}
                if item.missing_q_unit:
                    entry["missing_q_unit"] = item.missing_q_unit
                if item.file_sha256:
                    entry["file_sha256"] = list(item.file_sha256)
                state["series"].append({**entry, **time_entry(item)})
                continue
            arrays[f"x_{index}"], arrays[f"image_{index}"] = item.x, item.image
            state["series"].append({"name": item.name, "arrays": index, "labels": list(item.labels),
                                    "x_label": item.x_label, "source": item.source,
                                    "batch_table": getattr(item, "batch_table", False), **time_entry(item)})
        if arrays and project_path is not None:
            sidecar = Path(project_path).with_suffix(".compare.npz")
            np.savez_compressed(sidecar, **arrays)
            state["arrays_file"] = sidecar.name
        elif arrays:
            state["series"] = [entry for entry in state["series"] if "files" in entry]
        for index, entry in getattr(self, "_unloaded", {}).items():
            state["series"].insert(index, dict(entry))
        return state

    def apply_project_state(self, data: dict, project_path=None) -> list[str]:
        notes = []
        self.cancel_import(announce=False)
        self.tasks.cancel("compare")
        self._running = self._again = False
        self._timer.stop()
        self.status_progress.hide()
        self._close_restore_notice()
        self._changed, self._header_units = [], []
        self._units_asked.clear()
        self._unloaded = {index: dict(entry) for index, entry in enumerate(data.get("series") or ())
                          if entry.get("files")}
        self.series.clear()
        self._emptied()
        with QSignalBlocker(self.shape_check):
            self.shape_check.setChecked(bool(data.get("shape_only", True)))
        with QSignalBlocker(self.end_spin):
            self.end_spin.setValue(int(data.get("end_frames", 10)))
        rng = data.get("q_range")
        self._q_range = tuple(rng) if rng else None
        self.comparison, self._compared, self._failure = None, [], None
        self.refresh()
        self._render()
        sidecar = (Path(project_path).parent / data["arrays_file"]
                   if data.get("arrays_file") and project_path is not None else None)
        for entry in data.get("series") or ():
            files = entry.get("files")
            missing = (not any(Path(path).exists() for path in files) if files is not None
                       else sidecar is None or not sidecar.is_file())
            if missing:
                notes.append(trf("Compare: {name} is missing", name=entry.get("name", "series")))
                continue
            self._enqueue_import(entry=dict(entry), sidecar=sidecar)
        return notes  # read errors of files that exist are reported asynchronously by the import status

    def dispose(self) -> None:
        self._disposed = True
        self.cancel_import(announce=False)
        self.tasks.cancel("compare")
        self._disconnect_theme()
        self._timer.stop()
        for plot in (self.change_plot, self.paths_plot, self.end_plot):
            plot.dispose()


def _outward(low: float, high: float) -> tuple[float, float]:
    """``low`` and ``high`` rounded outwards to the decimals the spins show, so an edge point is never
    rounded out of the compared range."""
    scale = 10.0 ** RANGE_DECIMALS
    low, high = float(low), float(high)
    down, up = math.floor(low * scale) / scale, math.ceil(high * scale) / scale
    if down > low:  # the product rounded up: one step further out
        down -= 1.0 / scale
    if up < high:
        up += 1.0 / scale
    return down, up


__all__ = ["ComparePage"]

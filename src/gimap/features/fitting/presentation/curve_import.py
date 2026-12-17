"""Cancellable table inspection and explicit column choices for curve imports."""

from dataclasses import dataclass
from pathlib import Path
from threading import Event
from uuid import uuid4

from PyQt5 import sip
from PyQt5.QtCore import QSignalBlocker, QTimer
from PyQt5.QtWidgets import QApplication, QDialog, QListWidgetItem, QTableWidgetItem

from src.gimap.app.presentation.i18n import apply_to, current_language, language_changed, tr, trf
from src.gimap.app.presentation.task_runner import TaskRunner

from ..application.curve_sources import by_position, sources_from_table, unnamed_roles
from ..application.models import InSituSourceFrame, LoadCurveRequest
from .unit_texts import read_error
from .views.curve_import_view import CurveImportView


NXCANSAS_NOTE = ("Each NXcanSAS SASdata group supplies one curve. Idev gives the intensity uncertainty and Qdev gives "
                 "the q resolution when present. The preview shows the first curve.")
BY_POSITION_NOTE = ("Column names not recognized: the columns are read by position (q, I, σ). "
                    "Check the role above each column.")
CHECK_POSITION_NOTE = ("Column names not recognized, and column 3 may not be σ (more than three columns, negative "
                       "values or larger than I). Check the role above each column before importing.")
NXCANSAS_FITS_NOTE = ("NXcanSAS file of fits: its {count} measured curves are imported, not the models beside them "
                      "(Q, I and Idev as σ); the rows shown are those of the first curve in the file.")


@dataclass(frozen=True)
class CurveImportPlan:
    sources: tuple[InSituSourceFrame, ...]
    independent: bool
    q_unit: str
    unit_chosen: bool = False
    """The unit was chosen here for curves whose files state none (remembered for their folder)."""


class _InspectionLifetime:
    """Keep cancellation independent of the QWidget, including during cyclic GC."""

    def __init__(self, tasks, key, owns_tasks):
        self.token = Event()
        self.tasks, self.key, self.owns_tasks = tasks, key, owns_tasks
        if owns_tasks:
            tasks.busy_changed.connect(self.retire_if_idle)

    def cancel(self):
        self.token.set()
        if not sip.isdeleted(self.tasks):
            self.tasks.cancel(self.key)
            self.retire_if_idle()

    def retire_if_idle(self, *_args):
        if (self.owns_tasks and self.token.is_set() and not sip.isdeleted(self.tasks)
                and not self.tasks.is_busy()):
            self.tasks.deleteLater()


UNIT_TEXT = {"angstrom": "Å⁻¹", "nm": "nm⁻¹", "m": "m⁻¹"}


class CurveImportDialog(QDialog, CurveImportView):
    """``import_plan`` is populated only after every file was inspected and accepted.

    ``inspect_curve_table(path)`` is the view-model's read-only table inspector. It runs on a worker;
    layout changes and ``sources_from_table`` only construct source tokens, never read full curves.
    An optional shared TaskRunner must outlive this dialog.
    """

    def __init__(self, paths, inspect_curve_table, parent=None, *, task_runner=None, q_unit="angstrom",
                 folder_unit=None):
        super().__init__(parent)
        self.paths = tuple(Path(path) for path in paths)
        self.import_plan = None
        self.single_reader = None
        self.single_curve = None
        self._reading = False
        self._inspector = inspect_curve_table
        self._previews = [None] * len(self.paths)
        self._layouts = ["single"] * len(self.paths)
        self._errors = {}
        self._layout_notices = {}
        self._active_index = -1
        self._complete = False
        self._disposed = False
        self.tasks = task_runner or TaskRunner(QApplication.instance(), max_threads=1)
        self._task_key = "curve-import-" + uuid4().hex
        self._lifetime = _InspectionLifetime(self.tasks, self._task_key, task_runner is None)
        self.destroyed.connect(self._lifetime.cancel)
        self.setup_curve_import_view()
        self._previous_unit = "nm^-1" if q_unit in {"nm", "nm^-1"} else "A^-1"
        if folder_unit in {"angstrom", "nm"}:  # chosen before for these files' folder: preselected, still shown
            self.q_unit_combo.setCurrentIndex(self.q_unit_combo.findData("nm^-1" if folder_unit == "nm" else "A^-1"))
        self.q_unit_combo.currentIndexChanged.connect(self.refresh_language)
        self.mode_combo.currentIndexChanged.connect(self.refresh_language)
        self.skip_failed.toggled.connect(self.refresh_language)
        for path in self.paths:
            item = QListWidgetItem(path.name, self.file_list)
            item.setToolTip(str(path))
        self.file_list.currentRowChanged.connect(self._show_current)
        self.layout_combo.currentIndexChanged.connect(self._layout_changed)
        self.apply_all_button.clicked.connect(self._apply_all)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.inspect_job.cancelRequested.connect(self.reject)
        language_changed().connect(self.refresh_language)
        self.file_list.setCurrentRow(0)
        self.refresh_language()
        self._start_timer = QTimer(self)
        self._start_timer.setSingleShot(True)
        self._start_timer.timeout.connect(self._inspect_next)
        self._start_timer.start(0)

    def _inspect_next(self):
        if self._disposed:
            return
        self._active_index += 1
        if self._active_index >= len(self.paths):
            self._complete = True
            self.refresh_language()
            return
        index = self._active_index
        inspector, path, token = self._inspector, self.paths[index], self._lifetime.token

        def inspect():
            if token.is_set():
                return None
            result = inspector(path)
            return None if token.is_set() else result

        self.refresh_language()
        self.tasks.submit(self._task_key, inspect, on_done=self._inspected, on_error=self._inspect_failed)

    def _inspected(self, preview):
        if self._disposed or self._lifetime.token.is_set() or preview is None:
            return
        self._previews[self._active_index] = preview
        self._layouts[self._active_index] = (
            "shared_q" if preview.suggested_layout == "shared_q" and preview.allow_shared_q else "single")
        try:
            self._sources(self._active_index)
        except ValueError as exc:
            self._errors[self._active_index] = str(exc)
        self._inspect_next()

    def _inspect_failed(self, message, _trace):
        if self._disposed or self._lifetime.token.is_set():
            return
        self._errors[self._active_index] = message
        self._inspect_next()

    def _sources(self, index):
        preview = self._previews[index]
        if preview is None or index in self._errors:
            return ()
        return sources_from_table(preview, self._layouts[index])

    def _same_columns(self):
        if not self._complete or self._errors or len(self.paths) < 2:
            return False
        keys = {(p.column_names, p.has_header, p.analyze_export) for p in self._previews if p is not None}
        return len(keys) == 1

    def _layout_changed(self):
        index = self.file_list.currentRow()
        if not 0 <= index < len(self.paths) or self._previews[index] is None:
            return
        preview = self._previews[index]
        layout = self.layout_combo.currentData()
        if layout == "shared_q" and not preview.allow_shared_q:
            self._show_current()
            return
        try:
            sources_from_table(preview, layout)
        except ValueError as exc:
            self._layout_notices[index] = str(exc)
            self.refresh_language()
            return
        self._layout_notices.pop(index, None)
        self._layouts[index] = layout
        self.refresh_language()

    def _apply_all(self):
        if not self._same_columns():
            return
        index = self.file_list.currentRow()
        layout = self._layouts[index]
        if layout == "shared_q" and any(not p.allow_shared_q for p in self._previews):
            return
        self._layouts = [layout] * len(self.paths)
        self._layout_notices.clear()
        self.refresh_language()

    def _show_current(self, *_args):
        if self._disposed:
            return
        index = self.file_list.currentRow()
        preview = self._previews[index] if 0 <= index < len(self.paths) else None
        self.preview_table.clear()
        self.preview_table.setRowCount(0)
        self.preview_table.setColumnCount(0)
        self.file_path_label.setText(str(self.paths[index]) if 0 <= index < len(self.paths) else "")
        self.layout_combo.setEnabled(preview is not None and index not in self._errors and not preview.curve_titles)
        self.apply_all_button.setEnabled(self._same_columns())
        self.apply_all_button.setToolTip(tr(
            "Apply this layout to files with identical column headings."
            if self._same_columns() else "Files with different columns must be reviewed individually."))
        if preview is None:
            self.layout_note.setText(trf("Could not inspect this file: {error}", error=tr(self._errors[index]))
                                     if index in self._errors else tr("Waiting for the file preview …"))
            self.unit_note.clear()
            return
        layout = self._layouts[index]
        with QSignalBlocker(self.layout_combo):
            self.layout_combo.setCurrentIndex(self.layout_combo.findData(layout))
            self.layout_combo.model().item(self.layout_combo.findData("shared_q")).setEnabled(preview.allow_shared_q)
        note = ""
        if index in self._errors:
            note = trf("Could not import this table: {error}", error=tr(self._errors[index]))
        elif index in self._layout_notices:
            note = trf("Layout not changed: {error}", error=tr(self._layout_notices[index]))
        elif preview.curve_titles and len(preview.measured_curves) < len(preview.curve_titles):
            note = trf(NXCANSAS_FITS_NOTE, count=len(preview.measured_curves))
        elif preview.curve_titles:
            note = NXCANSAS_NOTE
        elif preview.analyze_export:
            if preview.column_count <= 3:
                note = "One cut from Analyze. The columns belong to the same curve."
            else:
                note = "Analyze export: q, I, σ and pixel counts describe one curve. Shared-q import is disabled."
        elif preview.resolution_columns:
            note = "The dQ column supplies the Gaussian width at each point when you choose Resolution from the file."
        elif layout == "single" and unnamed_roles(preview):
            note = BY_POSITION_NOTE if by_position(preview) else CHECK_POSITION_NOTE
        elif preview.named_single and preview.uncertainty_columns and preview.uncertainty_columns != (2,):
            note = "Columns matched by name. Check q, intensity and uncertainty in the preview."
        elif preview.uncertainty_columns:
            note = ("Named uncertainty columns cannot be imported as intensities. Only q, I and σ are used; "
                    "put curves with separate uncertainties in separate q, I, σ files.")
        elif preview.suggested_layout == "ambiguous":
            note = ("No unambiguous column roles were found. The default treats column 3 as σ, not another curve. "
                    "Choose Shared q if the remaining columns are intensities; values are not used to guess.")
        elif layout == "single" and preview.column_count > 3:
            note = "Only q, I and σ are used; columns after the third are ignored."
        elif layout == "shared_q":
            note = "Every column after q is a separate intensity curve. No uncertainty column is used."
        why_single = note  # why Shared q is not offered, on the layout box
        if note.startswith("Named uncertainty columns") and preview.column_count <= 3:  # q, I, σ named: confirmed
            note = "Columns matched by name: q, intensity and uncertainty (σ)."
        self.layout_note.setText(tr(note))
        self.layout_combo.setToolTip(tr(why_single) if not preview.allow_shared_q else "")
        self.preview_table.setColumnCount(preview.column_count)
        rows = preview.sample_rows[:10]
        self.preview_table.setRowCount(len(rows))
        roles = ["q"] + (["Intensity"] * (preview.column_count - 1) if layout == "shared_q"
                          else ["Intensity", "Uncertainty (σ)"] + ["Ignored"] * max(0, preview.column_count - 3))
        if preview.resolution_columns and preview.curve_titles:
            roles = ["q" if i == 0 else "Intensity" for i in range(preview.column_count)]
            for column in preview.uncertainty_columns:
                roles[column] = "Uncertainty (σ)"
        elif preview.resolution_columns or (preview.named_single and layout == "single" and index not in self._errors
                                            and not unnamed_roles(preview)):
            roles = ["Ignored"] * preview.column_count
            for source in self._sources(index):
                cols = source.columns
                roles[cols.q], roles[cols.intensity] = "q", "Intensity"
                if cols.sigma is not None:
                    roles[cols.sigma] = "Uncertainty (σ)"
        for column in preview.resolution_columns:
            roles[column] = "Resolution (dQ)"
        headers = [trf("{name}\nRole: {role}", name=name if preview.has_header else trf("Column {n}", n=i + 1),
                       role=tr(roles[i])) for i, name in enumerate(preview.column_names)]
        self.preview_table.setHorizontalHeaderLabels(headers)
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                self.preview_table.setItem(row, column, QTableWidgetItem(str(value)))
        if preview.curve_units:
            missing = [str(i + 1) for i in preview.measured_curves if not preview.curve_units[i]]
            self.unit_note.setText(
                trf("Check the q unit for the following curve numbers before choosing it below: {numbers}.", numbers=", ".join(missing[:8]) + ("…" if len(missing) > 8 else ""))
                if missing else tr("Each measured curve uses its own q unit."))
            return
        unit_text = UNIT_TEXT.get(preview.unit, preview.unit)
        self.unit_note.setText(trf("q unit from this file's header: {unit}", unit=unit_text)
                               if preview.unit else tr("No q unit in this header: the selected fallback unit will be used."))

    def _needs_unit(self):
        return any(p is not None and None in p.imported_units and i not in self._errors
                   for i, p in enumerate(self._previews))

    def _confirmed(self):
        return (self._complete and (not self._needs_unit() or self.q_unit_combo.currentData() is not None)
                and (not self._errors or (self.mode_combo.currentData() and self.skip_failed.isChecked())))

    def refresh_language(self, *_args):
        if self._disposed or self._reading:
            return
        apply_to(self, current_language())
        total = 0
        needs_unit = self._needs_unit()
        self.q_unit_label.setVisible(needs_unit)
        self.q_unit_combo.setVisible(needs_unit)
        self.q_unit_combo.setEnabled(needs_unit and self._complete)
        for index, path in enumerate(self.paths):
            if index in self._errors:
                state = tr("Read failed")
            elif self._previews[index] is not None:
                count = len(self._sources(index))
                total += count
                units = self._previews[index].imported_units
                state = tr("1 curve") if count == 1 else trf("{count} curves", count=count)
                captions = [UNIT_TEXT.get(u, u) for u in dict.fromkeys(units) if u]
                if None in units:
                    captions.append(trf("Selected: {unit}", unit=self.q_unit_combo.currentText())
                                    if self.q_unit_combo.currentData() else tr("Choose unit"))
                caption = " / ".join(captions)
                state = f"{caption} · {state}"
            else:
                state = tr("Checking …" if index == self._active_index else "Waiting")
            self.file_list.item(index).setText(f"{path.name}\n{state}")
        checked = sum(preview is not None or index in self._errors
                      for index, preview in enumerate(self._previews))
        self.inspect_job.set_state(
            ("failed" if self._errors else "succeeded") if self._complete else "running",
            trf("Checked {done} of {total} files", done=checked, total=len(self.paths)),
            progress=checked / len(self.paths) if self.paths else 0)
        self.inspect_job.setVisible(not self._complete)
        can_skip = self._complete and bool(self._errors) and total > 0 and self.mode_combo.currentData()
        self.skip_failed.setVisible(can_skip)
        if not can_skip:
            with QSignalBlocker(self.skip_failed):
                self.skip_failed.setChecked(False)
        self.error_details.setVisible(bool(self._errors))
        self.error_details.setPlainText("\n".join(
            trf("{name}: {error}", name=self.paths[i].name, error=tr(message)) for i, message in self._errors.items()))
        if not self.paths:
            summary = tr("No files selected.")
        elif not self._complete:
            summary = tr("Checking files before import …")
        elif self._errors and not self.skip_failed.isChecked():
            if total and not self.mode_combo.currentData():
                summary = tr("Correct the listed files before importing a time series to keep every frame in order.")
            elif not total:
                summary = tr("No readable curves. Check the listed files and try again.")
            elif len(self._errors) == 1:
                summary = tr("1 file could not be checked. Nothing will be imported until you fix or skip it.")
            else:
                summary = trf("{count} files could not be checked. Nothing will be imported until you fix or skip them.",
                              count=len(self._errors))
        elif needs_unit and not self.q_unit_combo.currentData():
            summary = tr("Choose one q unit for all unmarked curves. Import different units separately.")
        elif self._errors:
            summary = trf("Files skipped: {skipped} · Curves to import: {count}", skipped=len(self._errors), count=total)
        else:
            summary = trf("Files: {files} · Curves to import: {count}", count=total, files=len(self.paths))
        self.summary_label.setText(summary)
        label = tr("Import 1 curve") if total == 1 else trf("Import {count} curves", count=total)
        if self._single_target(total):
            label = tr("Open in Single analysis")
        self.import_button.setText(label)
        self.import_button.setEnabled(total > 0 and self._confirmed())
        self._show_current()

    def _single_target(self, count):
        return (self.single_reader is not None and len(self.paths) == count == 1
                and self.mode_combo.currentData() and not self._errors)

    def _read_single(self, plan):
        """Keep the original page intact while the full table is read. Cancel discards the result."""
        self._reading = True
        reader = self.single_reader
        unit = "nm" if plan.q_unit in {"nm", "nm^-1"} else "angstrom"
        request = LoadCurveRequest(Path(plan.sources[0].token), unit, keep_missing_sigma=True)
        for field in (self.mode_combo, self.q_unit_combo, self.layout_combo, self.import_button):
            field.setEnabled(False)
        self.inspect_job.set_state("running", tr("Reading the full curve …"))
        self.inspect_job.show()

        def failed(message, _trace=""):
            if self._disposed:
                return
            self._reading = False
            self.mode_combo.setEnabled(True)
            self.refresh_language()
            self.error_details.setPlainText(read_error(message))
            self.error_details.show()

        def done(outcome):
            if self._disposed:
                return
            if outcome.error is not None:
                failed(outcome.error.message)
                return
            self.single_curve = outcome.value
            self.import_plan = plan
            self.dispose()
            QDialog.accept(self)

        self.tasks.submit(self._task_key, lambda: reader(request), on_done=done, on_error=failed)

    def accept(self):
        if self._disposed or self._reading or not self._confirmed():
            return
        known_errors = set(self._errors)
        sources = []
        for index in range(len(self.paths)):
            try:
                sources.extend(self._sources(index))
            except ValueError as exc:
                self._errors[index] = str(exc)
        if set(self._errors) != known_errors:
            with QSignalBlocker(self.skip_failed):
                self.skip_failed.setChecked(False)
            self.refresh_language()
            return
        if not sources:
            return
        unit = self.q_unit_combo.currentData() if self._needs_unit() else self._previous_unit
        plan = CurveImportPlan(tuple(sources), bool(self.mode_combo.currentData()), unit, self._needs_unit())
        if self._single_target(len(sources)):
            self._read_single(plan)
            return
        self.import_plan = plan
        self.dispose()
        super().accept()

    def reject(self):
        self.dispose()
        super().reject()

    def closeEvent(self, event):  # noqa: N802 - Qt API
        self.dispose()
        super().closeEvent(event)

    def dispose(self):
        if not self._disposed:
            self._disposed = True
            self._start_timer.stop()
            self._lifetime.cancel()


__all__ = ["CurveImportDialog", "CurveImportPlan"]

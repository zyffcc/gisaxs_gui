"""A cancellable detector scan. Only an explicit choice installs the limits."""
from __future__ import annotations

from pathlib import Path
from threading import Event

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from src.gimap.app.presentation.components import JobStatus, show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ...application.detector_range import Incomplete, scan_pixels
from .pixel_table import PixelTable


def _selection(model):
    spans = tuple((path, getattr(indices, "ranges", indices)) for path, indices in model.all_frames().spans)
    return spans, model.sum_count


def _scope(page):
    model, view = page.view_model, page.detector_view
    # Snapshot the selections and settings, without expanding a large NeXus sequence.
    return (*_selection(model), model.request_for(Path("."), summed=()),
            view.levels.context, view.log_check.isChecked(), repr(view.levels.state))


def _save_table(folder, scan, requests, cancelled):
    for index in range(1, 10001):
        if cancelled():
            return None
        name = "pixel_maxima.csv" if index == 1 else f"pixel_maxima_{index}.csv"
        path = folder / name
        try:
            stream = path.open("x", encoding="utf-8", newline="")
        except FileExistsError:
            continue
        try:
            with stream:
                complete = scan.write(stream, requests, cancelled)
            if complete:
                return path
        except Exception:
            path.unlink(missing_ok=True)
            raise
        path.unlink(missing_ok=True)
        return None
    raise FileExistsError(str(folder))


class RangeDialog(QDialog):
    def __init__(self, page, requests):
        super().__init__(page)
        self.page, self.requests, self.scope = page, requests, _scope(page)
        self.extrema = self.scan = None
        self.stale = self.saving = False
        self.cancelled = Event()
        self.setWindowTitle(tr("Pixel maxima and rates…").rstrip("…"))
        layout = QVBoxLayout(self)
        self.job = JobStatus(self)
        self.job.set_actions_visible(pause=False, cancel=False, details=False)
        layout.addWidget(self.job)
        self.details = QLabel(self)
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.details)
        self.table = PixelTable(self)
        layout.addWidget(self.table)
        self.legend = QLabel(tr("Input excludes gaps, file masks and missing values. Analysis uses your masks and "
                                "corrections. Hot pixels are flagged automatically (— if off). Each sum is one image."), self)
        self.legend.setWordWrap(True)
        self.legend.hide()
        layout.addWidget(self.legend)
        note = QLabel(tr("Scale and rates use analysis values. Applying the scale switches to a fixed "
                         "linear range. Check exposures before comparing frames."), self)
        note.setWordWrap(True)
        layout.addWidget(note)
        actions = QHBoxLayout()
        self.rescan_button = QPushButton(tr("Scan again"), self)
        self.rescan_button.setProperty("gimapRole", "primary")
        self.rescan_button.clicked.connect(self._rescan)
        self.rescan_button.hide()
        actions.addWidget(self.rescan_button)
        self.rate_button = QPushButton(tr("Show highest rate"), self)
        self.rate_button.clicked.connect(self._show_rate)
        self.rate_button.hide()
        actions.addWidget(self.rate_button)
        self.table_button = QPushButton(tr("Save pixel table…"), self)
        self.table_button.clicked.connect(self._save)
        self.table_button.hide()
        actions.addWidget(self.table_button)
        layout.addLayout(actions)
        self.saved = QLabel(self)
        self.saved.setTextFormat(Qt.PlainText)
        self.saved.setWordWrap(True)
        self.saved.hide()
        layout.addWidget(self.saved)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.apply_button = QPushButton(tr("Apply scale"), self)
        self.maximum_button = QPushButton(tr("Apply and show maximum"), self)
        self.maximum_button.setProperty("gimapRole", "primary")
        self.apply_button.clicked.connect(lambda: self._apply(False))
        self.maximum_button.clicked.connect(lambda: self._apply(True))
        for button in (self.apply_button, self.maximum_button):
            button.setEnabled(False)
            row.addWidget(button)
        self.cancel = QPushButton(tr("Cancel"), self)
        self.cancel.clicked.connect(self.reject)
        row.addWidget(self.cancel)
        self.setMinimumWidth(600)
        self.finished.connect(self._closed)

    def start(self):
        # A timer samples progress so fast readers never flood the Qt event queue.
        self.timer = QTimer(self)
        count = [0]
        self.timer.timeout.connect(lambda: self.job.set_state(
            "running", trf("Scanning {done} of {total}", done=count[0], total=len(self.requests)),
            progress=count[0] / len(self.requests)))
        self.timer.timeout.emit()
        self.timer.start(150)
        self.open()
        read = self.page.view_model.detector_for_scale
        requests, stopped = self.requests, self.cancelled.is_set
        self.page.tasks.submit("detector-range",
                               lambda: scan_pixels(requests, read, stopped, lambda n: count.__setitem__(0, n)),
                               on_done=self._done, on_error=lambda message, _: self._fail(message))

    def _closed(self, _result):
        self.timer.stop()
        self.cancelled.set()
        self.page.tasks.cancel("detector-range")
        self.page.range_dialog = None
        self.deleteLater()

    def _fail(self, text):
        self.timer.stop()
        self.extrema = self.scan = None
        self.table.model().replace()
        self.table.hide()
        self.legend.hide()
        self.table_button.hide()
        self.rate_button.hide()
        self.job.set_state("failed", tr("Scale unchanged"), progress=0)
        self.details.setText(text)
        self.apply_button.setEnabled(False)
        self.maximum_button.setEnabled(False)

    def _rescan(self):
        page = self.page
        self.reject()
        page._start_detector_range()

    def _current(self, *, rewritten=False):
        if not (rewritten or self.stale) and self.scope == _scope(self.page):
            return True
        self.stale = True
        old, new = len(self.requests), len(self.page.view_model.batch_requests())
        self._fail(trf("Scan out of date. Selection changed from {old} to {new} images.", old=old, new=new)
                   if old != new else tr("Scan out of date. The data or settings changed."))
        self.job.hide()
        self.apply_button.hide()
        self.maximum_button.hide()
        self.rescan_button.setVisible(new > 0 and self.page.detector_view.levels.context == "detector")
        self.rescan_button.setEnabled(not self.saving)
        if not self.saving:
            self.cancel.setText(tr("Close"))
        self.adjustSize()
        return False

    def _line(self, title, extreme):
        request = self.requests[extreme.number - 1]
        source = trf("{name} · Frame {n}", name=request.path.name, n=request.frame_index + 1)
        if request.summed_frames:
            source += trf(" · Sum of {n} frames", n=1 + len(request.summed_frames))
        elif self.page.view_model.known_frame_count(request.path) > 1:
            source += f"  (_frame{request.frame_index:04d})"
        row = self.scan.rows[extreme.number - 1]
        value = f"{extreme.value:.10g}"
        if extreme is self.scan.fastest:
            value += f"  ({row.maximum:.10g} / {row.exposure:.10g} s)"
        elif row.rate is not None:
            value += trf(" · Exposure {t} s", t=f"{row.exposure:.10g}")
        return f"{title}  {value}    ·    #{extreme.number}    {source}"

    def _done(self, result):
        self.timer.stop()
        if result is None or not self._current():
            return
        if isinstance(result, Incomplete):
            reason = result.reason or tr("No valid pixels")
            self._fail(trf("Cannot use image {n} · {reason}", n=result.number, reason=reason))
            return
        self.scan = result
        low, high = self.extrema = result.limits
        self.job.set_state("succeeded", trf("Scanned {n} images · First match shown", n=len(self.requests)), progress=1)
        lines = [self._line(tr("Analysis min"), low), self._line(tr("Analysis max"), high)]
        if result.fastest is not None:
            lines.append(self._line(tr("Highest per second"), result.fastest))
            if high.number != result.fastest.number:
                lines.append(tr("The highest pixel value and the highest rate are in different images."))
            self.rate_button.show()
        elif any(row.reason == "normalisation_active" for row in result.rows):
            lines.append(tr("Normalization is on. No additional division by exposure."))
        else:
            missing = next(i for i, row in enumerate(result.rows, 1) if row.rate is None)
            row = result.rows[missing - 1]
            if row.exposure_counts:
                count, frames = row.exposure_counts
                lines.append(trf("No rate ranking. Image #{n} comes from a source with {count} exposure values "
                                 "for {frames} frames. Check the original acquisition log.",
                                 n=missing, count=count, frames=frames))
                lines.append(tr("A frame period includes readout and cannot replace exposure."))
            elif row.reason == "exposure_unit_missing":
                lines.append(trf("No rate ranking. Image #{n} has no exposure unit. Check the acquisition log.",
                                 n=missing))
            else:
                lines.append(trf("No rate ranking. Check exposure and its unit in image #{n}.", n=missing))
        if self.page.view_model.watch.active:
            lines.append(tr("This scan excludes later arrivals. Scan again after acquisition ends."))
        if self.page.detector_view.log_check.isChecked() and any(r.maximum <= 0 for r in result.rows):
            lines.append(tr("Some images have no positive analysis values. Turn off Log to see them."))
        self.table.display(result.rows, self.requests)
        self.legend.show()
        lines.append(tr("The CSV includes source files, frame numbers, exposures and settings."))
        self.details.setText("\n".join(lines))
        self.table_button.show()
        self.cancel.setText(tr("Close"))
        if high.value == low.value:
            self.details.setText(self.details.text() + "\n" + tr("All valid pixels have the same value. Scale unchanged."))
        else:
            self.apply_button.setEnabled(True)
            self.maximum_button.setEnabled(True)
        area = self.screen().availableGeometry()
        width = min(960, max(600, area.width() - 24))
        self.layout().activate()
        height = self.layout().totalHeightForWidth(width)
        self.resize(width, min(height, area.height() - 42))
        self.move(area.center() - self.rect().center())

    def _show_rate(self):
        if not self.scan or not self.scan.fastest or not self._current():
            return
        request = self.requests[self.scan.fastest.number - 1]
        self.accept()
        self.page.show_frame(self.page.view_model.state.files.index(request.path), request.frame_index)

    def _save(self):
        if not self.scan or not self._current():
            return
        folder = self.page.view_model.last_export_folder() or self.requests[0].path.parent
        target = QFileDialog.getExistingDirectory(self, tr("Save pixel table…"), str(folder))
        if not target or self.cancelled.is_set() or not self._current():
            return
        scan, requests, cancelled = self.scan, self.requests, self.cancelled.is_set
        for button in (self.table_button, self.rate_button, self.apply_button, self.maximum_button):
            button.setEnabled(False)
        self.saving = True
        self.cancel.setText(tr("Cancel"))
        self.saved.setText(tr("Saving pixel table…"))
        self.saved.show()
        self.page.tasks.submit("detector-range", lambda: _save_table(Path(target), scan, requests, cancelled),
                               on_done=self._written, on_error=lambda message, _: self._written(None, message))

    def _written(self, path, message=""):
        if self.cancelled.is_set():
            return
        self.cancel.setText(tr("Close"))
        self.saving = False
        self.rescan_button.setEnabled(True)
        if self._current():
            self.table_button.setEnabled(True)
            self.rate_button.setEnabled(True)
            for button in (self.apply_button, self.maximum_button):
                button.setEnabled(self.extrema[0].value != self.extrema[1].value)
        if path is None:
            self.saved.setText(trf("Export failed: {error}", error=message))
            return
        self.page.view_model.remember_export_folder(path.parent)
        text = trf("Saved snapshot of {n} images · {name}", n=len(self.requests), name=str(path))
        self.saved.setText(text)
        self.page.notify_written(text, path.parent)
        self.adjustSize()

    def _apply(self, jump):
        if not self.extrema or not self._current():
            return
        low, high = self.extrema
        request = self.requests[high.number - 1]
        page = self.page
        page.detector_view.log_check.setChecked(False)
        page.detector_view.levels.fix(low.value, high.value)
        page._scanned_frames = self.scope[:2]
        self.accept()
        if jump:
            page.show_frame(page.view_model.state.files.index(request.path), request.frame_index)


class DetectorRangeMixin:
    range_dialog = None
    _scanned_frames = None

    def _connect_detector_range(self):
        menu = self.detector_view.levels.button.menu()
        self.range_action = menu.addAction("Find min and max across frames…")
        self.range_action.triggered.connect(self._start_detector_range)
        self.pixel_maxima_button.clicked.connect(self.show_pixel_maxima)
        self._connect_sum_tools()
        self._connect_position_centre()
        menu.aboutToShow.connect(self._offer_detector_range)
        self.filesCleared.connect(self._forget_range)
        self.detector_view.levels.lockChanged.connect(self._forget_range)
        self.frame_listing_model.rowsInserted.connect(self._check_range)
        self.frame_listing_model.modelReset.connect(self._check_range)
        self.analysisShown.connect(self._check_range)

    def _forget_range(self, context="detector"):
        if context == "detector":
            self._scanned_frames = None

    def _check_range(self, *_, rewritten=()):
        dialog = self.range_dialog
        if dialog is not None:
            changed = bool(rewritten) and any(path in rewritten for path, _ in dialog.scope[0])
            if changed or dialog.stale or dialog.scan is not None:
                dialog._current(rewritten=changed)
        if self._scanned_frames is None:
            return
        model = self.view_model
        if self._scanned_frames != _selection(model):
            self._forget_range()
            self._scale_sources.pop("detector", None)
            if not self.detector_view.levels.state_for("detector").auto:
                show_toast(self.window(), tr("Frame selection or sum changed. Scan again to update the fixed limits."),
                           level="warning")

    def _offer_detector_range(self):
        self.range_action.setText(tr("Find min and max across frames…"))
        self.range_action.setVisible(self.detector_view.levels.context == "detector"
                                     and self.view_model.imported_frame_count() > 1)

    def _start_detector_range(self):
        if self.detector_view.levels.context != "detector" or self.range_dialog is not None:
            return
        requests = self.view_model.batch_requests()
        if requests:
            self.range_dialog = RangeDialog(self, requests)
            self.range_dialog.start()

    def _cancel_detector_range(self):
        if self.range_dialog is not None:
            self.range_dialog.reject()

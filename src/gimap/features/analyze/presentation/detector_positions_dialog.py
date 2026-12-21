"""Combine Detector Positions: add the frames taken with the detector moved, find or type their shifts, read what
their overlap with the frame on screen says, then write the combined frame and open it."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QListWidgetItem

from src.gimap.app.presentation.i18n import apply_to, current_language, language_changed, tr, trf
from src.gimap.app.presentation.task_runner import TaskRunner
from src.gimap.app.presentation.theme import set_role

from ..application.detector_positions import (
    PositionChoice, check_position, combine_positions, combined_twice, coverage, find_position, read_position,
    same_detector,
)
from .texts import message_text
from .views.analyze_page_view import FILE_FILTER
from .views.detector_positions_view import DetectorPositionsView

REFERENCE = "Frame on screen: {name} · {exposure}"
NO_EXPOSURE = "no exposure time in the header"
PIXEL = "1 px = {mm} mm. Typed shifts are checked against the overlap."
FOUND = "Found from the overlap: Δrow {rows}, Δcol {cols} px (match {score})."
TYPED = "Typed."
READING = "Reading the frames and finding their shifts …"
CHECKING = "Comparing the overlap …"
WRITING = "Combining and checking the written frame …"
ADD_FIRST = "Add the frames taken with the detector moved (Add Frames…)."
READY = "Ready: Combine and Open… writes the combined frame in a folder you choose and opens it."
READY_CHECK = ("Ready, with points to check under {names}: Combine and Open… writes the combined frame in a folder you "
               "choose and opens it.")
BLOCKED = "Not ready: see the lines under {name}."
LISTED = "Listed already: {names}."
COUNTING = "Counting the pixels no frame covers …"
SELECTED = "Shift and overlap of {name}"
UNSELECTED = "Shift of the selected frame"
COLOURS = {"ok": "", "warn": "warning", "stop": "danger"}


class DetectorPositionsDialog(QDialog, DetectorPositionsView):
    """``reference``: the frame on screen (``application.reference_position``); ``opened(path)`` is called with the
    written frame; ``folder``: where the folder dialog starts.

    Each frame's check belongs to the shift and scaling it was made for: an edit clears it (Combine waits) and a
    check that comes back for an older edit is dropped (``version``)."""

    def __init__(self, reference, *, monitor="", dq_per_px=None, folder="", opened=None, software="", parent=None):
        super().__init__(parent)
        self.reference = reference
        self.monitor = monitor
        self.dq_per_px = dq_per_px
        self.folder = str(folder or reference.path.parent)
        self.opened = opened
        self.software = software
        self.entries: list[dict] = []
        self.left_out: list[tuple] = []
        """``(path, why)`` of each frame checked and removed: the combination's record names them."""
        self.written = None
        self._counting = None
        self._coverage = None
        """``(key, Coverage)`` of the frames and gap guard it was counted for (``_coverage_key``)."""
        self._busy = ""
        self._notice = ""
        self.tasks = TaskRunner(QApplication.instance(), max_threads=1)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._recheck)
        self.setup_positions_view()
        self.guard_box.setValue(int(reference.guard_px))
        self._wire()
        self.refresh_language()

    def _wire(self):
        self.add_button.clicked.connect(self._add)
        self.remove_button.clicked.connect(self._remove)
        self.find_button.clicked.connect(self._find)
        self.frames_list.currentRowChanged.connect(lambda _row: self._show_selected())
        self.rows_box.valueChanged.connect(self._typed)
        self.cols_box.valueChanged.connect(self._typed)
        self.scale_check.toggled.connect(self._scale_toggled)
        self.guard_box.valueChanged.connect(self._guard_changed)
        self.buttons.rejected.connect(self.reject)
        self.combine_button.clicked.connect(self._combine)
        self.finished.connect(self._finished)
        language_changed().connect(self.refresh_language)

    def _finished(self, *_) -> None:
        self._timer.stop()
        self.tasks.shutdown(2000)
        try:
            language_changed().disconnect(self.refresh_language)
        except (TypeError, RuntimeError):
            pass

    # -- state ---------------------------------------------------------------------------------------------------

    def _selected(self):
        row = self.frames_list.currentRow()
        return self.entries[row] if 0 <= row < len(self.entries) else None

    def _set_busy(self, text: str = "") -> None:
        self._busy = text
        self._render()

    def _render(self) -> None:
        busy = bool(self._busy)
        entry = self._selected()
        self.shift_group.setEnabled(entry is not None and not busy)
        self.remove_button.setEnabled(entry is not None and not busy)
        self.add_button.setEnabled(not busy)
        waiting = any(item["check"] is None and not item["error"] for item in self.entries)
        blocked = next((item for item in self.entries if item["error"] or (
            item["check"] is not None and item["check"].blocked)), None)
        twice = combined_twice([(self.reference.path.name, self.reference.metadata),
                                *((item["frame"].path.name, item["frame"].metadata) for item in self.entries)])
        self.combine_button.setEnabled(bool(self.entries) and blocked is None and twice is None and not waiting
                                       and not busy)
        if busy:
            text, role = tr(self._busy), ""
        elif self._notice:
            text, role = self._notice, "warning"
        elif not self.entries:
            text, role = tr(ADD_FIRST), ""
        elif blocked is not None:
            text, role = trf(BLOCKED, name=blocked["frame"].name), "warning"
        elif twice is not None:  # (two added frames that hold the same one)
            text, role = trf(twice[0], **twice[1]), "warning"
        elif waiting:
            text, role = tr(CHECKING), ""
        elif any(_mark(item) == "!" for item in self.entries):
            names = ", ".join(item["frame"].name for item in self.entries if _mark(item) == "!")
            text, role = trf(READY_CHECK, names=names), ""
        else:
            text, role = tr(READY), ""
        self.status_label.setText(text)
        set_role(self.status_label, role)
        for index, item in enumerate(self.entries):
            frame = item["frame"]
            exposure = f"t = {frame.exposure_s:g} s" if frame.exposure_s else "t = ?"  # a unit and a file name
            self.frames_list.item(index).setText("  ".join((_mark(item), frame.name, "·", exposure)))
        self._show_coverage()
        self._fit_text()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._fit_text)

    def _fit_text(self) -> None:
        """Each wrapped line as tall as its text at the width it has, the dialog taller when they need it (within
        the screen): Qt does not grow a dialog for a label whose height depends on its width, and cut the lines.
        Measured once shown (``showEvent``): before, a label has no width of its own yet."""
        if not self.isVisible():
            return
        for label in (self.check_label, self.coverage_label, self.status_label):
            width = label.width() if label.width() > 50 else max(label.sizeHint().width(), 300)
            label.setMinimumHeight(0)  # (a label's height for a width counts its minimum height)
            label.setMinimumHeight(max(0, label.heightForWidth(width)) if label.text() else 0)
        layout = self.layout()
        layout.activate()
        needed = max(layout.minimumSize().height(),
                     layout.totalHeightForWidth(self.width()) if layout.hasHeightForWidth() else 0)
        screen = self.screen().availableGeometry().height() if self.screen() is not None else needed
        if self.height() < min(needed, int(0.9 * screen)):
            self.resize(self.width(), min(needed, int(0.9 * screen)))

    def _coverage_key(self):
        placed = tuple((id(item["frame"]), item["check"].rows, item["check"].cols) for item in self.entries
                       if item["check"] is not None and not item["check"].blocked and not item["error"])
        return (self.guard_box.value(), placed) if placed else None

    def _show_coverage(self) -> None:
        """How many pixels no frame covers with the frames ready and the gap guard chosen (counted in the
        background; a count for other frames or another guard is dropped)."""
        key = self._coverage_key()
        if key is None:
            self.coverage_label.setText("")
            set_role(self.coverage_label, "")
            return
        if self._coverage is not None and self._coverage[0] == key:
            template, values = self._coverage[1].line()
            self.coverage_label.setText(trf(template, **values))
            set_role(self.coverage_label, "warning" if self._coverage[1].suggested is not None else "")
            return
        self.coverage_label.setText(tr(COUNTING))
        set_role(self.coverage_label, "")
        if self._counting == key:
            return
        self._counting = key
        guard = key[0]
        reference = self.reference
        placed = [(item["frame"], item["check"].rows, item["check"].cols) for item in self.entries
                  if item["check"] is not None and not item["check"].blocked and not item["error"]]

        def done(result):
            self._coverage, self._counting = (key, result), None
            self._show_coverage()
            self._fit_text()

        self.tasks.submit("positions-coverage", lambda: coverage(reference, placed, guard), on_done=done,
                          on_error=lambda _message, _detail: self._coverage_failed())

    def _coverage_failed(self) -> None:
        self._counting = None
        self.coverage_label.setText("")

    def _show_selected(self) -> None:
        entry = self._selected()
        for box in (self.rows_box, self.cols_box):
            box.blockSignals(True)
        self.scale_check.blockSignals(True)
        try:
            self.rows_box.setValue(entry["rows"] if entry else 0.0)
            self.cols_box.setValue(entry["cols"] if entry else 0.0)
            self.scale_check.setChecked(bool(entry and entry["scale"]))
        finally:
            for box in (self.rows_box, self.cols_box):
                box.blockSignals(False)
            self.scale_check.blockSignals(False)
        self.shift_group.setTitle(trf(SELECTED, name=entry["frame"].name) if entry else tr(UNSELECTED))
        lines = []
        if entry is not None:
            found = entry["found"]
            if entry["how"] == "found" and found is not None:
                lines.append(("ok", trf(FOUND, rows=f"{found.rows:.2f}", cols=f"{found.cols:.2f}",
                                        score=f"{found.score:.2f}")))
            elif entry["how"] == "typed":
                lines.append(("ok", tr(TYPED)))
            if entry["error"]:
                lines.append(("stop", message_text(entry["error"])))
            for template, values, level in (entry["check"].lines if entry["check"] is not None else ()):
                lines.append((level, trf(template, **values) if values else tr(template)))
        worst = "stop" if any(level == "stop" for level, _ in lines) else (
            "warn" if any(level == "warn" for level, _ in lines) else "ok")
        self.check_label.setText("\n".join(text for _level, text in lines))
        set_role(self.check_label, COLOURS[worst])
        self._render()

    @staticmethod
    def _entry(frame) -> dict:
        return {"frame": frame, "rows": 0.0, "cols": 0.0, "how": "typed", "found": None, "scale": False,
                "check": None, "error": "", "version": 0}

    # -- actions -------------------------------------------------------------------------------------------------

    def _add(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Frames at other detector positions"), self.folder,
                                                FILE_FILTER)
        if not paths:
            return
        self._notice = ""
        listed = {item["frame"].path.resolve() for item in self.entries}
        repeated = [Path(path).name for path in paths if Path(path).resolve() in listed]
        paths = [path for path in paths if Path(path).resolve() not in listed]
        if repeated:
            self._notice = trf(LISTED, names=", ".join(repeated))
        if not paths:
            self._render()
            return
        reference, monitor, dq = self.reference, self.monitor, self.dq_per_px

        def work():
            found_entries = []
            for path in paths:
                entry = self._entry(None)
                try:
                    frame = read_position(path, guard_px=reference.guard_px)
                    same_detector(reference, frame)
                    entry["frame"] = frame
                    found = find_position(reference, frame)
                    entry.update(rows=found.rows, cols=found.cols, how="found", found=found)
                    entry["check"] = check_position(reference, frame, found.rows, found.cols, monitor=monitor,
                                                    found=found, dq_per_px=dq)
                except (OSError, ValueError) as exc:
                    entry["error"] = str(exc)
                    if entry["frame"] is None:
                        entry["frame"] = _Unread(Path(path))
                found_entries.append(entry)
            return found_entries

        self._set_busy(READING)
        self.tasks.submit("positions-add", work, on_done=self._added,
                          on_error=lambda message, _detail: self._failed(message))

    def _added(self, entries) -> None:
        self._busy = ""
        unread, guard, stale = [], self.guard_box.value(), False
        for entry in entries:
            if isinstance(entry["frame"], _Unread):
                unread.append(f"{entry['frame'].name}: {message_text(entry['error'])}")
                continue
            if entry["frame"].guard_px != guard:  # (the guard was changed while the frame was read and checked)
                entry["frame"] = entry["frame"].with_guard(guard)
                entry.update(check=None, error="")
                stale = True
            self.entries.append(entry)
            self.frames_list.addItem(QListWidgetItem(entry["frame"].name))
        if unread:
            self._notice = "\n".join(filter(None, [self._notice] + unread))
        if self.entries:
            self.frames_list.setCurrentRow(len(self.entries) - 1)
        self._show_selected()
        if stale:
            self._timer.start()

    def _failed(self, message: str) -> None:
        self._busy = ""
        self._notice = message_text(message)
        self._render()

    def _remove(self) -> None:
        row = self.frames_list.currentRow()
        if 0 <= row < len(self.entries):
            entry = self.entries.pop(row)
            self.frames_list.takeItem(row)
            why = _checked_lines(entry)
            if why:
                self.left_out = [item for item in self.left_out if item[0] != entry["frame"].path]
                self.left_out.append((entry["frame"].path, why))
        self._notice = ""
        self._show_selected()

    def _edited(self, entry, **changes) -> None:
        """A new shift or scaling: the check made for the old one no longer holds."""
        entry.update(check=None, error="", version=entry["version"] + 1, **changes)
        self._notice = ""
        self._render()
        self._timer.start()

    def _find(self) -> None:
        entry = self._selected()
        if entry is None:
            return
        self._edited(entry)
        self._timer.stop()
        reference, monitor, dq, scale, version = (self.reference, self.monitor, self.dq_per_px, entry["scale"],
                                                  entry["version"])

        def work():
            found = find_position(reference, entry["frame"])
            check = check_position(reference, entry["frame"], found.rows, found.cols, monitor=monitor, found=found,
                                   scale_to_overlap=scale, dq_per_px=dq)
            return found, check

        def done(result):
            self._busy = ""
            if entry["version"] == version:
                found, check = result
                entry.update(rows=found.rows, cols=found.cols, how="found", found=found, check=check, error="")
            self._show_selected()
            self._recheck()

        self._set_busy(READING)
        self.tasks.submit("positions-find", work, on_done=done,
                          on_error=lambda message, _detail: self._check_failed(entry, version, message))

    def _guard_changed(self, guard: int) -> None:
        """Another gap guard of the frames: the overlap of every frame is checked again with it (its pixels near the
        gaps come in or go out), and the combination and its record use it."""
        self.reference = self.reference.with_guard(guard)
        for entry in self.entries:
            entry["frame"] = entry["frame"].with_guard(guard)
            entry.update(check=None, error="", version=entry["version"] + 1)
        self._notice = ""
        self._render()
        if self.entries:
            self._timer.start()

    def _typed(self, _value) -> None:
        entry = self._selected()
        if entry is not None:
            self._edited(entry, rows=self.rows_box.value(), cols=self.cols_box.value(), how="typed")

    def _scale_toggled(self, checked: bool) -> None:
        entry = self._selected()
        if entry is not None:
            self._edited(entry, scale=bool(checked))

    def _recheck(self) -> None:
        """Check the next frame whose check an edit cleared (one at a time; the rest follow)."""
        if self._busy:
            return
        entry = next((item for item in self.entries if item["check"] is None and not item["error"]), None)
        if entry is None:
            self._render()
            return
        reference, monitor, dq = self.reference, self.monitor, self.dq_per_px
        rows, cols, how, found, scale, version = (entry["rows"], entry["cols"], entry["how"], entry["found"],
                                                  entry["scale"], entry["version"])

        def work():
            return check_position(reference, entry["frame"], rows, cols, monitor=monitor, found=found,
                                  typed=how == "typed", scale_to_overlap=scale, dq_per_px=dq)

        def done(check):
            self._busy = ""
            if entry["version"] == version:
                entry.update(check=check, error="")
            self._show_selected()
            self._recheck()

        self._set_busy(CHECKING)
        self.tasks.submit("positions-check", work, on_done=done,
                          on_error=lambda message, _detail: self._check_failed(entry, version, message))

    def _check_failed(self, entry, version, message) -> None:
        self._busy = ""
        if entry["version"] == version:
            entry.update(check=None, error=message)
        self._show_selected()
        self._recheck()

    def _combine(self) -> None:
        if not self.entries or self._busy or not self.combine_button.isEnabled():
            return
        folder = QFileDialog.getExistingDirectory(self, tr("Save the combined frame in"), self.folder)
        if not folder:
            return
        choices = [PositionChoice(item["frame"], item["rows"], item["cols"], item["how"], item["check"],
                                  item["found"]) for item in self.entries]
        reference, monitor, software, guard = self.reference, self.monitor, self.software, self.guard_box.value()
        listed = {item["frame"].path for item in self.entries}
        left_out = [(path, why) for path, why in self.left_out if path not in listed]
        self._set_busy(WRITING)
        self.tasks.submit("positions-write",
                          lambda: combine_positions(reference, choices, folder, monitor=monitor, software=software,
                                                    guard_px=guard, left_out=left_out),
                          on_done=self._written, on_error=lambda message, _detail: self._failed(message))

    def _written(self, path) -> None:
        self._busy = ""
        self.written = Path(path)
        if self.opened is not None:
            self.opened(self.written)
        self.accept()

    def refresh_language(self) -> None:
        apply_to(self, current_language())
        exposure = (f"t = {self.reference.exposure_s:g} s" if self.reference.exposure_s  # (a unit: not translated)
                    else tr(NO_EXPOSURE))
        self.reference_label.setText(trf(REFERENCE, name=self.reference.name, exposure=exposure))
        pixel = self.reference.metadata.get("pixel_size_x_m")
        self.pixel_label.setText(trf(PIXEL, mm=f"{1000 * float(pixel):.4g}") if pixel else "")
        self._show_selected()


def _mark(item) -> str:
    """✓ ready, ! ready with points to check, ✗ not combined as it is, … being checked."""
    if item["error"] or (item["check"] is not None and item["check"].blocked):
        return "✗"
    if item["check"] is None:
        return "…"
    return "!" if any(level == "warn" for _template, _values, level in item["check"].lines) else "✓"


def _checked_lines(entry) -> str:
    """What the check of a frame said, in English (the combination's record): ``""`` before it was checked."""
    if entry["error"]:
        return str(entry["error"])
    if entry["check"] is None:
        return ""
    lines = entry["check"].lines
    return " ".join(template.format(**values) if values else template for template, values, _level in lines)


class _Unread:
    """A file that could not be read (said in the status line, not listed)."""

    def __init__(self, path: Path):
        self.path = path
        self.name = path.name


__all__ = ["DetectorPositionsDialog"]


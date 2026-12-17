"""Inspect the measured reference and the boundary with the sample, without reopening detector files."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QTextOption
from PyQt5.QtWidgets import QDialogButtonBox, QPlainTextEdit, QTableWidgetItem

from src.gimap.app.presentation.i18n import current_language, tr, trf

from .views.spray_page_view import ImageFramesDialog


def _utc(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "–"
    try:
        return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f").rstrip("0").rstrip(".")
    except (OSError, OverflowError, ValueError):
        return "–"


def _delta(frame, pulse):
    if frame is None or frame.time is None or pulse is None or not math.isfinite(frame.time):
        return "–"
    return f"{frame.time - pulse:+.6f}".rstrip("0").rstrip(".")


def _values(role, path, frame, pulse):
    name = Path(path).name
    if frame is None:
        return [role, name] + ["–"] * 7
    source = {"file_time": tr("File time"), "timestamp": tr("Header time")}.get(frame.end_time_source, "–")
    angle_source = frame.alpha_source
    if angle_source.startswith("side file "):
        name_and_field = angle_source[len("side file "):]
        side, _, field = name_and_field.rpartition(": ")
        angle_source = tr("Side file") + " · " + (f"{field} · {side}" if side and field else name_and_field)
    elif angle_source in ("frame header", "instrument profile"):
        angle_source = tr(angle_source)
    return [role, name, f"{frame.alpha_deg:.6g}", _delta(frame, pulse),
            tr("1 (assumed)") if frame.exposure_assumed else f"{frame.seconds:.7g}",
            _utc(frame.time), source, angle_source or "–", frame.sha256 or "–"]


class BareFramesDialog(ImageFramesDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.resize(900, 520)
        self.details = QPlainTextEdit(self)
        self.details.setReadOnly(True)
        self.details.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.details.setFixedHeight(4 * self.details.fontMetrics().lineSpacing() + 16)
        self.layout().insertWidget(2, self.details)
        self.table.currentCellChanged.connect(self._details)
        self.save = self.buttons.addButton("", QDialogButtonBox.ActionRole)
        self._key = None

    def _details(self):
        row = self.table.currentRow()
        if row < 0:
            return
        sources = [self.table.horizontalHeaderItem(col).text() + " · " + self.table.item(row, col).text()
                   for col in (6, 7)]
        self.details.setPlainText(self.table.item(row, 1).text() + "\n" + "    ".join(sources))

    def update_run(self, run, can_save):
        """Refresh only when the boundary, availability or language changes. Keep live selections intact."""
        self.save.setEnabled(can_save)
        self.save.setText(tr("Save a Copy of This Record…") if can_save else tr("Save after processing"))
        count = run.bare_frame_count
        first = run.files[count] if count < len(run.files) else None
        sample = run.results[0].facts if run.results else None
        if sample is not None and sample.path != first:
            sample = None
        problem = run.overview.pulse_timing(len(run.files))
        start = run.pulses.times[0] if run.pulses.times else None
        key = current_language(), first, sample, problem, start
        if self._key == key:
            return
        self._key = key
        pulse = start if not problem and _utc(start) != "–" else None
        self.setWindowTitle(tr("Bare substrate and first sample"))
        used = {f.path: f for angle in run.bare.angles() for f in run.bare.frames_at(angle)}
        source = tr("Manual") if run.settings.bare_frames else tr("Spray log")
        summary = trf("Reference selection · {source} · used {used} of {count} initial frames",
                      source=source, used=len(used), count=count)
        if pulse is not None:
            summary += " · " + trf("First pulse {time} UTC", time=_utc(pulse))
        else:
            summary += " · " + (tr("Check timing") if start is not None else tr("No spray log"))
        # At most 80 reference images are retained. Also show the boundary even when its files failed.
        rows = [_values(tr("Reference frame") if path in used else tr("Not used"), path, used.get(path), pulse)
                for i, path in enumerate(run.files[:count]) if path in used or i == count - 1]
        if first:
            rows.append(_values(tr("First sample"), first, sample, pulse))
        if pulse is not None and count and first:
            summary += "\n" + trf("Last selected end {last} s · first sample end {first} s relative to the first pulse",
                                    last=rows[-2][3], first=rows[-1][3])
        self.summary.setText(summary)
        note = tr("Times refer to exposure ends. A positive offset does not establish when the exposure began.")
        if len(used) < count:
            note += " " + tr("Only retained references and the boundary are listed.")
        if first and sample is None:
            note += " " + tr("No result yet for the first sample file. It may have been skipped.")
        if run.overview.ambiguous_pulse and count and not run.settings.bare_frames:
            note += " " + tr("Frames whose end is known only to the whole second of the first pulse are not used "
                             "as bare substrate.")
        note += " " + tr("Select a row for the full file name and sources. Select cells to copy.")
        self.note.setText(note)
        table = self.table
        columns = ["Frame role", "Exposure file", "αi (°)", "End − first pulse (s)", "Exposure (s)",
                   "End time (UTC)", "Time source", "Angle source", "SHA-256"]
        table.setColumnCount(len(columns))
        table.setHorizontalHeaderLabels([tr(label) for label in columns])
        table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                table.setItem(row, column, item)
        table.setTextElideMode(Qt.ElideMiddle)
        table.resizeColumnsToContents()
        for column, limit in ((1, 260), (7, 230), (8, 170)):
            table.setColumnWidth(column, min(limit, table.columnWidth(column)))
        if table.currentRow() < 0 and rows:
            table.setCurrentCell(len(rows) - 1, 1)
        self._details()

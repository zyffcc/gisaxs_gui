"""A quantity logged during the run — a stage temperature, a potential — as the frame axis of the Series tab.

The log is a CSV table chosen in the options under the plots (``application/series_quantity.py``). Its columns of
numbers join **Frame axis** as choices. A quantity that only rises (or only falls) — a temperature ramp — is the axis
of the map and of the plot under it; one that goes back and forth — heating, then cooling — cannot be the axis of a
map whose rows are frames in time order: the map keeps its time (or frame) axis, and the plot under it is drawn
against the quantity, its arrows showing the direction of the run. A frame without a value (outside the log, in a gap
of it) has no point in the plot and no tick on the map. A log that grows while the run goes on is read again
whenever the map is drawn.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import QPointF, QSignalBlocker, QTimer
from PyQt5.QtWidgets import QFileDialog, QInputDialog

from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ...application.series_monitor import axis_column
from ...application.series_quantity import (
    FRAME, TIME_STEP_NAME, RowQuantity, SeveralScans, is_scan_file, read_quantity_log, row_quantity, scan_file_beside,
    time_step_log,
)
from ..texts import message_text
from .series_events import _stamp

LOG_PREFIX = "log:"
"""The data of a quantity's item of the frame-axis combo: ``log:<column>``."""
LOG_FILTER = "Logs (*.csv *.txt *.dat *.fio *.spec)"
SCAN_CHOICE = "Scan of {name}"
SCAN_ITEM = "#S {number} · {command} · {points} points"
SCAN_QUESTION = "Which scan is this run? ({frames} frames listed)"
LOG_NONE = "No log file"
LOG_BESIDE = 'No log file. {name} lies beside the frames: <a href="use">use it as the run\'s log</a>'
SCAN_TAKEN = ("{name} is the run's log: its columns can be the Frame axis and, once the map is built, the monitor "
              "every frame is divided by (Series ▸ Options ▸ Divide frames by).")
SCAN_SEVERAL = ("{n} scan files were opened: they are not frames. Choose the run's one in Series ▸ Options ▸ Log "
                "File….")
LOG_READ = "{name}: {names}. Choose one under Frame axis."
LOG_MATCHED = "{column} from {name}: {n} of {total} frames"
LOG_WHY = "{matched} ({reasons})"
LOG_BEFORE = "{n} before the log"
LOG_AFTER = "{n} after the log"
LOG_GAP = "{n} in a gap of the log"
LOG_UNTIMED = "{n} without a time"
LOG_OUTSIDE = ("None of the frames lies within the times of {name}: check the clock offset below, and that the log "
               "and the frames use the same clock and time zone.")
LOG_NO_TIME = "{column} from {name}: no frame has a value, as {why}."
LOG_BACK_AND_FORTH = ("{column} goes up and down: the map keeps its rows in the order measured; the plot under it is "
                      "drawn against {column}, the arrows showing the direction of the run.")
LOG_FAILED = "Could not read the log: {error}"
STEP_TITLE = "Time Step"
STEP_ASK = ("Seconds from one frame to the next (frames taken at a constant interval). Frame n of the list is at "
            "(n − 1) × this step; the axis is in minutes when the run lasts 10 min or more.")
STEP_EXPOSURE = "The frames state an exposure of {exposure} s: the step is that or longer (read-out, pauses)."
STEP_NONE = "No time step was entered: the frame axis is unchanged."
LONG_RUN_S = 600.0
"""A run of a time step this long or longer is drawn in minutes (both columns are offered)."""
ARROWS = 6
"""About this many arrows along a trace drawn against a quantity that goes back and forth."""



def _one_exposure(series) -> float:
    """The exposure time (s) all the map's frames state, or 0 (none, or not one)."""
    exposures = {fact.exposure_s for fact in getattr(series, "facts", ())}
    exposure = next(iter(exposures)) if len(exposures) == 1 else None
    try:
        exposure = float(exposure)
    except (TypeError, ValueError):
        return 0.0
    return exposure if math.isfinite(exposure) and exposure > 0 else 0.0  # (no −1 or NaN as an exposure)


def _period_files(series) -> tuple[int, int]:
    """``(files that state a frame period, all files)`` of the map's frames."""
    periods: dict = {}
    for fact in getattr(series, "facts", ()):
        period = getattr(fact, "frame_period_s", None)
        try:
            stated = period is not None and math.isfinite(float(period)) and float(period) > 0
        except (TypeError, ValueError):
            stated = False
        periods[fact.source] = periods.get(fact.source, False) or stated
    return sum(periods.values()), len(periods)


class SeriesLogMixin:
    """Needs ``series_log_button``, ``series_log_clear_button``, ``series_log_label``, ``series_log_offset_row``,
    ``series_log_offset_spin``, ``series_axis_combo``, ``series_trace_plot``, ``_series_map``, ``_last_folder``,
    ``_status`` and ``_series_axis_chosen``."""

    def _connect_series_log(self) -> None:
        self._series_log = None
        self._series_log_path: Optional[Path] = None
        self._series_log_stamp = None
        self._series_log_kept: tuple = (None, None)
        """``(key, RowQuantity)`` of the last map and quantity matched (asked for at every drawing)."""
        self._series_time_step: Optional[float] = None
        """Seconds per frame of a run taken at a constant interval (``use_series_time_step``), else ``None``."""
        self._series_arrows: list = []
        self.series_log_button.clicked.connect(self.choose_series_log)
        self.series_step_button.clicked.connect(self.choose_series_time_step)
        self.series_log_label.linkActivated.connect(lambda _link: self._series_use_scan_beside())
        self._series_beside_kept: tuple = (None, None)
        self.series_log_clear_button.clicked.connect(self.clear_series_log)
        self.series_log_offset_spin.valueChanged.connect(lambda _value: self._series_log_changed())
        self.series_trace_plot.plot.getViewBox().sigRangeChanged.connect(lambda *_args: self._series_turn_arrows())
        self._series_say_log()

    def choose_series_log(self) -> None:
        """Opens in the frames' folder (a scan file beside them chosen), where a beamline writes the run's log."""
        files = self.view_model.state.files
        beside = self._series_scan_beside()
        start = str(beside) if beside is not None else str(Path(str(files[0])).parent) if files else self._last_folder
        path, _ = QFileDialog.getOpenFileName(self, tr("Logged Quantity of the Run"), start, tr(LOG_FILTER))
        if path:
            self.load_series_log(Path(path))

    def choose_series_time_step(self) -> None:
        """No step is offered before one is entered (a guess would give every rate wrong); the frames' exposure time,
        when they state one, is named as the least step."""
        exposure = _one_exposure(getattr(self, "_series_map", None))
        ask = tr(STEP_ASK) + ("\n" + trf(STEP_EXPOSURE, exposure=f"{exposure:g}") if exposure else "")
        seconds, accepted = QInputDialog.getDouble(self, tr(STEP_TITLE), ask, self._series_time_step or 0.0, 0.0,
                                                   1.0e6, 3)
        if accepted and seconds <= 0:
            self._status(tr(STEP_NONE), "warning")
        elif accepted:
            self.use_series_time_step(seconds)

    def use_series_time_step(self, seconds: float) -> bool:
        """Frames taken at a constant interval: frame n of the list at ``(n − 1) × seconds``, in seconds and minutes,
        as the frame axis, like the columns of a log (``time_step_log``); minutes when the run lasts 10 min or more."""
        try:
            log = time_step_log(seconds, self._series_step_frames())
        except ValueError as exc:
            self._status(trf(LOG_FAILED, error=message_text(exc)), "error")
            return False
        self._series_forget_log_items()
        self._series_log, self._series_log_path, self._series_log_stamp = log, None, None
        self._series_log_kept, self._series_log_scan, self._series_time_step = (None, None), None, float(seconds)
        combo = self.series_axis_combo
        unit = "time (min)" if seconds * (len(log.times) - 1) >= LONG_RUN_S else "time (s)"
        with QSignalBlocker(combo):
            for name in log.names():  # (the step beside the name: not taken for the frames' own clock, Time (s))
                combo.addItem(f"{name} · Δt = {seconds:g} s", f"{LOG_PREFIX}{name}")
            combo.setCurrentIndex(combo.findData(f"{LOG_PREFIX}{unit}"))
            clock = combo.findData("time")  # the frames' own clock: not beside “time (s)” unless the map has one
            series = getattr(self, "_series_map", None)
            if clock >= 0:
                combo.view().setRowHidden(clock, series is None or getattr(series, "times", None) is None)
        self.series_log_clear_button.show()
        self.series_log_offset_row.hide()  # (frame numbers: no clock to offset)
        self._series_axis_chosen()
        self._series_say_log()
        self._series_log_replaced()
        return True

    def _series_step_frames(self) -> int:
        """Frames the time step's log covers: every frame listed, and every row's number of the map."""
        series = getattr(self, "_series_map", None)
        numbers = list(series.numbers) if series is not None else []
        listed = int(((series.built_with if series is not None else {}) or {}).get("listed") or 0)
        return max([self.view_model.listed_frames(), listed, *numbers, 2])

    def _series_log_name(self) -> str:
        """The log's name as the note under it says it: the file's, or the time step's."""
        if self._series_log_path is not None:
            return self._series_log_path.name
        if self._series_time_step is not None:
            return trf(TIME_STEP_NAME, step=f"{self._series_time_step:g}")
        return self._series_log.name if self._series_log is not None else ""

    def take_scan_logs(self, paths) -> list:
        """``paths`` without the beamline scan files among them (``.fio``, ``.spec``: never a frame). One becomes the
        run's log; several are named, none is guessed."""
        paths = list(paths)
        scans = [path for path in paths if is_scan_file(path)]
        if not scans:
            return paths
        if len(scans) > 1:
            show_toast(self.window(), lambda: str(trf(SCAN_SEVERAL, n=len(scans))), level="warning")
        elif self.load_series_log(Path(str(scans[0]))):
            name = Path(str(scans[0])).name
            show_toast(self.window(), lambda: str(trf(SCAN_TAKEN, name=name)), level="ok")
        return [path for path in paths if not is_scan_file(path)]

    def _series_scan_beside(self) -> Optional[Path]:
        """The scan file beside the frames listed (``scan_file_beside``), looked for once per list."""
        files = tuple(str(path) for path in self.view_model.state.files)
        key = (len(files), files[:1], files[-1:])
        if self._series_beside_kept[0] != key:
            self._series_beside_kept = (key, scan_file_beside(files) if files else None)
        return self._series_beside_kept[1]

    def _series_use_scan_beside(self) -> None:
        path = self._series_scan_beside()
        if path is not None:
            self.load_series_log(path)

    def load_series_log(self, path: Path, scan: Optional[int] = None) -> bool:
        """The quantities of ``path`` as choices of the frame axis, the one ``axis_column`` names chosen (none: the
        axis stays as it was, and the note says to choose). A SPEC file of several scans asks which one (``scan``:
        that one)."""
        try:
            try:
                log = read_quantity_log(Path(path), scan)
            except SeveralScans as several:
                scan = self._series_choose_scan(Path(path), several.scans)
                if scan is None:
                    return False
                log = read_quantity_log(Path(path), scan)
        except (OSError, ValueError) as exc:
            self._status(trf(LOG_FAILED, error=message_text(exc)), "error")
            return False
        self._series_forget_log_items()
        self._series_log, self._series_log_path, self._series_log_stamp = log, Path(path), _stamp(Path(path))
        self._series_log_kept, self._series_time_step = (None, None), None
        self._series_log_scan = log.scan
        combo = self.series_axis_combo
        with QSignalBlocker(combo):
            for name in log.names():
                combo.addItem(name, f"{LOG_PREFIX}{name}")
            chosen = axis_column(log)
            if chosen is not None:
                combo.setCurrentIndex(combo.findData(f"{LOG_PREFIX}{chosen}"))
        self.series_log_clear_button.show()
        self.series_log_offset_row.setVisible(log.clock != FRAME)
        self._series_axis_chosen()
        self._series_say_log()
        self._series_log_replaced()  # (its columns offered as monitors; a monitor of the log before turned off)
        return True

    def _series_choose_scan(self, path: Path, scans) -> Optional[int]:
        """The scan of a SPEC file the run is, chosen in a list (the one of as many points as frames listed first)."""
        series = getattr(self, "_series_map", None)
        listed = int(((series.built_with if series is not None else {}) or {}).get("listed") or 0)
        items = [trf(SCAN_ITEM, number=table.name.split(" #S ", 1)[-1], command=table.command or "–",
                     points=table.points) for table in scans]
        start = next((index for index, table in enumerate(scans) if table.points == listed), len(scans) - 1)
        chosen, accepted = QInputDialog.getItem(self, trf(SCAN_CHOICE, name=path.name),
                                                trf(SCAN_QUESTION, frames=listed or "?"), items, start, False)
        return scans[items.index(chosen)].index if accepted and chosen in items else None

    def clear_series_log(self) -> None:
        self._series_log_scan = None
        self._series_forget_log_items()
        self._series_log, self._series_log_path, self._series_log_stamp = None, None, None
        self._series_log_kept, self._series_time_step = (None, None), None
        self.series_log_clear_button.hide()
        self.series_log_offset_row.hide()
        self._series_axis_chosen()
        self._series_say_log()
        self._series_log_replaced()

    def _series_forget_log_items(self) -> None:
        """The quantities of the log before leave the frame-axis combo (frame numbers chosen if one of them was)."""
        combo = self.series_axis_combo
        with QSignalBlocker(combo):
            chosen = str(combo.currentData() or "").startswith(LOG_PREFIX)
            for index in reversed(range(combo.count())):
                if str(combo.itemData(index) or "").startswith(LOG_PREFIX):
                    combo.removeItem(index)
            if chosen:
                combo.setCurrentIndex(max(0, combo.findData("frame")))

    def _series_log_changed(self) -> None:
        """Another clock offset: the quantity matched again."""
        self._series_log_kept = (None, None)
        if self._series_log is not None:
            self._series_axis_chosen()
        self._series_say_log()
        self._series_monitor_rematch()

    def _series_reload_log(self) -> None:
        """The log again when it changed since it was read (a log written while the run goes on)."""
        path = self._series_log_path
        if path is None:
            return
        stamp = _stamp(path)
        if stamp is not None and stamp != self._series_log_stamp:
            try:
                log = read_quantity_log(path, getattr(self, "_series_log_scan", None))
            except (OSError, ValueError):
                return  # (caught in the middle of a write: the next drawing reads it)
            self._series_log, self._series_log_stamp, self._series_log_kept = log, stamp, (None, None)
            QTimer.singleShot(0, self._series_monitor_rematch)  # (after the drawing that read it)

    def _series_log_column(self) -> Optional[str]:
        data = str(self.series_axis_combo.currentData() or "")
        if self._series_log is None or not data.startswith(LOG_PREFIX):
            return None
        name = data[len(LOG_PREFIX):]
        return name if name in self._series_log.quantities else None

    def _series_quantity(self, series) -> Optional[RowQuantity]:
        """The quantity chosen on the frame axis at every row of ``series`` (``None``: none is chosen); αi or Λ in
        a scan of αi (``series_depth.py``)."""
        depth = self._series_depth_quantity(series)
        named = self._series_name_quantity(series)  # (its exports' record left when it is not the axis)
        if depth is not None or named is not None:
            return depth if depth is not None else named
        name = self._series_log_column()
        if series is None:
            return None
        if name is None:
            series.built_with.pop("log", None)  # (the exports name no quantity the axis does not count in)
            return None
        if self._series_time_step is not None and max(series.numbers, default=0) > len(self._series_log.times):
            self._series_log = time_step_log(self._series_time_step, self._series_step_frames())  # (more frames now)
            self._series_log_kept = (None, None)
        key = (id(series), series.rows, name, float(self.series_log_offset_spin.value()), self._series_log_stamp,
               len(self._series_log.times))
        if self._series_log_kept[0] == key:
            return self._series_log_kept[1]
        found = row_quantity(series, self._series_log, name, offset_s=self.series_log_offset_spin.value())
        self._series_log_kept = (key, found)
        record = found.record()
        record["values"] = [None if not math.isfinite(value) else float(value) for value in found.values]
        series.built_with["log"] = record  # (for the exports: ``series_header``, ``series_record``)
        return found

    def _series_say_log(self) -> None:
        if self._series_depth_say_log():
            return
        label, log = self.series_log_label, self._series_log
        if log is None:
            beside = self._series_scan_beside()
            label.setText(trf(LOG_BESIDE, name=beside.name) if beside is not None else tr(LOG_NONE))
            return
        series = getattr(self, "_series_map", None)
        found = self._series_quantity(series)
        name = self._series_log_name()
        full = log.name if self._series_log_path is not None else name  # (a scan file's name with its scan, “#S 2”)
        if found is None or found.log is not log:  # (none of the log's columns is the axis: the file names' is)
            label.setText(trf(LOG_READ, name=full, names=", ".join(log.names())))
            return
        matched = found.matched
        if found.why_none:
            label.setText(trf(LOG_NO_TIME, column=found.name, name=full, why=self._series_log_why(found)))
            return
        if not matched.matched and matched.untimed < matched.values.size:
            label.setText(trf(LOG_OUTSIDE, name=name))
            return
        text = trf(LOG_MATCHED, column=found.name, name=name, n=matched.matched, total=matched.values.size)
        reasons = [trf(template, n=count) for template, count in (
            (LOG_BEFORE, matched.before), (LOG_AFTER, matched.after), (LOG_GAP, matched.gap),
            (LOG_UNTIMED, matched.untimed)) if count]
        label.setText(trf(LOG_WHY, matched=text, reasons="; ".join(reasons)) if reasons else text)

    def _series_log_why(self, found: RowQuantity) -> str:
        """Why no row has a value, in the interface language."""
        if found.why_values:
            return trf(found.why_template, **dict(found.why_values))
        return tr(found.why_none)

    # -- the direction of a trace against a quantity that goes back and forth -----------------------------

    def _series_back_and_forth(self, series) -> bool:
        found = self._series_quantity(series)
        return found is not None and found.direction is None and found.matched.matched > 1

    def _series_mark_direction(self, x, y) -> None:
        """Arrows along the trace (``x`` the quantity, ``y`` the value, in row order) from the first frame to the
        last: where heating and cooling cross, which way the run went. None against αi or Λ (a scan of αi has no
        direction worth an arrow)."""
        import pyqtgraph as pg

        if self._series_depth_kind() is not None:
            return

        self._series_arrows = []
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        finite = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
        if finite.size < 3:
            return
        plot = self.series_trace_plot
        colour = plot.curve_colors()[0] if plot.curve_count() else "#2563eb"
        for at in np.unique(np.linspace(1, finite.size - 2, min(ARROWS, finite.size - 2)).round().astype(int)):
            here, after = finite[at], finite[at + 1]
            arrow = pg.ArrowItem(pos=(x[here], y[here]), angle=0, headLen=13, tipAngle=36, brush=colour, pen=None)
            arrow.setZValue(20)
            plot.plot.addItem(arrow, ignoreBounds=True)
            plot.add_extra(arrow)
            self._series_arrows.append((arrow, (x[here], y[here]), (x[after], y[after])))
        self._series_turn_arrows()

    def _series_turn_arrows(self) -> None:
        """Each arrow along its step on the screen (again when the plot is zoomed: the step turns with the axes)."""
        arrows = [entry for entry in getattr(self, "_series_arrows", []) if entry[0].scene() is not None]
        self._series_arrows = arrows
        box = self.series_trace_plot.plot.getViewBox()
        for arrow, start, end in arrows:
            first, second = box.mapViewToScene(QPointF(*start)), box.mapViewToScene(QPointF(*end))
            dx, dy = second.x() - first.x(), second.y() - first.y()
            if dx or dy:  # (the arrow's tip points left at 0°, turning clockwise on the screen)
                arrow.setStyle(angle=math.degrees(math.atan2(dy, dx)) + 180.0)

    def _series_nearest_point(self, x: float, y: float, axis: np.ndarray) -> Optional[int]:
        """The row of the trace's point nearest to a click at ``(x, y)``, on the screen's scale: of a trace that goes
        back and forth the heating and the cooling are told apart by the value too."""
        found = self._series_trace_values() if hasattr(self, "_series_trace_values") else None
        values = None if found is None else np.asarray(found[1], dtype=float)
        if values is None or values.shape != axis.shape:
            return None
        (left, right), (bottom, top) = self.series_trace_plot.plot.getViewBox().viewRange()
        width, height = (right - left) or 1.0, (top - bottom) or 1.0
        distance = ((axis - x) / width) ** 2 + ((values - y) / height) ** 2
        if not np.isfinite(distance).any():
            return None
        return int(np.nanargmin(distance))


__all__ = ["LOG_PREFIX", "SeriesLogMixin"]

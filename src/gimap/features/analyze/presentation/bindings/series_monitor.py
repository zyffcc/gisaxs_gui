"""A monitor column of the run's log — an ion chamber before the sample, the ring current — that every frame is
divided by, chosen under the logged quantity of the Series tab (``application/series_monitor.py``).

The column is matched to the rows of the map built without it. Every frame is then divided by its value over the
median of the values (Mask & corrections ▸ Normalisation ▸ Monitor shows it, and turns it off), the map is built
again, and the frame shown and a Batch Export are divided alike. A frame without a value, or below 5 % of the median
(probably no beam), is not divided: it is left out of the map with the reason.
"""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ...application.series_monitor import (
    NO_MATCH, MonitorRefused, MonitorTable, counts_over_exposure, monitor_columns, monitor_table,
)

MONITOR_NONE = "Not divided"
MONITOR_ON = "Every frame divided by {column} over its median {median}{unit}: {n} of {total} frames have a value"
MONITOR_DARK = "{n} below 5 % of the median (probably no beam) are left out"
MONITOR_SUMS = "a sum of frames takes its row's value times the number of frames"
MONITOR_TWICE = ("{column} grows with the exposure time: it counts over each exposure, so the frames are divided by "
                 "the exposure twice — turn Exposure off under Mask & corrections ▸ Normalisation")
MONITOR_REPLACES = "It replaces the monitor {key} of the file header."
MONITOR_WAIT = "Wait until the map is built, then choose the monitor."
MONITOR_OFF = "The frames are no longer divided by {name}."
MONITOR_NEEDS_MAP = "Build the map, then choose the monitor: it is matched to the frames of the map."
MONITOR_WHERE = ("Choose the monitor under Divide frames by, below the run's log (Series ▸ Options); the map is "
                 "built first if there is none.")


class SeriesMonitorMixin:
    """Needs ``series_monitor_row``, ``series_monitor_combo``, ``series_monitor_label``, the log of
    ``SeriesLogMixin``, ``view_model``, ``build_series_map``, ``batch_running``, ``_sync_normalisation_widgets``,
    ``_options_changed`` and ``_status``."""

    def _connect_series_monitor(self) -> None:
        self._series_monitor_base = None
        """The map the monitor was matched to (built without it): matched again to it at another clock offset."""
        self._series_monitor_notes: list = []
        """``(template, values)`` of what to look at, said under the line again in another language."""
        self.series_monitor_combo.activated.connect(lambda _index: self._series_monitor_chosen())
        self._series_fill_monitor_columns()

    def _series_monitor_from_corrections(self) -> None:
        """Normalisation ▸ Monitor M ▸ From the run's log…: the run's log — the scan file beside the frames, else one
        chosen — and the Series options open where its monitor is chosen (nothing is divided until it is)."""
        if getattr(self, "_series_log", None) is None:
            beside = self._series_scan_beside()
            if beside is not None:
                self.load_series_log(beside)
            else:
                self.choose_series_log()
        if getattr(self, "_series_log", None) is None:
            return  # (no log chosen)
        self.show_right("series")
        self.series_options.set_expanded(True)
        show_toast(self.window(), lambda: tr(MONITOR_WHERE), level="info")

    def _series_fill_monitor_columns(self) -> None:
        """The columns of the log that can be monitors, those named like one first; “Not divided” chosen."""
        combo, log = self.series_monitor_combo, getattr(self, "_series_log", None)
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItem(tr(MONITOR_NONE), "")
            for name in monitor_columns(log) if log is not None else ():
                combo.addItem(name, name)
            combo.setCurrentIndex(0)
        self.series_monitor_row.setVisible(log is not None)
        self.series_monitor_label.setText("")
        self.series_monitor_label.hide()

    def _series_log_replaced(self) -> None:
        """Another log, or none: a monitor of the log before is turned off (the map built again without it)."""
        table = self._series_monitor_table()
        self._series_monitor_base = None
        self._series_monitor_pending = None  # (a monitor held for a build: of the log before)
        self._series_fill_monitor_columns()
        if table is not None:
            self._series_set_monitor(None)
            self._status(trf(MONITOR_OFF, name=table.name), "info")

    def _series_monitor_table(self) -> Optional[MonitorTable]:
        """The monitor of the log the frames are divided by now (``None``: none)."""
        model = self.view_model
        return model.log_monitor if model.state.corrections.normalisation.monitor == "log" else None

    def _series_monitor_chosen(self) -> None:
        column = str(self.series_monitor_combo.currentData() or "")
        if not column:
            table = self._series_monitor_table()
            self._series_monitor_base = None
            if table is not None:
                self._series_set_monitor(None)
                self._status(trf(MONITOR_OFF, name=table.name), "info")
            self._series_say_monitor()
            return
        if self.batch_running():
            self._series_monitor_refused(tr(MONITOR_WAIT))
            return
        base = self._series_monitor_base if self._series_monitor_table() is not None else None
        base = base or getattr(self, "_series_map", None)
        if base is None:
            self._series_monitor_refused(tr(MONITOR_NEEDS_MAP))
            return
        self._series_match_monitor(base, column)

    def _series_match_monitor(self, base, column: str) -> bool:
        """``column`` matched to the rows of ``base``; the frames divided by it and the map built again."""
        try:
            table = monitor_table(base, self._series_log, column, offset_s=self.series_log_offset_spin.value())
        except MonitorRefused as refused:
            text = trf(refused.template, **refused.values)
            if refused.template == NO_MATCH and refused.quantity is not None:
                text += " — " + self._series_log_why(refused.quantity)
            self._series_monitor_refused(text)
            return False
        before = self.view_model.state.corrections.normalisation
        self._series_monitor_base = base
        self._series_set_monitor(table)
        self._series_say_monitor([(MONITOR_REPLACES, {"key": before.monitor_key})] if before.monitor == "header" else [])
        self._status(self.series_monitor_label.text(), "warning" if "⚠" in self.series_monitor_label.text() else "ok")
        return True

    def _series_monitor_refused(self, text: str) -> None:
        """Why the frames are not divided by the column chosen; the combo back to what is in force."""
        self._series_show_monitor_choice()
        self.series_monitor_label.setText("⚠ " + text)
        self.series_monitor_label.show()
        self._status(text, "warning")

    def _series_set_monitor(self, table: Optional[MonitorTable]) -> None:
        self.view_model.set_log_monitor(table)
        self._sync_normalisation_widgets()
        self._series_show_monitor_choice()
        self._options_changed()  # (the frame shown again)
        if getattr(self, "_series_map", None) is not None and not self.batch_running():
            self.build_series_map()

    def _series_show_monitor_choice(self) -> None:
        """The combo says the column the frames are divided by (“Not divided”: none of the log)."""
        table = self._series_monitor_table()
        combo = self.series_monitor_combo
        with QSignalBlocker(combo):
            combo.setCurrentIndex(max(0, combo.findData(table.column)) if table is not None else 0)

    def _series_monitor_follow(self) -> None:
        """Mask & corrections changed: the Series combo follows (another monitor than the log's), and the line says
        again whether the exposure is divided twice."""
        if self._series_monitor_table() is None:
            self._series_monitor_base = None
        self._series_show_monitor_choice()
        self._series_say_monitor()

    def _series_monitor_rematch(self) -> None:
        """Another clock offset, or the log read again: the monitor matched again to the frames of its map."""
        table, base = self._series_monitor_table(), self._series_monitor_base
        if table is None or base is None or self._series_log is None or self.batch_running():
            return
        if table.column not in self._series_log.quantities:
            self._series_log_replaced()
            return
        try:
            again = monitor_table(base, self._series_log, table.column, offset_s=self.series_log_offset_spin.value())
        except MonitorRefused:
            self._series_match_monitor(base, table.column)  # (says why, and leaves the monitor as it was)
            return
        if again.values != table.values:
            self._series_match_monitor(base, table.column)
        else:  # (a log that grew past the frames already matched, or the offset back: the line as it was)
            self._series_say_monitor()

    def _series_monitor_language(self) -> None:
        """After a switch of the interface language: “Not divided” and the line under the combo again."""
        self.series_monitor_combo.setItemText(0, tr(MONITOR_NONE))
        self._series_say_monitor()

    def _series_say_monitor(self, notes=None) -> None:
        """The line under the combo: by what the frames are divided, how many have a value, what to look at
        (``notes``: ``(template, values)``; ``None``: those said last). Whether the exposure is divided twice is
        asked again each time (Exposure turned on or off under Mask & corrections)."""
        table, label = self._series_monitor_table(), self.series_monitor_label
        if notes is not None:
            self._series_monitor_notes = list(notes)
        if table is None:
            self._series_monitor_notes = []
            label.setText("")
            label.hide()
            return
        unit = f" {table.unit}" if table.unit else ""
        parts = [trf(MONITOR_ON, column=table.column, median=f"{table.median:.6g}", unit=unit, n=table.matched,
                     total=table.total)]
        if table.dark:
            parts.append(trf(MONITOR_DARK, n=len(table.dark)))
        base = self._series_monitor_base
        if base is not None and any(int(getattr(fact, "summed", 1) or 1) > 1 for fact in base.facts):
            parts.append(tr(MONITOR_SUMS))
        text = "; ".join(parts) + "."
        notes = list(self._series_monitor_notes)
        if base is not None:
            notes += self._series_preview_monitor_note(base)  # (matched to a preview's frames only)
        exposure = self.view_model.state.corrections.normalisation.exposure != "off"
        if exposure and base is not None and counts_over_exposure(table, base):
            notes.append((MONITOR_TWICE, {"column": table.column}))
        for template, values in notes:
            text += "\n⚠ " + trf(template, **values)
        label.setText(text)
        label.show()


__all__ = ["MONITOR_NONE", "SeriesMonitorMixin"]

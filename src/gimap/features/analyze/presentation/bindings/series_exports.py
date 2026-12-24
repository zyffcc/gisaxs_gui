"""What the Series tab saves: the map (table and figure), the frame picked, the trace, the peak table.

Every file is offered under the name of the series, its curve and — for a signed cut — its halves
(``<series>_<curve>[_<halves>]_<what>``), not under the frame that happens to be on screen; the curve of the
frame picked under that frame's name as Batch Export gives it (``<frame>_<curve>[_<halves>]``). The tables say
which curve, halves, frames and cut they hold (``application/series_map.series_header``); the table of the
map has its settings in a JSON record next to it. The frame picked and the trace are saved as a figure or
as a table of their numbers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.i18n import tr, trf

from .series_preview import PREVIEW_SAVED

NAMED_ROWS = 12
"""A saved map of irregular rows of at most this many names every row on its frame axis; a longer one six."""

from ...application import frame_stem, track_peak
from ..series_texts import PEAK_NAMES, TRACE_NO_POINT, halves_words, row_fact
from ..texts import message_text

TABLE_FILTER = "CSV (*.csv)"
ROW_AXIS = "row of the map (frames not evenly spaced: their numbers are in the table)"
"""The frame axis of a saved figure whose rows are not evenly spaced in frame number or time."""


def figure_rows(values) -> Optional[tuple[float, float]]:
    """``(top, bottom)`` of a picture whose rows are named by ``values`` in their middle: the first row begins
    half a step above its value, the last ends half a step below its own. ``None`` when the values are not
    evenly spaced (rows left out), where no linear axis names every row."""
    values = np.asarray(list(values), dtype=float)
    if values.size == 1:
        return float(values[0]) - 0.5, float(values[0]) + 0.5
    steps = np.diff(values)
    if values.size < 2 or steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-6, atol=1e-9):
        return None
    return float(values[0] - 0.5 * steps[0]), float(values[-1] + 0.5 * steps[0])


FRAME_FIGURE, FRAME_TABLE = "Selected Frame's Curve as Figure…", "Selected Frame's Curve as Table…"
SHOWN_FIGURE, SHOWN_TABLE = "Shown Curves as Figure…", "Shown Curves as Table…"


class SeriesExportsMixin:
    """Needs the Series widgets, ``_series_map`` and its state, ``view_model``, ``_status`` and ``notify_written``."""

    def _connect_series_exports(self) -> None:
        self.series_export_csv_action.triggered.connect(lambda: self.export_series_csv())
        self.series_export_figure_action.triggered.connect(lambda: self.export_series_figure())
        self.series_export_profile_action.triggered.connect(lambda: self.export_series_frame_figure())
        self.series_export_profile_data_action.triggered.connect(lambda: self.export_series_frame_table())
        self.series_export_trace_action.triggered.connect(lambda: self.export_series_trace_figure())
        self.series_export_trace_data_action.triggered.connect(lambda: self.export_series_trace_table())
        self.series_export_map_trace_action.triggered.connect(lambda: self.export_series_map_and_trace())
        self.series_export_track_action.triggered.connect(lambda: self.export_series_track())
        self.series_trace_plot.more_button.menu().aboutToShow.connect(self._trace_export_actions)
        self.series_export_button.menu().aboutToShow.connect(self._series_frame_export_texts)

    def _series_frame_export_texts(self) -> None:
        """The frame's curve, or the curves shown with frames pinned."""
        several = len(self.series_shown_rows()) > 1
        self.series_export_profile_action.setText(tr(SHOWN_FIGURE if several else FRAME_FIGURE))
        self.series_export_profile_data_action.setText(tr(SHOWN_TABLE if several else FRAME_TABLE))
        self._series_gallery_entry()

    def _trace_export_actions(self):
        # The compact menu is rebuilt on every opening. Share the original actions and their saved destinations.
        menu = self.series_trace_plot.more_button.menu()
        menu.addSeparator()
        menu.addAction(self.series_export_trace_data_action)
        menu.addAction(self.series_export_trace_action)
        if self.series_trace_combo.currentData() in PEAK_NAMES:
            menu.addAction(self.series_export_track_action)

    def _series_halves(self) -> str:
        series = self._series_map
        return "" if series is None or series.view == "both" else f"_{series.view}"

    def _series_stem(self) -> str:
        """``<series>_<curve>[_<halves>]``: what every file of this map is named after."""
        return f"{self._series_name or 'series'}_{self._series_key}{self._series_halves()}"

    def _series_path(self, title: str, suffix: str, filters: str, *, name: Optional[str] = None) -> Optional[Path]:
        """Ask where to save; offered: ``<series stem>_<suffix>``, or ``name`` as it is."""
        folder = self.export_target() or Path(self._last_folder or ".")
        offered = name or f"{self._series_stem()}_{suffix}"
        path, _ = QFileDialog.getSaveFileName(self, tr(title), str(folder / offered), filters)
        return Path(path) if path else None

    def _series_saved(self, write, path: Optional[Path], failed: str) -> Optional[Path]:
        """Run ``write(path)``; say where it went, or — with ``failed`` (a template with ``{error}``) — why not."""
        if path is None:
            return None
        try:
            written = write(Path(path))
        except (ValueError, OSError) as exc:
            self._status(trf(failed, error=message_text(exc)), "error")
            return None
        preview = self._series_preview()  # (a preview's map, trace and figure say so)
        self.notify_written(trf(PREVIEW_SAVED, name=written.name, n=preview["every"]) if preview
                            else trf("Saved {name}", name=written.name), written.parent)
        return written

    # -- the map ---------------------------------------------------------------------------------------

    def export_series_csv(self, path: Optional[Path] = None) -> Optional[Path]:
        series = self._series_map
        if series is None:
            return None
        path = path or self._series_path("Export Series Map", "map.csv", TABLE_FILTER)
        return self._series_saved(lambda target: self.view_model.export_series_map(series, target), path,
                                  "Could not export the map: {error}")

    def export_series_figure(self, path: Optional[Path] = None) -> Optional[Path]:
        """The map as shown (colours, log, limits), frame 1 at the top as on screen, the frame axis in the
        numbers (or seconds, or logged values) of the rows."""
        series, state = self._series_map, self.series_map_view.display_state()
        if series is None or state is None:
            return None
        path = path or self._series_path("Save Series Map", "map.png", self.FIGURE_FILTER)
        image = state.pop("image")
        left, right = state["extent"][:2]
        values, state["y_label"], _whole = self._series_map_axis(series)
        rows = figure_rows(values)
        if rows is None:
            rows = (0.5, series.rows + 0.5)
            named = series.rows if series.rows <= NAMED_ROWS else 6  # (a few rows, such as an αi scan: each named)
            ticks = np.unique(np.linspace(0, series.rows - 1, min(series.rows, named), dtype=int))
            state["y_ticks"] = [(float(row + 1), f"{values[row]:g}" if np.isfinite(values[row]) else "")
                                for row in ticks]
        state["extent"] = (left, right, rows[1], rows[0])  # (left, right, bottom, top): the first row on top
        if halves_words(series):  # a short title (a long one is cut at the picture's edges): the curve, the halves
            state["title"] = " · ".join(part for part in (state.get("title", ""), halves_words(series)) if part)
        return self._series_saved(lambda target: self.view_model.save_image_figure(target, image, **state), path,
                                  "Could not save the figure: {error}")

    def export_series_map_and_trace(self, path: Optional[Path] = None) -> Optional[Path]:
        """The map turned so that the run goes along x, and the trace under it on the same x (``series_figure``)."""
        series, state, found = self._series_map, self.series_map_view.display_state(), self._series_trace_values()
        if series is None or state is None or found is None:
            self._status(tr("The trace has no values yet."), "warning")
            return None
        path = path or self._series_path("Save Map and Trace", "map_trace.png", self.FIGURE_FILTER)
        image = state["image"]
        left, right = state["extent"][:2]
        along, along_label, whole = self._series_map_axis(series)
        events = []
        timed = self._series_axis_kind(series) == "time"
        for event in ((series.built_with.get("events") or {}).get("events") or []):
            if event.get("row") is None:
                continue
            after = int(event["row"]) - 1  # the first frame measured after the event
            if timed and event.get("seconds_after_first_row") is not None:  # at its own time
                events.append((event["label"], float(event["seconds_after_first_row"])))
            elif np.isfinite(along[after]):  # between that frame and the one before, as on the map
                before = along[after - 1] if after >= 1 and np.isfinite(along[after - 1]) else along[after]
                events.append((event["label"], 0.5 * (before + along[after])))
        trace_label = self.series_trace_plot.plot.getAxis("left").labelText
        if found[0] in PEAK_NAMES or found[0] == "intensity":  # (alone under the map: the window it is of, too)
            low, high = self._series_q
            name, _, unit = series.x_label.partition(" (")
            # “area (q 0.875–0.925 Å⁻¹)”
            trace_label += f" ({name} {low:.4g}–{high:.4g} {unit.rstrip(')')}".rstrip() + ")"
        parts = dict(x_edges=np.linspace(left, right, image.shape[1] + 1), along=along, along_label=along_label,
                     x_label=state["x_label"], trace=found[1], trace_label=trace_label,
                     colormap=state["colormap"], log_scale=state["log_scale"], levels=state["levels"],
                     title=state.get("title", ""), events=events, whole=whole)
        return self._series_saved(lambda target: self.view_model.save_map_and_trace_figure(target, image, **parts),
                                  path, "Could not save the figure: {error}")

    # -- the frame picked and the trace ----------------------------------------------------------------

    def _series_figure(self, plot, suffix: str, path: Optional[Path], *, name: Optional[str] = None) -> Optional[Path]:
        if self._series_map is None:
            return None
        path = path or self._series_path("Save Plot", f"{suffix}.png", self.FIGURE_FILTER,
                                         name=f"{name}.png" if name else None)
        state = plot.figure_state()
        curves = state.pop("curves")
        if plot is self.series_trace_plot and self.series_trace_combo.currentData() in PEAK_NAMES:
            state["show_points"] = [len(y) == 1 or not np.isfinite(y).all() for _, _, y in curves]
        return self._series_saved(lambda target: self.view_model.save_curves_figure(target, curves, **state), path,
                                  "Could not save the plot: {error}")

    def _series_frame_name(self) -> str:
        """``<frame>_<curve>[_<halves>]`` of the row picked, the frame named as Batch Export names it
        (``frame_stem``): its file — a set of module files by its scan —, ``_frameNNNN`` (the 0-based index) for
        a frame of a multi-frame source, ``_sumK`` for a row of K summed frames. The 1-based number people
        count in is in the table's header and the figure's title."""
        series, row = self._series_map, self._series_row
        fact = row_fact(series, row)
        if fact is None:  # (nothing known of the row but its place)
            frame = f"{self._series_name or 'series'}_frame{int(row):04d}"
        else:
            frame = frame_stem(fact.source, self.view_model.describe(Path(fact.source)), frame_index=fact.frame_index,
                               frame_count=fact.frame_count, frame_total=fact.summed)
        return f"{frame}_{self._series_key}{self._series_halves()}"

    def export_series_frame_figure(self, path: Optional[Path] = None) -> Optional[Path]:
        if self._series_map is None:
            return None
        return self._series_figure(self.series_profile_plot, "", path,
                                   name=self._series_frame_name() + (self._series_pin_names() or ""))

    def export_series_frame_table(self, path: Optional[Path] = None) -> Optional[Path]:
        """The curve of the frame picked, as it is in the map: x and intensity."""
        series, row = self._series_map, self._series_row
        if series is None:
            return None
        rows = self.series_shown_rows()
        if len(rows) > 1:  # frames pinned: one table, a column of each frame's intensity
            path = path or self._series_path("Export the Shown Curves", "", TABLE_FILTER,
                                             name=f"{self._series_frame_name()}_pinned.csv")
            return self._series_saved(lambda target: self.view_model.write_series_curves(series, rows, target), path,
                                      "Could not export the curves: {error}")
        path = path or self._series_path("Export the Frame's Curve", "", TABLE_FILTER,
                                         name=f"{self._series_frame_name()}.csv")
        return self._series_saved(lambda target: self.view_model.write_series_curve(series, row, target), path,
                                  "Could not export the curve: {error}")

    def _series_trace_suffix(self) -> str:
        return f"trace_{self.series_trace_combo.currentData() or 'intensity'}"

    def export_series_trace_figure(self, path: Optional[Path] = None) -> Optional[Path]:
        if self.series_trace_combo.currentData() == "ratio":
            return self._export_series_ratio_figure(path)
        if self._series_map is not None and self.series_trace_combo.currentData() in PEAK_NAMES:
            if not self.series_trace_plot.has_curves():
                self._status(tr(self.series_trace_plot.empty_overlay.text), "warning")
                return None
        return self._series_figure(self.series_trace_plot, self._series_trace_suffix(), path)

    def export_series_trace_table(self, path: Optional[Path] = None) -> Optional[Path]:
        """The value the trace plot shows for every frame."""
        if self.series_trace_combo.currentData() == "ratio":
            return self._export_series_ratio_table(path)
        series, found = self._series_map, self._series_trace_values()
        if series is None or found is None:
            self._status(tr("The trace has no values yet."), "warning")
            return None
        if found[0] not in ("change", "neighbour", "reference") and self._series_window()[1] == "none":  # nothing measured in the window
            self._status(tr(TRACE_NO_POINT), "warning")
            return None
        kind, values, words = found
        if kind in PEAK_NAMES and not np.isfinite(values).any():
            self._status(self._peak_empty_text(self._series_track), "warning")
            return None
        track = self._series_track if kind in PEAK_NAMES else None
        path = path or self._series_path("Export the Trace", f"{self._series_trace_suffix()}.csv", TABLE_FILTER)
        return self._series_saved(
            lambda target: self.view_model.write_series_trace(series, kind, values, target, what=words, track=track), path,
            "Could not export the trace: {error}")

    def export_series_track(self, path: Optional[Path] = None) -> Optional[Path]:
        """Frame, file and the peak in the x window (position, moment width, area, height) as CSV."""
        series = self._series_map
        if series is None or not hasattr(self, "_series_q"):
            return None
        track = track_peak(series, *self._series_q)
        empty = self._peak_empty_text(track)
        if empty:
            self._status(empty, "warning")
            return None
        path = path or self._series_path("Export Peak Table", "peaks.csv", TABLE_FILTER)
        shown = self._series_peak_position(series, track)  # (the rows the trace leaves out: no peak, no beam)
        no_peak = np.flatnonzero(np.isfinite(track.position) & ~np.isfinite(shown)).tolist()
        return self._series_saved(lambda target: self.view_model.export_series_track(series, track, target, no_peak),
                                  path, "Could not export the peak table: {error}")


__all__ = ["ROW_AXIS", "SeriesExportsMixin", "TABLE_FILTER", "figure_rows"]

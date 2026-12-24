"""Picking in the Series map: a frame (the horizontal band) and an x window (the vertical band).

The frame picked is drawn in the lower-left plot; the lower-right plot shows, for every frame, the mean
intensity in the window, a property of the peak found there, or the change along the series. Both are
named in the frame numbers of the map's frame axis (or its seconds), and a row that sums fewer frames
than the others — the last group of a Sum N — is drawn apart from the line, so a rising series does not
seem to fall at its end. With “Show the picked frame's image” a picked row is also shown in Analyze.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt5.QtCore import QEvent, QSignalBlocker, Qt, QTimer
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from src.gimap.app.presentation.i18n import apply_to, current_language, language_changed, tr, trf
from src.gimap.app.presentation.theme import set_role

from ...application import PeakTrack, track_peak
from ...application.peak_window import WindowSetup
from ...application.series_depth import peak_window
from ...application.series_stages import STAGES_LEAST_FRAMES
from ...domain.models import GISAXS
from ...domain.series_map import rows_without_peak, saturated_rows
from ...domain.spacing_change import spacing, spacing_change
from ..series_texts import (
    FIRST_PEAK_KINDS, FRAME_NAME, PEAK_LABELS, PEAK_MISSED, PEAK_NAMES, PEAK_WINDOW_DEFAULT, PEAK_WINDOW_FIRST, READOUT,
    SATURATED_TRACE, SATURATED_TRACE_ONE, SPACING_ALIGNED, SPACING_KINDS, SPACING_NEEDS_Q, STRAIN_REFERENCE, frame_runs,
    TRACE_INTENSITY, TRACE_NEAREST, TRACE_NO_POINT, TRACE_PEAK, TRACE_PEAK_FIRST, TRACE_PEAK_LATE, TRACE_WORDS,
    SPACING_ITEM, SPACING_ITEM_NM, SPACING_LABEL_NM, SPACING_NAME_NM, SPACING_WORDS_NM,
    frame_title, grazing_note, row_fact, sum_note,
)
from ..views.series_view import CHANGE_EMPTY, CHANGE_FEW, PeakWindowView
from .series_display import nice_step
from .series_timeline import TIMELINE_KINDS

MAP_FRAME, MAP_SUM = "Map frame {n}", "Map sum from {n} × {count}"
"""The frame picked on the map, its number in a box (``FrameSpin``) where ``{n}`` is."""

FOLLOW_MS = 300
"""A picked row is shown in Analyze this long after the last pick (dragging the band reads no frame)."""


def unit_of(x_label: str) -> str:
    return x_label[x_label.find("("):] if "(" in x_label else ""


def distance_now(page) -> Optional[float]:
    """The sample–detector distance (m) of the frame on screen, or None without a geometry."""
    analysis = getattr(getattr(getattr(page, "view_model", None), "state", None), "analysis", None)
    geometry = getattr(analysis, "geometry", None)
    return getattr(geometry, "distance_m", None)


def small_angle_now(page) -> bool:
    """The frame on screen is a GISAXS frame: the length 2π/q of a peak is given in nm, as every length of a GISAXS
    frame (else d in Å)."""
    analysis = getattr(getattr(getattr(page, "view_model", None), "state", None), "analysis", None)
    return getattr(getattr(analysis, "reduction", None), "kind", None) == GISAXS


def along_q(x_label: str) -> bool:
    """A map along q (Å⁻¹; 2θ is converted to q), where a peak has a spacing d = 2π/q."""
    return "Å⁻¹" in str(x_label)


EDGES_SWAPPED = "The upper edge ({high}) must be above the lower edge ({low}). OK takes the window once it is."

class PeakWindowDialog(QDialog, PeakWindowView):
    def __init__(self, series, bounds, parent, *, peak: bool = True):
        super().__init__(parent)
        self.series, self.peak = series, peak  # (``peak``: a peak in the window; else its mean intensity)
        self.setup_peak_window(bounds, peak)
        self._shown = {id(edit): (edit.text(), float(value)) for edit, value in zip((self.low_edit, self.high_edit),
                                                                                  bounds)}
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.low_edit.textChanged.connect(self._validate)
        self.high_edit.textChanged.connect(self._validate)
        self.low_edit.installEventFilter(self)
        language_changed().connect(self.refresh_language)
        self.refresh_language()
        self.low_edit.selectAll()

    def eventFilter(self, watched, event):
        """Return in the lower edge goes on to the upper edge: OK there, once both edges are typed (Return in the
        lower edge would otherwise close the dialog with the upper edge of the window before)."""
        if (watched is self.low_edit and event.type() == QEvent.KeyPress
                and event.key() in (Qt.Key_Return, Qt.Key_Enter)):
            self.high_edit.setFocus()
            self.high_edit.selectAll()
            return True
        return super().eventFilter(watched, event)

    def refresh_language(self, *_args):
        apply_to(self, current_language())
        x = self.series.x
        self.axis_note.setText(trf("Range of {axis}: {low} – {high}", axis=self.series.x_label,
                                   low=f"{x[0]:.6g}", high=f"{x[-1]:.6g}"))
        self._validate()

    def _edge(self, field) -> float:
        """The number typed in an edge field; the exact edge when it is still the one shown."""
        text, value = self._shown.get(id(field), (None, None))
        return value if field.text() == text else float(field.text().strip().replace(",", "."))

    def _validate(self, *_args):
        self.bounds = None
        try:
            low, high = (self._edge(field) for field in (self.low_edit, self.high_edit))
        except ValueError:
            low = high = np.nan
        if not (np.isfinite(low) and np.isfinite(high)):
            text = tr("Enter two numbers with the lower edge first.")
        elif low >= high:
            text = trf(EDGES_SWAPPED, low=f"{low:.6g}", high=f"{high:.6g}")
        else:
            x = self.series.x
            count = int(np.count_nonzero((x >= low) & (x <= high)))
            minimum = PeakTrack.MIN_POINTS if self.peak else 1
            text = (trf("{n} grid points. Each frame needs at least {minimum} usable points.", n=count, minimum=minimum)
                    if self.peak else trf("{n} grid points. Each frame needs at least one usable point.", n=count))
            if count >= minimum:
                self.bounds = (low, high)
        self.feedback.setText(text)
        set_role(self.feedback, None if self.bounds is not None else "warning")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(self.bounds is not None)


class SeriesPickMixin:
    """Needs the Series widgets, ``_series_map``, ``_series_stages`` and ``open_series_row``."""

    def _connect_series_pick(self) -> None:
        self._series_follow_timer = QTimer(self)
        self._series_follow_timer.setSingleShot(True)
        self._series_follow_timer.setInterval(FOLLOW_MS)
        self._series_follow_timer.timeout.connect(self._series_follow_row)
        self.series_follow_check.toggled.connect(lambda on: self._series_follow_timer.start() if on else None)
        view = self.series_map_view
        view.horizontalBandChanged.connect(
            lambda low, high: self._series_pick_row(0.5 * (low + high), move_band=False, by_hand=True))
        view.verticalBandChanged.connect(lambda low, high: self._series_pick_q(low, high, move_band=False))
        view.positionClicked.connect(self._series_clicked)
        self.series_frame_spin.valueChanged.connect(lambda row: self._series_pick_row(row + 0.5, by_hand=True))
        view.set_readout(self._series_readout)
        self.series_peak_window_button.clicked.connect(self._edit_peak_window)
        self.series_fit_peak_button.clicked.connect(self._series_fit_peak)
        self.series_trace_combo.currentIndexChanged.connect(self._series_trace_kind_changed)
        self.series_trace_combo.activated.connect(self._series_show_trace)  # (chosen by the person only)

    def _series_show_trace(self, _index=None) -> None:
        """A trace the person chose is scrolled into view whole, where the map leaves it below the fold (a
        laptop window: the tab scrolls, ``SeriesScroll``); nothing moves when it is in view already."""
        QTimer.singleShot(0, self._series_scroll_to_trace)  # (after the layout of a trace just shown or resized)

    def _series_scroll_to_trace(self) -> None:
        scroll = getattr(self, "series_scroll", None)
        if scroll is not None and self.series_trace_plot.isVisible():
            scroll.ensureWidgetVisible(self.series_trace_plot, 0, 0)

    def _series_fit_peak(self) -> None:
        """Batch Export with Fitting ▸ Peaks in a window: the cyan window of the map, its peak started where the first
        frame with a peak has it — the fitted position, d and Δd/d₀ with errors the centroids cannot give."""
        series, track = self._series_map, getattr(self, "_series_track", None)
        if series is None or not hasattr(self, "_series_q"):
            return
        low, high = (float(value) for value in self._series_q)
        found = self._series_peak_position(series, track) if track is not None else np.zeros(0)
        found = found[np.isfinite(found)]
        seed = float(found[0]) if found.size else 0.5 * (low + high)
        setup = WindowSetup(window=(low, high), seeds=(seed,), curve=self._series_key or "radial",
                            curve_title=getattr(self, "_series_curve_title", "") or "")
        self.window_batch_dialog(setup, frames=self._series_batch_range())

    # -- a frame ---------------------------------------------------------------------------------------

    def _series_pick_row(self, y: float, *, move_band: bool = True, by_hand: bool = False) -> None:
        series = self._series_map
        if series is None:
            return
        row = int(np.clip(np.floor(y), 0, series.rows - 1))
        self._series_row = row
        self._series_selection_text(self.view_model.state.analysis)
        spin = self.series_frame_spin
        if getattr(self, "_series_spin_map", None) is not series:  # (the numbers of this map's rows)
            self._series_spin_map = series
            with QSignalBlocker(spin):
                spin.set_numbers(series.number(index) for index in range(series.rows))
        if spin.value() != row:
            with QSignalBlocker(spin):
                spin.setValue(row)
        if move_band:
            self.series_map_view.show_horizontal_band(row, row + 1)
        self.series_profile_plot.set_title(frame_title(series, row))
        self.series_profile_plot.title_label.setToolTip(str(series.labels[row]))
        self.series_profile_plot.set_labels(series.x_label, "Intensity")
        # One curve, named by the title: no legend — unless a signed cut may be drawn as two halves (+ and −).
        signed = series.x.size > 1 and float(np.nanmin(series.x)) < 0.0 < float(np.nanmax(series.x))
        self._series_draw_frame_curves(series, row, signed)  # (with the frames pinned: ``series_pins.py``)
        if by_hand and self.series_follow_check.isChecked():
            self._series_follow_timer.start()

    def _series_selection_text(self, analysis):
        """Compare the map selection with the displayed reduction, not a requested frame still loading."""
        series, row = self._series_map, self._series_row
        if series is None or not 0 <= row < len(getattr(series, "refs", ())):
            self.series_selection.hide()
            return
        fact = row_fact(series, row)
        count = fact.summed if fact else 1
        number = series.number(row)
        # “Map frame” [5] or “Map sum from” [11] “× 2”: the number is the box (``series_frame_spin``)
        before, _n, after = str(tr(MAP_FRAME if count == 1 else MAP_SUM)).partition("{n}")
        image = tr("No image")
        if analysis is not None:
            # Dragging the band must not scan a long series for each mouse move.
            key = str(analysis.path), analysis.frame_index
            if key != getattr(self, "_series_image_key", None):
                self._series_image_key = key
                self._series_image_row = next((i for i, ref in enumerate(series.refs)
                                               if ref and ref[1] == key[1] and str(ref[0]) == key[0]), None)
            current = self._series_image_row
            if current is None:
                image = tr("Image outside map")
            elif analysis.frame_total > 1:
                image = trf("Image sum from {n} × {count}", n=series.number(current), count=analysis.frame_total)
            else:
                image = trf("Image frame {n}", n=series.number(current))
        self.series_frame_caption.setText(before.strip())
        rest = after.replace("{count}", str(count)).strip()
        self.series_selection_label.setText(" · ".join((rest, image)) if rest else "· " + image)
        tip = frame_title(series, row)
        if fact and fact.frame_count > 1:
            tip += "\n" + trf("Frame {n} in this file uses _frame{index} in exported names.",
                               n=fact.frame_index + 1, index=f"{fact.frame_index:04d}")
        self.series_selection_label.setToolTip(tip)
        self.series_open_button.setText(trf("Show frame {n}", n=number) if count == 1 else tr("Open selection"))
        self.series_selection.show()

    def series_selection_text(self) -> str:
        """The line above the map as it reads: “Map frame 5 · Image frame 1”."""
        return " ".join(part for part in (self.series_frame_caption.text(), self.series_frame_spin.text(),
                                          self.series_selection_label.text()) if part)

    def _series_clicked(self, x: float, y: float) -> None:
        if self._series_map is None or not 0 <= y < self._series_map.rows:
            return
        left, right = self._series_extent
        if left <= x < right:
            self._series_pick_row(y, by_hand=True)

    def _series_follow_row(self) -> None:
        """Show the picked row's frame in Analyze (not while a batch reduces the frames)."""
        if self.series_follow_check.isChecked() and self._series_map is not None and not self.batch_running():
            self.open_series_row()

    def _series_readout(self, x: float, y: float) -> str:
        series = self._series_map
        if series is None or not 0 <= y < series.rows:
            return ""
        row = int(y)
        column = int(np.argmin(np.abs(series.x - x)))
        value = series.image[row, column]
        text = "—" if not np.isfinite(value) else f"{value:.4g}"
        return trf(READOUT, n=series.number(row), label=series.labels[row]) + (
            f" · {series.x_label.split(' (')[0]} = {series.x[column]:.4g} · I = {text}")

    # -- an x window, and its trace -------------------------------------------------------------------

    def _edit_peak_window(self) -> None:
        series = self._series_map
        if series is None:
            return
        kind = self.series_trace_combo.currentData() or "intensity"
        dialog = PeakWindowDialog(series, self._series_q, self, peak=kind != "intensity")
        try:
            if dialog.exec_() == QDialog.Accepted and dialog.bounds is not None:
                if series is self._series_map:
                    self._series_pick_q(*dialog.bounds)
                else:
                    self._status(tr("The map changed. Check the peak window again."), "warning")
        finally:
            dialog.deleteLater()

    def _series_pick_q(self, low: float, high: float, *, move_band: bool = True, chosen: bool = True) -> None:
        """The x window of the trace; ``chosen``: by the person (kept when the map is built again), not the
        default where the series changes most."""
        series = self._series_map
        if series is None:
            return
        low, high = sorted((float(low), float(high)))
        self._series_q = (low, high)
        self._series_q_chosen = bool(chosen)
        if move_band:
            self.series_map_view.show_vertical_band(low, high)
        self._series_redraw_trace()

    def _series_trace_kind_changed(self, _index=None) -> None:
        """Another trace: a window the person set stays; the default one moves to where this trace looks
        (``_series_default_q``)."""
        if self._series_map is not None and not getattr(self, "_series_q_chosen", False):
            window = self._series_default_q(self._series_map)
            if window != getattr(self, "_series_q", None):
                self._series_pick_q(*window, chosen=False)
                return
        self._series_redraw_trace()  # (the default peak window is said under the trace)

    def _series_default_q(self, series) -> tuple[float, float]:
        """The default x window: on the strongest peak of the first frames for a trace of its position, d, Δd/d₀ or
        width (``_series_q_early``: it was there); for the ratio of two peaks, three widths of the most prominent
        peak of all frames (``peak_window``: a ratio of areas needs the whole peak and background beside it); else,
        and when there is no such peak, where the last frames change most."""
        kind = self.series_trace_combo.currentData() or ""
        early = series.early_peak_window() if kind in FIRST_PEAK_KINDS else None
        self._series_q_early = early is not None
        if kind == "ratio":
            early = peak_window(series)
        return early or series.default_window()

    def _series_window(self) -> tuple[np.ndarray, str]:
        """``SeriesMap.trace_columns`` of the x window: ``none`` when nothing was measured in it."""
        low, high = self._series_q
        return self._series_map.trace_columns(0.5 * (low + high), 0.5 * (high - low))

    def _series_trace_values(self) -> Optional[tuple[str, np.ndarray, str]]:
        """``(kind, value of every row, what it is in English)`` of the trace chosen, or ``None`` when there is
        none (no map, no window, the change before the stages are found)."""
        series = self._series_map
        if series is None or not hasattr(self, "_series_q"):
            return None
        if self.series_trace_combo.currentData() == "ratio":
            return self._series_ratio_values()
        low, high = self._series_q
        kind = self.series_trace_combo.currentData() or "intensity"
        small = small_angle_now(self)  # (GISAXS: 2π/q in nm)
        words = (SPACING_WORDS_NM if kind == "spacing" and small else TRACE_WORDS.get(kind, "")).format(
            low=f"{low:.6g}", high=f"{high:.6g}", unit=unit_of(series.x_label))
        if kind in TIMELINE_KINDS:
            return self._series_timeline_values(kind)
        if kind == "change":
            stages = self._series_stages
            return None if stages is None else (kind, np.asarray(stages.scores[:, 0], dtype=float), words)
        if kind == "intensity":
            columns, how = self._series_window()
            if how == "nearest":
                words = TRACE_WORDS["nearest"].format(low=f"{low:.6g}", high=f"{high:.6g}", unit=unit_of(series.x_label),
                                                      x=f"{float(series.x[columns][0]):.6g}")
            return kind, series.trace(0.5 * (low + high), 0.5 * (high - low)), words
        track = track_peak(series, low, high)
        self._series_track = track
        if kind not in FIRST_PEAK_KINDS:  # (area, height: every row, near zero where there is no peak)
            return kind, dict(track.table())[kind], words
        position = self._series_peak_position(series, track)
        if kind in SPACING_KINDS:
            d = spacing(position) if along_q(series.x_label) else np.full(series.rows, np.nan)
            if kind == "spacing":
                return kind, d / 10.0 if small else d, words
            return kind, spacing_change(d).percent, words
        if kind == "fwhm":
            return kind, np.where(np.isfinite(position), track.fwhm, np.nan), words
        return kind, position, words

    def _series_peak_position(self, series, track) -> np.ndarray:
        """The centroid of every row, but NaN in the rows the line under the plot names as holding no peak
        (``rows_without_peak``: said only when other rows clearly hold one) and in frames without beam — a centroid of
        noise is no position, and Δd/d₀ is taken against the first row that has one. (Area and height keep every row:
        near zero where there is no peak, which shows when it appears.)"""
        position = np.array(track.position, dtype=float, copy=True)
        stages = getattr(self, "_series_stages", None)
        dim = ({frame.row for frame in stages.odd if getattr(frame, "dim", None) is not None}
               if stages is not None and stages.rows == series.rows else set())
        position[list(rows_without_peak(series, track, skip=dim))] = np.nan
        position[sorted(row for row in dim if 0 <= row < position.size)] = np.nan  # (no beam: no position)
        return position

    def _peak_empty_text(self, track):
        if self._series_window()[1] == "none":
            return tr(TRACE_NO_POINT)
        if np.isfinite(track.height).any():
            return ""
        maximum = int(track.valid_points.max(initial=0))
        if maximum < track.MIN_POINTS:
            return trf("No peak values. At most {n} usable points per frame. Widen the window to include at least {minimum}.",
                       n=maximum, minimum=track.MIN_POINTS)
        return tr("No peak above background in usable frames. Move the window over one peak.")

    def _series_redraw_trace(self) -> None:
        """The lower-right plot (the ratio of two windows, and αc against αi: ``series_depth.py``)."""
        if not self._series_depth_redraw():
            self._series_draw_trace()
        self._series_critical_line()

    def _series_draw_trace(self) -> None:
        """Mean intensity in the x window, or a property of its peak, against frame."""
        series = self._series_map
        if series is None or not hasattr(self, "_series_q"):
            return
        low, high = self._series_q
        centre, half = 0.5 * (low + high), 0.5 * (high - low)
        kind = self.series_trace_combo.currentData() or "intensity"
        small = small_angle_now(self)
        spacing_item = self.series_trace_combo.findData("spacing")  # named in the unit of the frames' lengths
        if spacing_item >= 0:
            self.series_trace_combo.setItemText(spacing_item, tr(SPACING_ITEM_NM if small else SPACING_ITEM))
        self.series_peak_window_button.setVisible(kind in PEAK_NAMES or kind == "intensity")  # (the x window's traces)
        self.series_fit_peak_button.setVisible(kind in PEAK_NAMES and along_q(series.x_label))  # (a window in Å⁻¹)
        default = kind in PEAK_NAMES and not getattr(self, "_series_q_chosen", False)
        early = kind in FIRST_PEAK_KINDS and getattr(self, "_series_q_early", False)
        lines = [tr(PEAK_WINDOW_FIRST if early else PEAK_WINDOW_DEFAULT)] if default else []
        saturated = saturated_rows(series, low, high) if kind in PEAK_NAMES or kind == "intensity" else []
        if saturated:
            numbers = series.numbers
            lines.append(trf(SATURATED_TRACE if len(saturated) > 1 else SATURATED_TRACE_ONE, n=len(saturated),
                             frames=frame_runs(numbers[row] for row in saturated)))
        self.series_trace_hint.setText("\n".join(lines))
        self.series_trace_hint.setVisible(bool(lines))
        self.series_trace_plot.title_label.setToolTip("")  # (the change and the timeline say what they are)
        self.series_trace_plot.more_button.setToolTip(tr("Log axes and trace exports"))
        if kind in TIMELINE_KINDS and self._draw_timeline_trace(kind):
            return
        few = series.rows < STAGES_LEAST_FRAMES  # no stages are looked for in so short a map
        columns, how = self._series_window()
        empty = TRACE_NO_POINT if kind != "change" and how == "none" else ""  # nothing measured there: no value
        self.series_trace_plot.set_empty_text(empty if kind != "change" else CHANGE_FEW if few else CHANGE_EMPTY)
        if kind == "change" and self._draw_change_trace():
            return
        if kind in SPACING_KINDS and not along_q(series.x_label):
            self.series_trace_plot.set_empty_text(trf(SPACING_NEEDS_Q, axis=series.x_label.split(" (")[0]))
            self.series_trace_plot.set_curves([])
            self.series_trace_hint.clear()  # (no line of an earlier trace under an empty plot)
            self.series_trace_hint.hide()
            return
        found = self._series_trace_values()
        if found is None:
            return
        _kind, values, _words = found
        if kind in SPACING_KINDS:
            lines.extend(self._series_spacing_lines(series))
            self.series_trace_hint.setText("\n".join(lines))
            self.series_trace_hint.setVisible(bool(lines))
        axis = self._series_axis_values(series)
        frame_axis = self._series_axis_label(series)
        name = series.x_label.split(" (")[0]
        if kind == "intensity" and how == "nearest":  # a window between two merged bins: the point nearest to it
            self.series_trace_plot.set_title(trf(TRACE_NEAREST, axis=name, x=f"{float(series.x[columns][0]):.4g}"))
            self.series_trace_plot.set_labels(frame_axis, "Intensity")
            legend = f"{float(series.x[columns][0]):.4g}"
        elif kind == "intensity":
            self.series_trace_plot.set_title(trf(TRACE_INTENSITY, axis=name, centre=f"{centre:.3g}", half=f"{half:.1g}"))
            self.series_trace_plot.set_labels(frame_axis, "Intensity")
            legend = f"{centre:.4g}"
        else:
            template = (TRACE_PEAK if getattr(self, "_series_q_chosen", False)
                        else TRACE_PEAK_FIRST if kind in FIRST_PEAK_KINDS and getattr(self, "_series_q_early", False)
                        else TRACE_PEAK_LATE)
            title = trf(template, low=f"{low:.4g}", high=f"{high:.4g}", n=int(np.isfinite(values).sum()),
                        total=series.rows)
            self.series_trace_plot.set_title(title)
            label = SPACING_LABEL_NM if kind == "spacing" and small else PEAK_LABELS[kind]
            self.series_trace_plot.set_labels(frame_axis, label.format(unit=unit_of(series.x_label)).strip())
            empty = self._peak_empty_text(self._series_track)
            if empty:
                self.series_trace_plot.set_empty_text(empty)
                self.series_trace_plot.set_curves([])
                return
            self.series_trace_plot.title_label.setToolTip(trf(
                "Straight background through the mean of {n} usable points at each end. "
                "Edges on a peak can reduce its measured height.", n=self._series_track.edge_points))
            legend = SPACING_NAME_NM if kind == "spacing" and small else PEAK_NAMES[kind]
            self._series_say_missed(series, lines)
        if how == "none":  # nothing measured in the window: no curve (nor a legend of one), the sentence says why
            self.series_trace_plot.set_curves([])
            return
        # A row that sums fewer frames than the others is no point of the line: drawn apart, and named. A row without
        # a value of the logged quantity on the axis is no point at all.
        placed = np.isfinite(axis)
        short = series.short_rows & placed
        whole = ~series.short_rows & placed
        # (one point alone draws no line: a dot)
        regular = np.asarray(values)[whole]
        # A peak visible in isolated frames has no line segment. Show the measured points without bridging gaps.
        points = (len(regular) == 1 or (kind in PEAK_NAMES and not np.isfinite(regular).all())
                  or self._series_points_only())
        curves, markers = [(legend, axis[whole], regular)], [points]
        labels = np.asarray(series.labels, dtype=object)
        names = [labels[whole]]  # the hover reads the frame's value and file, not the cursor's position
        if short.any():
            last = int(np.flatnonzero(short)[-1])
            curves.append((sum_note(row_fact(series, last)), axis[short], np.asarray(values)[short]))
            markers.append("x")
            names.append(labels[short])
        self._series_whole_frames(axis)
        self.series_trace_plot.set_curves(curves, markers=markers, read_points=True, point_names=names)
        if self._series_back_and_forth(series):
            self._series_mark_direction(axis[whole], regular)

    def _series_spacing_lines(self, series) -> list[str]:
        """Under a trace of d: Δd/d₀'s reference, and what else moves a peak at grazing incidence."""
        lines = []
        if self.series_trace_combo.currentData() == "strain":
            change = spacing_change(spacing(self._series_peak_position(series, self._series_track)))
            if change.reference >= 0:
                d0 = f"{change.d0 / 10.0:.5g} nm" if small_angle_now(self) else f"{change.d0:.5g} Å"
                lines.append(trf(STRAIN_REFERENCE, frame=series.numbers[change.reference], d0=d0))
        correction = getattr(getattr(self, "_series_run", None), "series", None)
        if correction is not None and getattr(correction, "align_distance", False):  # (the height: corrected)
            return lines + [trf(SPACING_ALIGNED, q=f"{correction.reference_q:.4f}")]
        caveat = grazing_note(series.facts, distance_now(self))
        return lines + [caveat] if caveat else lines

    def _series_say_missed(self, series, lines: list) -> None:
        """Above the plots, in place of the sentence on the default window: the frames whose window holds no peak
        while others' does (frames without beam not counted)."""
        stages = getattr(self, "_series_stages", None)
        dim = ({frame.row for frame in stages.odd if getattr(frame, "dim", None) is not None}
               if stages is not None and stages.rows == series.rows else set())
        missed = rows_without_peak(series, self._series_track, skip=dim)
        if not missed:
            return
        numbers = series.numbers
        note = trf(PEAK_MISSED, frames=frame_runs(numbers[row] for row in missed))
        shown = [note, *(line for line in lines if line not in (tr(PEAK_WINDOW_DEFAULT), tr(PEAK_WINDOW_FIRST)))]
        self.series_trace_hint.setText("\n".join(shown))
        self.series_trace_hint.setVisible(True)

    def _series_whole_frames(self, axis) -> None:
        """The trace's frame axis has ticks at whole frames only (never “frame 1.5”); seconds: as they fall."""
        bottom = self.series_trace_plot.plot.getAxis("bottom")
        series = self._series_map
        if series is None or self._series_axis_kind(series) != "frame" or not len(axis):
            bottom.setTickSpacing()
            return
        major = nice_step(float(axis[-1] - axis[0]) + 1.0)
        bottom.setTickSpacing(major=major, minor=max(1, major // 5))


__all__ = ["FOLLOW_MS", "SeriesPickMixin", "unit_of"]

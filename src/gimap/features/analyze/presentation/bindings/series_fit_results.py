"""Browse actual batch fit outcomes in Series without opening exported files."""

from __future__ import annotations

from collections import Counter

import math
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QSignalBlocker, QTimer, Qt
from PyQt5.QtWidgets import QFileDialog, QTableWidgetItem

from src.gimap.app.presentation.components.curve_plot import LineStyle
from src.gimap.app.presentation.components.curve_plot_parts import Marker
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import format_number

from ...application import FIT_NONE, FIT_NUMBERS, FrameFitPreview
from ...application.batch_gisaxs_numbers import found_numbers, numbers_state
from ...application.fit_trend import (is_change, is_spacing, peak_name, spacing_error_name, spacing_unit, stands_out_in,
                                      trend_keys, trend_values, weak_rows)
from ...domain import GISAXS, GIWAXS
from ..batch_texts import model_value_text, spacing_text
from ..series_texts import grazing_note, grazing_text
from ..texts import message_text, note_text
from .series_pick import distance_now

TABLE_FILTER = "CSV (*.csv)"
RENDER_EVERY_MS = 250
"""While a batch runs the table is redrawn at most this often, and never more than a fifth of the time (``_render_wait``)."""

HORIZON_COLOUR, BRIGHTEST_COLOUR, BELOW_COLOUR, CRITICAL_COLOUR = "#94a3b8", "#a855f7", "#f97316", "#14b8a6"
"""The guides of a vertical cut (sample horizon, brightest diffuse row, the same at or below the horizon, the film's
αc): mid tones that read on the light and the dark plot background alike."""
NUMBERS_SUMMARY = "{state}: {done}/{total} frames · {found} with numbers · {empty} without · {failed} failed"
NUMBERS_CHECK = ("{count} to check: the brightest diffuse row lies below the sample horizon, so αi or the beam centre "
                 "is likely off (Geometry)")
"""Batch Export ▸ Numbers without a model: nothing is fitted; a frame has numbers or has none (``found_numbers``)."""
CHANGE_NOTE = "Δd/d₀ against frame {frame}, the first fitted (d₀ = {d0} Å)."
CHANGE_BARS = "Bars: 1σ of the fitted centres, d₀'s included; a change smaller than its bar is not resolved."
ERROR_NOTE = "Bars: 1σ of the fit."
WEAK_POINTS = "not significant (area < 3σ)"
WEAK_NOTE = "Hollow: {n} frames in which the peak does not stand out (area < 3σ): not measurements, without bars."
ALIGNED_NOTE = ("Detector distance aligned in every frame to the reference peak at {q} Å⁻¹ (In-situ corrections "
                "(reference peak)).")


def _render_wait(last_s: float) -> int:
    """Milliseconds until the next redraw while a batch runs: ``RENDER_EVERY_MS``, or four times the last redraw when
    that took longer (the interface keeps at least four fifths of its time for the user)."""
    return max(RENDER_EVERY_MS, int(4000 * last_s))


def _row_key(entry) -> tuple:
    """What a row shows: a row whose key has not changed is not drawn again."""
    return (entry.label, entry.number, entry.ok, str(entry.note), entry.ref, repr(entry.values), repr(entry.intervals))


def bar_cap(x) -> float:
    """The width of an error bar's cap: 15 % of the median step between the frames, at most 3 % of their span (a hold
    of close frames neither hides the caps nor makes the others wide)."""
    x = np.unique(np.asarray(x, dtype=float))
    steps = np.diff(x)
    steps = steps[steps > 0]
    if not steps.size:
        return 0.0
    return min(0.15 * float(np.median(steps)), 0.03 * float(x[-1] - x[0]))


PEAK_NUMBER = re.compile(r"^peak \d+")
AREA_UNIT = " (intensity × Å⁻¹)"
"""A peak's area: its height in the units of I(q) times its width in Å⁻¹."""


SHARE_COLUMNS = ("fraction parallel", "fraction perpendicular", "fraction random")
"""The shares of a ring with two directions, whose systematic range the trend's table adds as f's."""
COLUMN_WORDS = {
    "f measured": "Hermans f, measured", "f sys low": "Hermans f, lowest with other settings",
    "f sys high": "Hermans f, highest with other settings", "f_iso": "Hermans f of an isotropic ring",
    "rDoC": "relative degree of crystallinity (rDoC)", "rDoC filled": "rDoC with the unmeasured χ filled by the fit",
    "filled share": "share of the filled rDoC the fit supplies", "unmeasured chi (deg)": "χ not measured (°)",
    "f pole model": "Hermans f of the pole-figure model", "oriented fraction": "share of oriented crystals",
    "FWHM (deg)": "spread of the orientation, FWHM (°)", "direction (deg)": "direction of the orientation, χ₀ (°)",
    "chi2_red": "reduced χ²", "fraction parallel": "share oriented along the normal",
    "fraction perpendicular": "share oriented in the plane", "fraction random": "share without orientation",
    "fraction parallel sys low": "share oriented along the normal, lowest with other settings",
    "fraction parallel sys high": "share oriented along the normal, highest with other settings",
    "fraction perpendicular sys low": "share oriented in the plane, lowest with other settings",
    "fraction perpendicular sys high": "share oriented in the plane, highest with other settings",
    "fraction random sys low": "share without orientation, lowest with other settings",
    "fraction random sys high": "share without orientation, highest with other settings",
    "alpha_i (deg)": "incidence angle αi (°)", "exposure (s)": "exposure time (s)",
}
"""The columns of a batch fit (the orientation of a ring, the GISAXS numbers) in words, as the parameter list, the
trend's axis and the table's header show them; the files keep the keys."""


def parameter_label(column: str) -> str:
    """Table keys are scientific data; explicitly label length parameters and reciprocal units."""
    if column in COLUMN_WORDS:
        return tr(COLUMN_WORDS[column])
    if is_change(column):
        return f"{peak_name(column)} Δd/d₀ (%)"
    text = column.replace("(1/A)", "(Å⁻¹)").replace(" (A)", " (Å)").replace("2pi/q", "2π/q")
    if column.split()[-1:] and column.split()[-1] in ("R", "D", "h"):
        text += " (nm)"
    if PEAK_NUMBER.match(column) and (column.endswith(" area") or column.endswith(" area in window")):
        text += AREA_UNIT
    return {"chi2": "χ²ᵣ", "log rmse": "log RMSE"}.get(text, text)  # the reduced χ² of Predict parameters


def located(label: str, rows) -> str:
    """``peak 2 area`` → ``peak 2 (q ≈ 1.000 Å⁻¹) area``: where the peak is, the median of its fitted centres in
    ``rows`` (the values of the frames fitted), so that a trace names its peak; a peak that moves (its centres span
    more than ``MOVES_SHARE`` of their median, 5th to 95th percentile) by that span:
    ``peak 1 (q 0.022–0.058 Å⁻¹)``."""
    match = PEAK_NUMBER.match(label)
    if not match:
        return label
    rows = [row for row in rows if row]
    key = f"{match.group(0)} q (1/A)"
    values = [row.get(key) for row in rows]
    finite = [isinstance(value, (int, float, np.number)) and math.isfinite(value) for value in values]
    weak = weak_rows(rows, key)
    faint = [False] * len(rows) if weak is None else [bool(value) for value in weak]
    centres = [float(value) for value, ok, low in zip(values, finite, faint) if ok and not low]
    if not centres:  # (no frame in which the peak stands out: all its centres; noise fits wander)
        centres = [float(value) for value, ok in zip(values, finite) if ok]
    if not centres:
        return label
    middle = float(np.median(centres))
    low, high = (float(value) for value in np.percentile(centres, [5, 95]))
    if middle > 0 and high - low > MOVES_SHARE * middle:
        return f"{match.group(0)} (q {low:.3g}–{high:.3g} Å⁻¹){label[match.end():]}"
    return f"{match.group(0)} (q ≈ {middle:.4g} Å⁻¹){label[match.end():]}"


MOVES_SHARE = 0.1
"""A peak whose fitted centres span more than this share of their median is named by that span, not by one q."""
PEAK_WORDS = re.compile(r"^peak (\d+)( \(q [^)]*\))? (.+)$")


def peak_words(label: str) -> str:
    """A peak's label (``located``) in the interface language: ``peak 2 (q ≈ 1.000 Å⁻¹) area (intensity × Å⁻¹)`` →
    ``峰 2 (q ≈ 1.000 Å⁻¹) 面积 (强度 × Å⁻¹)``; symbols and units stay as they are."""
    match = PEAK_WORDS.match(label)
    if not match:
        return label
    return f"{trf('peak {n}', n=match.group(1))}{match.group(2) or ''} {tr(match.group(3))}"


def _cell_text(column, value, row, interval=None) -> str:
    if column == "note":
        return note_text(value)
    if not isinstance(value, (int, float, np.number)):
        return str(value if value is not None else "")
    if column == "points":
        return str(value)
    if interval is not None:
        return model_value_text(value, interval)
    if column.endswith(" err"):
        error = value
    elif is_spacing(column):
        target = peak_name(column)
        return spacing_text(value, row.get(target + " q (1/A)"), row.get(target + " q err"), value_only=True)
    else:
        error = row.get(column.removesuffix(" (1/A)") + " err")
    return format_number(value, error, value_only=True)


class SeriesFitResultsMixin:
    def _connect_series_fit_results(self) -> None:
        self._series_fit_run = None
        self._series_fit_entries = []
        self._series_fit_follow = True
        self._series_fit_finished = False
        self._series_fit_pick_epoch = 0
        self._series_fit_timer = QTimer(self)
        self._series_fit_timer.setSingleShot(True)
        self._series_fit_timer.setInterval(RENDER_EVERY_MS)
        self._series_fit_painted = None  # (columns, the key of every row drawn): rows that did not change are kept
        self._series_fit_sized = 0  # rows when the columns were last fitted to their contents
        self._series_fit_render_s = 0.0
        self._series_fit_timer.timeout.connect(self._series_fit_render)
        self.series_fit_table.currentCellChanged.connect(self._series_fit_selected)
        self.series_fit_parameter.currentIndexChanged.connect(lambda _index: self._series_fit_draw_trend())
        self.series_fit_trend_plot.saveFigureRequested.connect(  # (named after the batch, in its folder)
            lambda: self.save_plot(self.series_fit_trend_plot, f"fit_{self._series_fit_trend_name()}",
                                   **self._series_fit_target()))
        self.series_fit_trend_plot.saveDataRequested.connect(lambda: self.save_series_fit_trend())
        self._connect_trend_fit()

    def _series_fit_start(self, run) -> None:
        if run.choices.fit == FIT_NONE:
            return
        self.view_model.release_batch_previews(self._series_fit_run)
        self._series_fit_timer.stop()
        self._series_fit_run = run
        self._series_fit_entries = []
        self._series_fit_follow = True
        self._series_fit_finished = False
        self.series_fit_results.show()
        self.series_fit_table.clearContents()
        self.series_fit_table.setRowCount(0)
        self._series_fit_painted, self._series_fit_sized, self._series_fit_render_s = None, 0, 0.0
        self.series_fit_plot.set_curves([])
        self.series_fit_trend_plot.set_curves([])
        self.series_fit_trend_note.hide()
        self.series_fit_note.setText("")
        self._series_fit_render()

    def _series_fit_changed(self, *, finished: bool = False) -> None:
        if self._series_fit_run is None or self._series_fit_run is not self._batch_run:
            return  # another run, or Clear while workers still finish their files
        self._series_fit_finished = bool(finished)
        if finished:
            self._series_fit_timer.stop()
            self._series_fit_render()
        elif not self._series_fit_timer.isActive():
            self._series_fit_timer.start(_render_wait(self._series_fit_render_s))

    def _reset_series_fit(self) -> None:
        self._series_fit_timer.stop()
        self.tasks.cancel("fit-preview")
        self._series_fit_pick_epoch += 1
        self.view_model.release_batch_previews(self._series_fit_run)
        self._series_fit_run = None
        self._series_fit_entries = []
        self.series_fit_results.hide()
        self.series_fit_table.setRowCount(0)
        self._series_fit_painted, self._series_fit_sized, self._series_fit_render_s = None, 0, 0.0
        self.series_fit_plot.set_curves([])
        self.series_fit_trend_plot.set_curves([])
        self.series_fit_trend_note.hide()

    def _series_fit_render(self) -> None:
        run = self._series_fit_run
        if run is None:
            self._series_fit_painted = None
            return
        started = time.perf_counter()
        table = self.series_fit_table
        current = table.currentRow()
        picked = ((self._series_fit_entries[current].ref, self._series_fit_entries[current].number)
                  if 0 <= current < len(self._series_fit_entries) else None)
        entries = list(run.fit_previews)
        known = {entry.label for entry in entries}
        for failed in run.failed:
            if failed["frame"] not in known:
                entries.append(FrameFitPreview(str(failed["frame"]), None, (Path(failed.get("file") or "."), 0), False,
                                               {"frame": failed["frame"], "note": failed["why"]}, note=failed["why"]))
        entries.sort(key=lambda entry: entry.number if entry.number is not None else math.inf)
        self._series_fit_entries = entries
        columns = run.fit_table.columns() if run.fit_table is not None else ["frame", "note"]
        columns = ["frame", "state", *[column for column in columns if column != "frame"]]
        labels = {"frame": tr("Frame"), "state": tr("State"), "halves": tr("Halves"), "points": tr("Points"),
                  "model": tr("Model"), "probability": tr("Probability"), "note": tr("Note")}
        numbers = run.choices.fit == FIT_NUMBERS  # (the numbers without a model fit nothing)
        painted = self._series_fit_painted
        kept = painted[1] if painted is not None and painted[0] == columns else []
        keys = [_row_key(entry) for entry in entries]
        files = Counter(entry.ref[0] for entry in entries)  # (a file of one frame: its name alone, no "Frame 1")
        with QSignalBlocker(table):
            table.setUpdatesEnabled(False)
            try:
                if not kept:
                    table.setColumnCount(len(columns))
                    table.setHorizontalHeaderLabels([labels.get(column, peak_words(parameter_label(column)))
                                                     for column in columns])
                table.setRowCount(len(entries))
                for row, entry in enumerate(entries):
                    if row < len(kept) and kept[row] == keys[row]:
                        continue  # drawn already, unchanged (a long batch adds rows; it does not redraw them all)
                    for index, column in enumerate(columns):
                        done = numbers_state(entry.values) if numbers else (
                            "Not significant" if stands_out_in(entry.values) is False else "Fitted")
                        value = tr(done if entry.ok else "Failed") if column == "state" else entry.values.get(column, "")
                        if column == "halves":
                            value = tr({"mean": "Mean of both halves", "positive": "q > 0 half", "negative": "q < 0 half"}.get(value, value))
                        text = _cell_text(column, value, entry.values, entry.intervals.get(column))
                        item = QTableWidgetItem(text)
                        several = files[entry.ref[0]] > 1 or entry.ref[1] > 0
                        tip = (trf("{file}\nFrame {n}", file=entry.ref[0], n=entry.ref[1] + 1) if several
                               else str(entry.ref[0]))
                        item.setToolTip(tip if column == "frame" else text)
                        if column == "state" and not entry.ok:
                            item.setData(Qt.UserRole, "failed")
                        table.setItem(row, index, item)
                if not kept or self._series_fit_finished or len(entries) >= 2 * max(1, self._series_fit_sized):
                    table.resizeColumnsToContents()
                    # Long source names and reasons can be copied whole without widening the panel.
                    for index in range(len(columns)):
                        table.setColumnWidth(index, min(260, table.columnWidth(index)))
                    self._series_fit_sized = len(entries)
            finally:
                table.setUpdatesEnabled(True)
            wanted = next((index for index, entry in enumerate(entries) if (entry.ref, entry.number) == picked), -1)
            if self._series_fit_follow or wanted < 0:
                wanted = len(entries) - 1
            if wanted >= 0:
                table.setCurrentCell(wanted, 0)
        self._series_fit_painted = (columns, keys)
        fitted = sum(entry.ok for entry in entries)
        state = tr("Stopped" if run.stopped else "Complete" if self._series_fit_finished else "Running")
        if numbers:
            found = sum(entry.ok and found_numbers(entry.values) for entry in entries)
            check = sum(bool(entry.values.get("below_horizon")) for entry in entries)
            self.series_fit_summary.setText(trf(NUMBERS_SUMMARY, state=state, done=len(entries), total=run.requested,
                                               found=found, empty=fitted - found, failed=len(entries) - fitted)
                                           + ("\n" + trf(NUMBERS_CHECK, count=check) if check else ""))
        else:
            self.series_fit_summary.setText(trf("{state}: {done}/{total} frames · {fitted} fitted · {failed} failed",
                                               state=state, done=len(entries), total=run.requested, fitted=fitted,
                                               failed=len(entries) - fitted))
        if self._series_fit_follow and wanted >= 0:
            table.scrollToItem(table.item(wanted, 0))
        self._series_fit_parameters(columns)
        self._series_fit_draw_selected()
        self._series_fit_render_s = time.perf_counter() - started

    def _series_fit_selected(self, row: int, *_previous) -> None:
        if row < 0:
            return
        self._series_fit_follow = False
        self._series_fit_draw_selected()

    def _series_fit_draw_selected(self) -> None:
        row = self.series_fit_table.currentRow()
        plot = self.series_fit_plot
        if not 0 <= row < len(self._series_fit_entries):
            plot.set_curves([])
            plot.set_empty_text(tr("Fits appear here as each frame finishes."))
            return
        entry = self._series_fit_entries[row]
        self._series_fit_pick_epoch += 1
        epoch, run = self._series_fit_pick_epoch, self._series_fit_run
        self.tasks.cancel("fit-preview")
        if entry.cache_key is not None:
            plot.set_curves([])
            plot.set_empty_text(tr("Loading fitted points…"))
            plot.set_title(entry.label)
            self.series_fit_note.setText(tr("Loading fitted points…"))

            def show(curves):
                if self._series_fit_run is run and self._series_fit_pick_epoch == epoch:
                    self._series_fit_draw_curves(entry, curves)

            def failed(message, _details):
                if self._series_fit_run is run and self._series_fit_pick_epoch == epoch:
                    note = trf("Could not load this fit preview: {error}", error=message)
                    self.series_fit_note.setText(note)
                    plot.set_empty_text(note)

            self.tasks.submit("fit-preview", lambda: self.view_model.batch_preview_curves(run, entry),
                              on_done=show, on_error=failed)
            return
        self._series_fit_draw_curves(entry, entry.curves)

    def _series_fit_draw_curves(self, entry, previews) -> None:
        plot = self.series_fit_plot
        plot.set_title(entry.label)
        run = self._series_fit_run
        numbers = run is not None and run.choices.fit == FIT_NUMBERS
        self.series_fit_tabs.setTabText(0, tr("Vertical cut" if numbers else "Fit curve"))
        if numbers:  # the vertical cut d⊥ was read from
            plot.set_curves([(tr("Vertical cut"), curve.x, curve.observed) for curve in previews],
                            markers=[True] * len(previews))
            plot.plot.setLabel("bottom", "αf (°)")
            plot.plot.setLabel("left", tr("Intensity"))
            if previews:
                self._series_numbers_guides(entry.values)
            note = tr(entry.note) if entry.note else ""
            if not previews:
                plot.set_empty_text(note or tr("No vertical cut for this frame."))
            self.series_fit_note.setText(note)
            return
        curves, markers = [], []
        for curve in previews:
            if curve.observed.size == curve.x.size:
                curves.append((tr("Points fitted") + (f" · {curve.name}" if len(previews) > 1 else ""), curve.x, curve.observed))
                markers.append(True)
            curves.append((tr("Fit") + f" · {curve.name}", curve.x, curve.fitted))
            markers.append(False)
        plot.set_curves(curves, markers=markers)
        pole = "f measured" in entry.values  # (an orientation fit: the pole figure of the frame's ring)
        plot.plot.setLabel("bottom", "χ (°)" if pole else "|q| (Å⁻¹)")
        plot.plot.setLabel("left", tr("N(χ) ∝ crystallites per degree") if pole else tr("Intensity"))
        note = tr(entry.note) if entry.note else ""
        if not entry.ok:
            plot.set_empty_text(note or tr("No fitted curve for this frame."))
        else:
            used = entry.values.get("halves") or ""
            halves = tr({"mean": "Mean of both halves", "positive": "q > 0 half", "negative": "q < 0 half"}.get(used, used))
            if halves:
                note = trf("{halves} · {points} points fitted · q in Å⁻¹; sizes in nm", halves=halves,
                           points=entry.values.get("points", "")) + (f" · {note}" if note else "")
            if previews and all(not curve.observed.size for curve in previews):
                note += " " + tr("Model only: the fit did not return its observed points.")
        self.series_fit_note.setText(note)

    def _series_numbers_guides(self, values) -> None:
        """Where the vertical cut is read: the sample horizon (αf = 0), the brightest diffuse row (the Yoneda band
        when it lies above the horizon) and the film's αc when it is set, so a frame to check shows why."""
        plot = self.series_fit_plot
        guides = [(0.0, tr("sample horizon"), HORIZON_COLOUR, Qt.DashLine)]
        brightest = _finite(values.get("brightest_row_deg"))
        if brightest is not None:
            guides.append((brightest, tr("brightest row"), BELOW_COLOUR if brightest <= 0 else BRIGHTEST_COLOUR,
                           Qt.SolidLine))
        critical = _finite(values.get("film ac (deg)"))
        if critical is not None:
            guides.append((critical, "αc", CRITICAL_COLOUR, Qt.DotLine))
        for position, (angle, label, colour, style) in enumerate(guides):
            line = pg.InfiniteLine(pos=angle, angle=90, movable=False, pen=pg.mkPen(colour, width=1, style=style),
                                   label=label, labelOpts={"position": 0.92 - 0.1 * position, "color": colour})
            plot.plot.addItem(line, ignoreBounds=True)
            plot.add_extra(line)

    def _series_fit_parameters(self, columns) -> None:
        combo = self.series_fit_parameter
        picked = combo.currentData()
        available = []
        for column in columns:
            if column in ("frame", "state", "points") or column.endswith(" err"):
                continue
            if any(isinstance(entry.values.get(column), (int, float, np.number)) and
                   np.isfinite(float(entry.values[column])) for entry in self._series_fit_entries):
                available.append(column)
        available = trend_keys(available)  # (each spacing d also as its change Δd/d₀)
        with QSignalBlocker(combo):
            combo.clear()
            rows = [entry.values for entry in self._series_fit_entries if entry.ok]
            for column in available:
                combo.addItem(peak_words(located(parameter_label(column), rows)), column)
            if picked in available:
                combo.setCurrentIndex(available.index(picked))
        self._series_fit_draw_trend()

    def _series_fit_draw_trend(self) -> None:
        key = self.series_fit_parameter.currentData()
        plot = self.series_fit_trend_plot
        if key is None:
            plot.set_curves([])
            plot.set_empty_text(tr("No fitted parameter values yet."))
            self.series_fit_trend_note.hide()
            return
        entries = self._series_fit_entries
        x, x_label = self._series_fit_trend_x(entries)
        found = trend_values([entry.values if entry.ok else None for entry in entries], key)
        weak = found.weak if found.weak is not None else np.zeros(np.shape(found.values), dtype=bool)
        y = np.where(weak, np.nan, found.values)  # (a peak that does not stand out: hollow, no bar, not fitted)
        label = peak_words(located(parameter_label(key), [entry.values for entry in entries if entry.ok]))
        fitted = self._series_trend_fit(entries, key, x, y, label)  # Fit trend, when it is open
        curves, styles, markers = [(label, x, y)], [None], [True]
        shown_weak = weak & np.isfinite(found.values) & np.isfinite(x)
        if shown_weak.any():
            curves.append((tr(WEAK_POINTS), x[shown_weak], found.values[shown_weak]))
            styles.append(None)
            markers.append(Marker("o", 6.0, hollow=True))
        if fitted is not None:
            curves.append((fitted[2], fitted[0], fitted[1]))
            styles.append(LineStyle(width=1.8, style=Qt.DashLine, z=1.0))
            markers.append(False)
        plot.set_curves(curves, markers=markers, line_styles=styles)
        plot.set_title("")  # (the left axis names the parameter: a figure says it once)
        plot.plot.setLabel("bottom", x_label)
        plot.plot.setLabel("left", label)
        lines = []
        errors = found.errors
        barred = np.isfinite(x) & np.isfinite(y)
        barred &= (np.isfinite(errors) & (errors > 0)) if errors is not None else False  # (the reference: 0, no bar)
        if np.any(barred):
            plot.add_error_bars(x[barred], y[barred], errors[barred],
                                beam=bar_cap(x[np.isfinite(x) & np.isfinite(y)]))  # (the frames drawn)
        if is_change(key) and found.reference >= 0:
            entry = entries[found.reference]
            d0_error = found.d0_error if found.d0_error is not None and math.isfinite(found.d0_error) else None
            lines.append(trf(CHANGE_NOTE, frame=entry.number if entry.number is not None else entry.label,
                             d0=format_number(found.d0, d0_error)))
            if np.any(barred):
                lines.append(tr(CHANGE_BARS))
        elif np.any(barred):
            lines.append(tr(ERROR_NOTE))
        if shown_weak.any():
            lines.append(trf(WEAK_NOTE, n=int(shown_weak.sum())))
        if is_change(key) or is_spacing(key) or str(key).endswith(" q (1/A)"):
            lines.extend(self._series_fit_spacing_caveat())
        self.series_fit_trend_note.setText("\n".join(lines))
        self.series_fit_trend_note.setVisible(bool(lines))

    def _series_fit_spacing_caveat(self) -> list[str]:
        """What else moves a peak in grazing incidence, unless the run aligned the distance to a reference peak."""
        series = getattr(self._series_fit_run, "series", None)
        if series is not None and getattr(series, "align_distance", False):
            return [trf(ALIGNED_NOTE, q=f"{series.reference_q:.4g}")]
        meta = getattr(self._series_fit_run, "first_metadata", None)
        if meta:  # the batch's own geometry
            if meta.get("measurement") not in (GISAXS, GIWAXS):
                return []
            geometry = meta.get("geometry") or {}
            preview = (meta.get("geometry_resolution") or {}).get("incidence_preview")
            return [grazing_text(None if preview else geometry.get("incidence_deg"), geometry.get("distance_m"))]
        facts = getattr(getattr(self, "_series_map", None), "facts", ()) or ()  # (before its first frame is done)
        caveat = grazing_note(facts, distance_now(self))
        return [caveat] if caveat else []

    def _series_fit_trend_x(self, entries) -> tuple[np.ndarray, str]:
        """The x of the Parameter trend and its title: the Series axis (Xc(T), q(t) …), else frame numbers."""
        along = self._series_fit_axis(entries)
        if along is not None:
            return along
        numbers = [entry.number if entry.number is not None else index + 1 for index, entry in enumerate(entries)]
        return np.asarray(numbers, dtype=float), tr("Frame number")

    def _series_fit_target(self) -> dict:
        """Where a figure or table of the trend goes: the batch's folder and name (``{}`` without a batch)."""
        run = getattr(self, "_series_fit_run", None)
        if run is None or not getattr(run, "stem", ""):
            return {}
        return {"stem": str(run.stem), "folder": Path(run.destination)}

    def _series_fit_trend_name(self) -> str:
        key = str(self.series_fit_parameter.currentData() or "trend")
        return re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_") or "trend"

    def save_series_fit_trend(self, path: Optional[Path] = None) -> Optional[Path]:
        """The parameter of the Parameter trend at every frame (with its error when the fit gives one) as a table."""
        key, entries = self.series_fit_parameter.currentData(), self._series_fit_entries
        if key is None or not entries:
            self._status(tr("No fitted parameter values yet."), "warning")
            return None
        if path is None:
            target = self._series_fit_target()
            folder = target.get("folder") or self.export_target() or Path(self._last_folder or ".")
            stem = f"{target['stem']}_" if target else ""
            chosen, _ = QFileDialog.getSaveFileName(self, tr("Save the Parameter Trend"),
                                                    str(folder / f"{stem}fit_{self._series_fit_trend_name()}.csv"),
                                                    TABLE_FILTER)
            if not chosen:
                return None
            path = Path(chosen)
        x, _title = self._series_fit_trend_x(entries)
        along, axis = self._series_fit_axis(entries), self._batch_frame_axis()
        found = trend_values([entry.values if entry.ok else None for entry in entries], key)
        name = f"{peak_name(key)} dd/d0 (%)" if is_change(key) else str(key)
        error_name = (f"{peak_name(key)} dd/d0 err (%)" if is_change(key) else spacing_error_name(key)
                      if is_spacing(key) else found.error_column)  # (as in the batch's peak table)
        ranged = (("f sys low", "f sys high") if key == "f measured" else
                  (f"{key} sys low", f"{key} sys high") if key in SHARE_COLUMNS else ())
        extra = [column for column in ranged if any(column in entry.values for entry in entries)]
        x_column = axis.column if along is not None and axis is not None else "x"
        fitted = self._trend_fit_column(x)  # Fit trend's model at each frame in its range
        columns = ["frame", "frame number", *([x_column] if along is not None else []), name,
                   *([error_name] if found.errors is not None else []), *extra,
                   *(["fit"] if fitted is not None else [])]
        rows = []
        for index, entry in enumerate(entries):
            cells = [entry.label, entry.number if entry.number is not None else index + 1]
            if along is not None:
                cells.append(float(x[index]))
            cells.append(float(found.values[index]))
            if found.errors is not None:
                cells.append(float(found.errors[index]))
            for column in extra:
                value = entry.values.get(column, math.nan) if entry.ok else math.nan
                cells.append(value if isinstance(value, (int, float, np.number)) else math.nan)
            if fitted is not None:
                cells.append(float(fitted[index]))
            rows.append(cells)
        comments = ["GIMaP Analyze batch fit: one parameter of every frame (Results: batch fitting, Parameter trend)",
                    "frame number: the place of the frame among the listed frames, counted from 1"]
        if is_change(key) and found.reference >= 0:
            reference = entries[found.reference]
            known = found.d0_error is not None and math.isfinite(found.d0_error)
            comments.append(f"dd/d0 = 100 (d/d0 - 1) against frame {reference.label}, the first fitted: d0 = "
                            f"{found.d0:.6g}" + (f" +- {found.d0_error:.2g}" if known else "")
                            + f" {spacing_unit(str(key).removeprefix('change:'))}" +
                            ("; its err combines the 1-sigma errors of d and d0 (Physics and Methods 11.20)"
                             if found.errors is not None else ""))
        elif is_spacing(key) and found.errors is not None:
            comments.append("d err = d * q err / q (1 sigma)" if spacing_unit(key) == "A"
                            else "2pi/q err = (2pi/q) * q err / q (1 sigma)")
        if along is not None:
            comments.append(f"{x_column}: the frame axis of the Series map" + (f" ({axis.line})" if axis else ""))
        if "f sys low" in extra:
            comments.append("f measured err: statistical; f sys low/high: its systematic range (background, "
                            "exit-angle cut, missing wedge)")
        elif extra:
            comments.append(f"{key} err: statistical; sys low/high: its systematic range where the exit-angle cut "
                            "halved and doubled or the background +- 1 sigma move it by more than its 1 sigma (those "
                            "fits with their 1 sigma), else empty")
        comments.extend(self._trend_fit_comments())
        comments.append("the batch folder holds the whole table of the fit (<batch>_<kind>_fits.csv) and its record")
        try:
            written = self.view_model.write_fit_trend(path, comments, columns, rows)
        except (ValueError, OSError) as exc:
            self._status(trf("Could not save the table: {error}", error=message_text(exc)), "error")
            return None
        self.notify_written(trf("Saved {name}", name=written.name), written.parent)
        return written

    def _series_fit_axis(self, entries):
        """``(values, label)`` of the Series axis at every fitted frame when it is the time or a logged quantity,
        each frame found on the map by its file and frame number; ``None`` (frame numbers) when the axis counts
        frames, or a fitted frame is not a row of the map."""
        series = getattr(self, "_series_map", None)
        if series is None or not series.refs or not entries or self._series_axis_kind(series) == "frame":
            return None
        values = self._series_axis_values(series)
        rows = {(str(Path(path)), int(index)): row for row, (path, index) in enumerate(series.refs)}
        found = [rows.get((str(Path(entry.ref[0])), int(entry.ref[1]))) for entry in entries]
        if any(row is None for row in found):
            return None
        return np.asarray([values[row] for row in found], dtype=float), tr(self._series_axis_label(series))

    def _series_fit_language(self) -> None:
        self.series_fit_results.setTitle(tr("Results: batch fitting"))
        run = self._series_fit_run
        self.series_fit_tabs.setTabText(0, tr("Vertical cut" if run is not None and run.choices.fit == FIT_NUMBERS
                                              else "Fit curve"))
        self.series_fit_tabs.setTabText(1, tr("Parameter trend"))
        self._series_fit_painted = None  # every cell in the new language
        self._series_fit_render()


def _finite(value) -> Optional[float]:
    """``value`` as a float, or None when it is missing or not finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


__all__ = ["SeriesFitResultsMixin", "parameter_label"]

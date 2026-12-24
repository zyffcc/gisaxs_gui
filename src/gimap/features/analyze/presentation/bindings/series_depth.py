"""Frames at several incidence angles read for depth (Physics and Methods 11.16).

When the rows of a map hold three or more incidence angles, **Frame axis** offers the incidence angle αi and — once
the film's δ and β are set (Options ▸ Film…) — the penetration depth Λ of the incident wave. The trace **Ratio of two
peak areas (A / B)** divides the peak area in the cyan window by the one in the pink window B of every frame, with
its error from the noise of the frame: the beam, the footprint and the transmission at the surface cancel in it, so
it changes with αi only when the two reflections come from different depths. The sentence under the trace says which
peak lies nearer the surface, or that the ratio does not change beyond its errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtWidgets import QDialog

from src.gimap.app.presentation.i18n import current_language, tr, trf
from src.gimap.shared.numbers import format_number

from ...application.series_depth import (
    ANGLE, ANGLE_NAME, DEPTH, DEPTH_NAME, DepthFilm, RatioTable, angle_scan, critical_side, default_window_b,
    depth_axis_record, depth_quantity, ratio_table, row_angles,
)
from ...domain.correction_spread import spread_between
from ...domain.depth_scan import DEEPER, NO_CHANGE, SURFACE, penetration_depth_nm
from .correction_spread import change_words
from .series_exports import TABLE_FILTER
from .series_log import LOG_READ
from ..frame_axis import significant
from ..series_texts import SATURATED_RATIO, frame_runs
from ...domain.series_map import saturated_rows
from .series_pick import PeakWindowDialog, along_q, unit_of

DEPTH_PREFIX = "depth:"
AXIS_KEYS = {ANGLE: f"{DEPTH_PREFIX}{ANGLE}", DEPTH: f"{DEPTH_PREFIX}{DEPTH}"}
"""The data of the frame-axis items of an incidence-angle scan."""
FILM_NONE = "Not set: the penetration depth Λ needs the film's δ and β."
FILM_SET = "δ {delta}, β {beta} (× 10⁻⁶), αc {alpha_c}° — {source}"
FILM_TYPED = "δ {delta}, β {beta} (× 10⁻⁶), αc {alpha_c}° — typed"
FILM_ASSUMED = "δ {delta} (× 10⁻⁶) from αc {alpha_c}°, β assumed δ / 100: Λ above αc is approximate."
FILM_CIF_ASSUMED = "δ {delta} (× 10⁻⁶), αc {alpha_c}° — {source}; β assumed δ / 100: Λ above αc is approximate."
DEPTH_NEEDS_FILM = "Set the film first (Options ▸ Film…): the penetration depth needs its δ and β."
DEPTH_NEEDS_WAVELENGTH = "Open a frame of the series first: the penetration depth needs the wavelength of its geometry."
DEPTH_TIP = "The penetration depth Λ of the incident wave at each frame's αi, in the film set under Film…"
ANGLE_TIP = "Each frame's nominal incidence angle αi: typed, from the header or side file, or from the profile"
UNORDERED = ("The frames are not in the order of αi: the map keeps its rows in the order measured; the plot under it "
             "is drawn against {axis}.")
RATIO_TITLE = "Peak area in A ({a}) / in B ({b})"
RATIO_LABEL = "area A / area B"
RATIO_NO_B = "Set window B: drag the pink band on the map, or use Window B…"
RATIO_EMPTY = "No ratio: no peak above the background in window A or in window B. Move each band over one peak."
NO_PEAK_IN = ("Window {window} holds no peak in any frame, so this ratio is of a flank or of noise: move the band over "
              "one peak.")
SURFACE_TEXT = ("A / B falls from {first} at αi {a0}° to {last} at {a1}°{depths}: the peak in window A comes more "
                "from near the surface than the peak in window B.")
DEEPER_TEXT = ("A / B rises from {first} at αi {a0}° to {last} at {a1}°{depths}: the peak in window A comes more "
               "from deeper in the film than the peak in window B.")
NO_CHANGE_TEXT = "A / B does not change with αi beyond its errors: {first} at αi {a0}°, {last} at {a1}°{depths}."
NO_CHANGE_SIDES = {
    None: "Set the film (Options ▸ Film…) to see whether these angles reach from the surface into the film.",
    "across": "These angles cross αc: no difference in depth between the two peaks is seen.",
    "above": ("All these angles lie above αc, where the wave already reaches deep into the film: a thin surface layer "
              "cannot be told apart. Add angles below αc."),
    "below": ("All these angles lie below αc: only the top few nanometres were probed. Add angles above αc to compare "
              "with the film below."),
}
B_MISSING = "No ratio at αi {angles}°: peak B is not above twice its error there."
B_MISSING_A = "No ratio at αi {angles}°: peak B is not above twice its error there, while peak A is."
DEPTHS = " (Λ {d0} → {d1} nm)"
EXIT_NOTE = "This holds when both peaks leave the film at similar exit angles, or at exit angles well above αc."
RATIO_UNCORRECTED = {
    ("solid_angle", "polarization"): (
        "Solid angle and polarisation are not corrected in these curves (Mask & corrections): they could change the "
        "ratio itself by up to {change}, but not how it changes from frame to frame."),
    ("solid_angle",): (
        "The solid angle is not corrected in these curves (Mask & corrections): it could change the ratio itself by "
        "up to {change}, but not how it changes from frame to frame."),
    ("polarization",): (
        "Polarisation is not corrected in these curves (Mask & corrections): it could change the ratio itself by up "
        "to {change}, but not how it changes from frame to frame."),
}
NOT_AMOUNTS = ("A / B is not the ratio of the amounts of two phases: each peak's area also carries its structure "
               "factor, multiplicity, texture and absorption. Follow how the ratio changes from frame to frame.")
RATIO_WORDS = ("area of the peak in window A ({low_a} - {high_a}) over the area in window B ({low_b} - {high_b}) "
               "{unit}, each above a straight background")
FILM_TITLE = "Film for the Penetration Depth"
CRITICAL_COLOUR = "#94a3b8"


def _joined(*sentences: str) -> str:
    """Sentences one after another: with a space between them in English, none in Chinese."""
    return ("" if current_language() == "zh" else " ").join(part for part in sentences if part)


SCAN_NOTE = "These frames are at {n} incidence angles ({low}–{high}°)."
SCAN_THEN = "Against αi, Ratio of two peak areas (A / B) under the map tells which peak lies nearer the surface."
SCAN_LINK = "Plot against αi"


RATIO_LOG_SPAN = 10.0
"""A ratio whose largest value is this many times its smallest is drawn on a log axis."""


def ratio_bars(value: np.ndarray, sigma: np.ndarray, *, log: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre and the lengths above and below of the ±σ bars of a ratio, in the coordinates of the plot (log₁₀ of
    the value on a log axis, where a bar that would reach zero stops at the point)."""
    value, sigma = np.asarray(value, dtype=float), np.nan_to_num(np.asarray(sigma, dtype=float))
    if not log:
        return value, sigma, sigma
    with np.errstate(divide="ignore", invalid="ignore"):
        centre = np.log10(value)
        top = np.log10(value + sigma) - centre
        bottom = np.where(value - sigma > 0, centre - np.log10(np.clip(value - sigma, 1e-300, None)), 0.0)
    return centre, np.nan_to_num(top), np.nan_to_num(bottom)

class SeriesDepthMixin:
    """Comes before the other Series mixins (``SeriesMixin``): it adds to their frame axis, trace and exports. Needs
    ``series_film_row``, ``series_film_label``, ``series_film_button``, ``series_window_b_button`` and the Series
    widgets the other mixins use."""

    def _connect_series_depth(self) -> None:
        self._series_film: Optional[DepthFilm] = None
        self._series_q_b: Optional[tuple[float, float]] = None
        self._series_ratio: Optional[RatioTable] = None
        self._series_depth_kept: tuple = (None, None)
        self.series_film_button.clicked.connect(self.choose_series_film)
        self.series_window_b_button.clicked.connect(self._edit_window_b)
        self.series_map_view.secondBandChanged.connect(lambda low, high: self._series_pick_q_b(low, high, move=False))
        self.series_scan_label.linkActivated.connect(lambda _link: self.series_plot_against_angle())
        # (after the plot's own redraw: the error bars of the ratio again, in the coordinates of the new axis)
        self.series_trace_plot.log_check.toggled.connect(lambda _on: self._series_depth_redraw())
        self._series_say_film()

    def series_plot_against_angle(self) -> None:
        """The frame axis as the incidence angle (the link above the map of an αi scan)."""
        index = self.series_axis_combo.findData(AXIS_KEYS[ANGLE])
        if index < 0:
            return
        self.series_axis_combo.setCurrentIndex(index)
        self._series_axis_chosen()

    def _series_say_scan(self, series, scan: bool) -> None:
        """Above the map: a scan of αi plotted against the frame number says so, with the link to αi."""
        label = self.series_scan_label
        if not scan or self._series_depth_kind() is not None:
            label.hide()
            return
        angles = np.asarray(row_angles(series), dtype=float)
        angles = np.unique(np.round(angles[np.isfinite(angles)], 6))
        note = trf(SCAN_NOTE, n=angles.size, low=f"{angles[0]:.3g}", high=f"{angles[-1]:.3g}")
        label.setText(_joined(note, tr(SCAN_THEN), f'<a href="alpha">{tr(SCAN_LINK)}</a>'))
        label.show()

    # -- the film ----------------------------------------------------------------------------------------

    def _series_wavelength_nm(self) -> Optional[float]:
        analysis = self.view_model.state.analysis
        geometry = getattr(analysis, "geometry", None)
        wavelength = getattr(geometry, "wavelength_angstrom", None)
        return None if not wavelength else 0.1 * float(wavelength)

    def choose_series_film(self) -> None:
        from ..depth_film_dialog import DepthFilmDialog

        wavelength = self._series_wavelength_nm()
        corrections = getattr(self.view_model.current_settings(), "corrections", None)
        dialog = DepthFilmDialog(self, film=self._series_film, corrections=corrections,
                                 wavelength_angstrom=None if wavelength is None else 10.0 * wavelength,
                                 folder=self._last_folder)
        try:
            if dialog.exec_() == QDialog.Accepted and dialog.film is not None:
                self.set_series_film(dialog.film)
        finally:
            dialog.deleteLater()

    def set_series_film(self, film: Optional[DepthFilm]) -> None:
        """The film Λ is computed in (``None``: none); the depth offered on the frame axis once it is set."""
        self._series_film = film
        self._series_depth_kept = (None, None)
        self._series_say_film()
        series = self._series_map
        if series is not None:
            self._series_draw_frame_axis(series)
            self._series_redraw_trace()

    def _series_say_film(self) -> None:
        film = self._series_film
        if film is None:
            text = tr(FILM_NONE)
        else:
            values = dict(delta=f"{film.delta * 1e6:.3g}", beta=f"{film.beta * 1e6:.3g}",
                          alpha_c=f"{film.critical_angle_deg:.3f}", source=film.detail)
            sourced = film.source in ("cif", "composition")  # (the CIF or formula it came from, not αc or typing)
            if film.beta_assumed:
                template = FILM_CIF_ASSUMED if sourced else FILM_ASSUMED
            else:
                template = FILM_SET if sourced else FILM_TYPED
            text = trf(template, **values)
        self.series_film_label.setText(text)

    # -- the frame axis ------------------------------------------------------------------------------------

    def _series_depth_kind(self) -> Optional[str]:
        data = str(self.series_axis_combo.currentData() or "")
        return data[len(DEPTH_PREFIX):] if data.startswith(DEPTH_PREFIX) else None

    def _series_depth_axis_before(self, series) -> None:
        """Before the frame axis is drawn: αi and Λ among its items while the map is a scan of αi."""
        self._series_depth_items(series)
        self._series_say_film()  # (again after a switch of the language)

    def _series_depth_axis_after(self, series) -> None:
        """After it is drawn: against αi or Λ in another order than measured, the note says so."""
        if self._series_depth_kind() and self._series_back_and_forth(series):
            self.series_clock_label.setText(trf(UNORDERED, axis=self._series_axis_label(series)))
            self.series_clock_label.show()

    def _series_depth_items(self, series) -> None:
        """The incidence angle and the depth on the frame axis while the map is a scan of αi (the depth enabled
        once the film and the wavelength are known)."""
        scan = series is not None and angle_scan(series)
        self.series_film_row.setVisible(scan)
        self._series_say_scan(series, scan)
        combo = self.series_axis_combo
        with QSignalBlocker(combo):
            present = combo.findData(AXIS_KEYS[ANGLE]) >= 0
            if scan and not present:
                at = combo.findData("time") + 1
                combo.insertItem(at, tr(ANGLE_NAME), AXIS_KEYS[ANGLE])
                combo.insertItem(at + 1, tr(DEPTH_NAME), AXIS_KEYS[DEPTH])
            elif not scan and present:
                chosen = self._series_depth_kind() is not None
                for key in AXIS_KEYS.values():
                    combo.removeItem(combo.findData(key))
                if chosen:
                    combo.setCurrentIndex(max(0, combo.findData("frame")))
            if not scan:
                return
            combo.setItemData(combo.findData(AXIS_KEYS[ANGLE]), tr(ANGLE_TIP), Qt.ToolTipRole)
            index = combo.findData(AXIS_KEYS[DEPTH])
            wavelength = self._series_wavelength_nm()
            usable = self._series_film is not None and wavelength is not None
            combo.model().item(index).setEnabled(usable)
            why = DEPTH_TIP if usable else DEPTH_NEEDS_FILM if self._series_film is None else DEPTH_NEEDS_WAVELENGTH
            combo.setItemData(index, tr(why), Qt.ToolTipRole)
            if not usable and combo.currentIndex() == index:
                combo.setCurrentIndex(combo.findData(AXIS_KEYS[ANGLE]))

    def _series_depth_quantity(self, series):
        """αi or Λ of every row when one of them is the frame axis (``None``: neither)."""
        kind = self._series_depth_kind()
        if series is None or kind is None:
            if series is not None:
                series.built_with.pop("depth_axis", None)
            return None
        series.built_with.pop("log", None)
        film, wavelength = self._series_film, self._series_wavelength_nm()
        key = (id(series), series.rows, kind, film, wavelength)
        if self._series_depth_kept[0] == key:
            return self._series_depth_kept[1]
        try:
            found = depth_quantity(series, kind, film, wavelength)
        except ValueError:
            found = depth_quantity(series, ANGLE, None, None)
        self._series_depth_kept = (key, found)
        series.built_with["depth_axis"] = depth_axis_record(found, film, wavelength)
        return found

    def _series_depth_say_log(self) -> bool:
        """With αi or Λ on the frame axis, the log line names the log's columns only; ``False``: not that case."""
        log = getattr(self, "_series_log", None)
        if self._series_depth_kind() is None or log is None:
            return False
        self.series_log_label.setText(trf(LOG_READ, name=self._series_log_name(), names=", ".join(log.names())))
        return True

    def _series_points_only(self) -> bool:
        """Against αi or Λ the trace is points: rows measured in any order of the angle draw no zigzag."""
        return self._series_depth_kind() is not None

    # -- the ratio of two windows ------------------------------------------------------------------------

    def _series_pick_q_b(self, low: float, high: float, *, move: bool = True) -> None:
        self._series_q_b = tuple(sorted((float(low), float(high))))
        if move:
            self.series_map_view.show_second_band(*self._series_q_b)
        self._series_redraw_trace()

    def _edit_window_b(self) -> None:
        series = self._series_map
        if series is None:
            return
        bounds = self._series_q_b or default_window_b(series, self._series_q) or self._series_q
        dialog = PeakWindowDialog(series, bounds, self)
        dialog.setWindowTitle(tr("Window B"))
        try:
            if dialog.exec_() == QDialog.Accepted and dialog.bounds is not None and series is self._series_map:
                self._series_pick_q_b(*dialog.bounds)
        finally:
            dialog.deleteLater()

    def _series_ratio_now(self) -> Optional[RatioTable]:
        series = self._series_map
        if series is None or not hasattr(self, "_series_q"):
            return None
        x_low, x_high = float(np.nanmin(series.x)), float(np.nanmax(series.x))
        if self._series_q_b is None or self._series_q_b[1] <= x_low or self._series_q_b[0] >= x_high:
            found = default_window_b(series, self._series_q)
            if found is None:
                return None
            self._series_q_b = found
        self._series_ratio = ratio_table(series, self._series_q, self._series_q_b)
        return self._series_ratio

    def _series_ratio_values(self):
        """``(kind, value of every row, what it is in English)`` of the ratio trace (``None``: no window B)."""
        table = self._series_ratio_now()
        if table is None:
            return None
        series = self._series_map
        (low_a, high_a), (low_b, high_b) = table.window_a, table.window_b
        words = RATIO_WORDS.format(low_a=f"{low_a:.6g}", high_a=f"{high_a:.6g}", low_b=f"{low_b:.6g}",
                                   high_b=f"{high_b:.6g}", unit=unit_of(series.x_label))
        return "ratio", table.value, words

    def _series_trace_log_x(self) -> bool:
        """The trace against Λ on a log axis when Λ spans more than a decade (the shallow angles would otherwise
        crowd at its left end); linear otherwise."""
        plot, series = self.series_trace_plot, self._series_map
        wanted = False
        if series is not None and self._series_depth_kind() == DEPTH:
            values = np.asarray(self._series_axis_values(series), dtype=float)
            values = values[np.isfinite(values) & (values > 0)]
            wanted = values.size > 1 and float(values.max()) > 10.0 * float(values.min())
        if plot.log_x_check.isChecked() != wanted:
            with QSignalBlocker(plot.log_x_check):
                plot.log_x_check.setChecked(wanted)
            plot.plot.setLogMode(x=wanted, y=plot.log_check.isChecked())
        return wanted

    def _series_depth_redraw(self) -> bool:
        """The trace's x axis against Λ; the ratio trace drawn here (``True``), any other left to draw."""
        self._series_trace_log_x()
        ratio = self.series_trace_combo.currentData() == "ratio" and self._series_map is not None
        self.series_window_b_button.setVisible(ratio)
        self.series_peak_window_button.setText(tr("Window A…" if ratio else "Window…"))  # (beside Window B…)
        if not ratio:
            self.series_map_view.hide_second_band()
            if getattr(self, "_series_ratio_log_key", None) is not None:  # (the other traces start linear)
                self._series_ratio_log_key = None
                plot = self.series_trace_plot
                with QSignalBlocker(plot.log_check):
                    plot.log_check.setChecked(False)
                plot.plot.setLogMode(x=plot.log_x_check.isChecked(), y=False)
            return False
        if hasattr(self, "_series_q"):
            self._series_draw_ratio()
        return True

    def _series_draw_ratio(self) -> None:
        import pyqtgraph as pg

        series, plot = self._series_map, self.series_trace_plot
        self.series_peak_window_button.setVisible(True)
        plot.title_label.setToolTip("")
        table = self._series_ratio_now()
        if table is None:
            self.series_map_view.hide_second_band()
            self._series_ratio_hint("")
            plot.set_empty_text(RATIO_NO_B)
            plot.set_curves([])
            return
        self.series_map_view.show_second_band(*table.window_b)
        (low_a, high_a), (low_b, high_b) = table.window_a, table.window_b
        plot.set_title(trf(RATIO_TITLE, a=f"{low_a:.4g}–{high_a:.4g}", b=f"{low_b:.4g}–{high_b:.4g}"))
        plot.set_labels(self._series_axis_label(series), tr(RATIO_LABEL))
        axis = self._series_axis_values(series)
        shown = np.isfinite(axis) & np.isfinite(table.value)
        if not shown.any():
            self._series_ratio_hint(self._series_missing_b(table))
            plot.set_empty_text(RATIO_EMPTY)
            plot.set_curves([])
            return
        order = np.flatnonzero(shown)[np.argsort(axis[shown], kind="stable")]
        labels = np.asarray(series.labels, dtype=object)
        self._series_ratio_log(table)
        plot.set_empty_text("")
        plot.set_curves([("A / B", axis[order], table.value[order])], markers=[True], legend=[False],
                        read_points=True, point_names=[labels[order]])  # (named by the title: no legend over a point)
        x = np.log10(axis[order]) if plot.log_x_check.isChecked() else axis[order]  # (the view's own coordinates)
        y, top, bottom = ratio_bars(table.value[order], table.sigma[order], log=plot.log_check.isChecked())
        bars = pg.ErrorBarItem(x=x, y=y, top=top, bottom=bottom, beam=0.0,
                               pen=pg.mkPen(plot.curve_colors()[0] if plot.curve_count() else "#2563eb", width=1))
        plot.plot.addItem(bars)
        plot.add_extra(bars)
        self._series_ratio_hint(self._series_ratio_sentence(table))

    def _series_ratio_log(self, table: RatioTable) -> None:
        """A ratio that spans a factor of 10 or more on a log axis, one that spans less on a linear one: decided
        when the windows change, then as the person sets it."""
        plot, key = self.series_trace_plot, (tuple(table.window_a), tuple(table.window_b), id(self._series_map))
        if key == getattr(self, "_series_ratio_log_key", None):
            return
        self._series_ratio_log_key = key
        positive = table.value[np.isfinite(table.value) & (table.value > 0)]
        wide = positive.size >= 2 and float(positive.max()) >= RATIO_LOG_SPAN * float(positive.min())
        with QSignalBlocker(plot.log_check):
            plot.log_check.setChecked(wide)
        plot.plot.setLogMode(x=plot.log_x_check.isChecked(), y=wide)

    def _series_missing_b(self, table: RatioTable) -> str:
        rows = table.b_missing
        if not rows.size:
            return ""
        angles = ", ".join(f"{angle:.3g}" for angle in sorted(set(np.round(table.angles[rows], 6))))
        return trf(B_MISSING_A if table.a_alone else B_MISSING, angles=angles)

    def _series_ratio_sentence(self, table: RatioTable) -> str:
        trend = table.trend
        empty = table.empty_windows
        if empty:  # (no verdict on the depth: the areas are not those of peaks)
            return _joined(*(trf(NO_PEAK_IN, window=name) for name in empty))
        missing = self._series_missing_b(table)
        if trend.verdict is None:
            return _joined(missing, self._series_ratio_uncorrected(table), tr(NOT_AMOUNTS))
        template = {SURFACE: SURFACE_TEXT, DEEPER: DEEPER_TEXT, NO_CHANGE: NO_CHANGE_TEXT}[trend.verdict]
        depths = ""
        film, wavelength = self._series_film, self._series_wavelength_nm()
        if film is not None and wavelength is not None:
            d0, d1 = penetration_depth_nm([table.angles[trend.shallow], table.angles[trend.deep]], film.delta,
                                          film.beta, wavelength)
            depths = trf(DEPTHS, d0=significant(d0, 3), d1=significant(d1, 3) if np.isfinite(d1) else "∞")
        text = trf(template, first=format_number(table.value[trend.shallow], table.sigma[trend.shallow]),
                   last=format_number(table.value[trend.deep], table.sigma[trend.deep]),
                   a0=f"{table.angles[trend.shallow]:.3g}", a1=f"{table.angles[trend.deep]:.3g}", depths=depths)
        if trend.verdict == NO_CHANGE:
            usable = np.isfinite(table.value) & np.isfinite(table.angles)
            text = _joined(text, tr(NO_CHANGE_SIDES[critical_side(table.angles[usable], film)]))
        return _joined(text, missing, tr(EXIT_NOTE), self._series_ratio_uncorrected(table), tr(NOT_AMOUNTS))

    def _series_ratio_uncorrected(self, table: Optional[RatioTable] = None) -> str:
        """The solid angle and polarisation left off change the ratio of areas at two q, not its trend: as they were
        when the map's frames were analysed (``correction_spread`` of the frame on screen then, ``series.py``). Their
        change between the centres of the two windows, where the radial factor is known (a map against q); else the
        largest over the curves, an upper bound."""
        spread = (getattr(self, "_series_built", None) or {}).get("correction_spread") or {}
        missing = tuple(spread.get("missing") or ())
        change = float(spread.get("change") or 0.0)
        series = self._series_map
        if table is not None and series is not None and along_q(series.x_label):
            between = spread_between(spread.get("radial"), 0.5 * sum(table.window_a), 0.5 * sum(table.window_b))
            change = change if between is None else between
        if missing not in RATIO_UNCORRECTED or change < float(spread.get("limit") or 0.1):
            return ""
        return str(trf(RATIO_UNCORRECTED[missing], change=change_words(change)))

    def _series_ratio_hint(self, text: str) -> None:
        series, lines = self._series_map, [text] if text else []
        for name, window in (("A", getattr(self, "_series_q", None)), ("B", self._series_q_b)):
            rows = saturated_rows(series, *window) if series is not None and window is not None else []
            if rows:
                lines.append(trf(SATURATED_RATIO, window=name, frames=frame_runs(series.numbers[row] for row in rows)))
        text = "\n".join(lines)
        self.series_trace_hint.setText(text)
        self.series_trace_hint.setVisible(bool(text))

    def _series_critical_line(self) -> None:
        """αc of the film as a dashed line on the trace drawn against αi."""
        import pyqtgraph as pg

        film = self._series_film
        if film is None or self._series_depth_kind() != ANGLE or not self.series_trace_plot.has_curves():
            return
        plot = self.series_trace_plot
        line = pg.InfiniteLine(pos=film.critical_angle_deg, angle=90, movable=False,
                               pen=pg.mkPen(CRITICAL_COLOUR, width=1, style=Qt.DashLine),
                               label="αc", labelOpts={"position": 0.92, "color": CRITICAL_COLOUR})
        plot.plot.addItem(line, ignoreBounds=True)
        plot.add_extra(line)

    # -- exports ---------------------------------------------------------------------------------------

    def _export_series_ratio_figure(self, path: Optional[Path] = None) -> Optional[Path]:
        if not self.series_trace_plot.has_curves():
            self._status(tr(self.series_trace_plot.empty_overlay.text or RATIO_NO_B), "warning")
            return None
        return self._series_figure(self.series_trace_plot, self._series_trace_suffix(), path)

    def _export_series_ratio_table(self, path: Optional[Path] = None) -> Optional[Path]:
        series, table = self._series_map, self._series_ratio_now()
        if series is None or table is None or not np.isfinite(table.value).any():
            self._status(tr(RATIO_EMPTY if table is not None else RATIO_NO_B), "warning")
            return None
        film, wavelength = self._series_film, self._series_wavelength_nm()
        depth = None
        if film is not None and wavelength is not None:
            depth = penetration_depth_nm(np.nan_to_num(table.angles), film.delta, film.beta, wavelength)
            depth = np.where(np.isfinite(table.angles), depth, np.nan)
        words = self._series_ratio_values()[2]
        path = path or self._series_path("Export the Trace", "trace_ratio.csv", TABLE_FILTER)
        return self._series_saved(
            lambda target: self.view_model.write_series_ratio(series, table, target, depth=depth, film=film,
                                                              wavelength_nm=wavelength, what=words),
            path, "Could not export the trace: {error}")


__all__ = ["AXIS_KEYS", "DEPTH_PREFIX", "SeriesDepthMixin"]

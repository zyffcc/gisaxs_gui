"""The course of one value over the run: the states with their 68 % intervals, the pulses, and the state shown."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt

from src.gimap.app.presentation.components.curve_plot import Marker
from src.gimap.app.presentation.components.plot_export import PLOT_FILE_FILTER, export_plot
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme import theme_color

from ..application.models import Result
from .texts import EXCESS, name_of

FIT_COLOR, NETWORK_COLOR = "#2563eb", "#f97316"
ANGLE_COLORS = ("#0891b2", "#9333ea", "#16a34a", "#dc2626", "#a16207", "#64748b")


class CourseMixin:
    """Needs ``course_plot``, ``values_table`` and the results of ``analysis``."""

    def _init_course(self) -> None:
        self._places: list[tuple[float, int]] = []
        """(x, number) of the states drawn."""
        self.course_plot.legend.anchor(itemPos=(0, 0), parentPos=(0, 0), offset=(10, 10))
        self.course_plot.auto_legend = False
        self.course_plot.positionClicked.connect(self._course_clicked)
        self.course_plot.set_empty_text(tr("The course of the value chosen above appears here."))

    def draw_course(self) -> None:
        """Draw the course of the quantity chosen in the table of values."""
        run = self.analysis.run if self.analysis is not None else None
        results = run.results if run is not None else []
        key = self.values_table.chosen() or EXCESS
        self._places = []
        if not results:
            self.course_plot.clear_curves()
            self.course_plot.set_title("")
            return
        x, label = self._axis(results, run.pulses.times)
        self._places = [(float(at), result.number) for at, result in zip(x, results)]
        title = name_of(key)
        self.course_plot.set_title(trf("{name} (grey lines: pulses)", name=title) if run.pulses.times else title)
        self.course_plot.set_labels(label, name_of(key, unit=True))
        if key == EXCESS:
            self._draw_excess(results, x)
        else:
            self._draw_value(results, x, key)
        self._draw_pulses(results, x, run.pulses.times)

    @staticmethod
    def _axis(results: list[Result], pulses: tuple[float, ...]) -> tuple[np.ndarray, str]:
        """(x of every state, its label): seconds since the first pulse or frame, else the state's number."""
        times = [result.facts.time for result in results]
        if any(one is None for one in times):
            return np.arange(1, len(results) + 1, dtype=float), tr("State")
        begin = pulses[0] if pulses else times[0]
        label = tr("Time after the first pulse (s)") if pulses else tr("Time after the first frame (s)")
        return np.array(times) - begin, label

    def _draw_excess(self, results: list[Result], x: np.ndarray) -> None:
        angles = sorted({round(result.facts.alpha_deg, 2) for result in results})
        curves, colors = [], []
        for number, angle in enumerate(angles):
            use = np.array([round(result.facts.alpha_deg, 2) == angle and result.excess is not None for result in results])
            if use.any():
                values = np.array([np.nan if result.excess is None else 100.0 * result.excess for result in results])
                curves.append((f"{angle:g}°", x[use], values[use]))
                colors.append(ANGLE_COLORS[number % len(ANGLE_COLORS)])
        self.course_plot.set_curves(curves, colors, markers=[Marker("o", 6.0)] * len(curves))
        if not curves:
            self.course_plot.set_empty_text(tr("This needs frames of the bare substrate."))

    def _draw_value(self, results: list[Result], x: np.ndarray, key: str) -> None:
        curves, colors, markers, bars = [], [], [], []
        for name, color, estimates, mark in (
                (tr("Network"), NETWORK_COLOR, lambda r: r.network.estimates if r.network is not None else (), Marker("o", 5.0)),
                (tr("Fit"), FIT_COLOR, lambda r: r.fit.estimates if r.fit is not None else (), Marker("s", 8.0))):
            found = [(at, next((one for one in estimates(result) if one.name == key), None)) for at, result in zip(x, results)]
            found = [(at, one) for at, one in found if one is not None]
            if found:
                at = np.array([place for place, _one in found])
                value, low, high = (np.array([getattr(one, part) for _place, one in found]) for part in ("value", "low", "high"))
                curves.append((name, at, value))
                colors.append(color)
                markers.append(mark)
                bars.append((at, value, low, high, color))
        self.course_plot.set_curves(curves, colors, markers=markers, legend=[len(curves) > 1] * len(curves))
        if not curves:
            self.course_plot.set_empty_text(tr("No state has this value yet."))
        for at, value, low, high, color in bars:
            self._add_bars(at, value, low, high, color)

    def _add_bars(self, x, value, low, high, color: str) -> None:
        import pyqtgraph as pg

        if self.course_plot.log_check.isChecked():
            if np.any(low <= 0):
                return
            value, low, high = np.log10(value), np.log10(low), np.log10(high)
        span = float(np.ptp(x)) or 1.0
        bars = pg.ErrorBarItem(x=x, y=value, top=high - value, bottom=value - low, beam=0.01 * span,
                               pen=pg.mkPen(color, width=1.4))
        bars.setZValue(-1)
        self.course_plot.plot.addItem(bars)
        self.course_plot.add_extra(bars)

    def _draw_pulses(self, results: list[Result], x: np.ndarray, pulses: tuple[float, ...]) -> None:
        import pyqtgraph as pg

        def line(at: float, color: str, style, width: float) -> None:
            mark = pg.InfiniteLine(at, pen=pg.mkPen(theme_color(color), width=width, style=style))
            mark.setZValue(-5)
            self.course_plot.plot.addItem(mark, ignoreBounds=True)
            self.course_plot.add_extra(mark)

        if results[0].facts.time is not None and pulses and x[0] == results[0].facts.time - pulses[0]:
            for pulse in pulses:
                line(pulse - pulses[0], "border_strong", Qt.SolidLine, 1.5)
        shown = self.shown()
        if shown is not None:
            line(float(x[shown.number]), "text_muted", Qt.DashLine, 1.2)

    def _course_clicked(self, x: float, _y: float) -> None:
        """Show the state nearest to a click."""
        if self._places:
            self.choose_state(min(self._places, key=lambda place: abs(place[0] - x))[1])

    def save_course(self, path: str = "") -> None:
        if not self.course_plot.has_curves():
            return
        path = path or self._save_name(tr("Plot of the Course"), "course.png", PLOT_FILE_FILTER)
        if path:
            self._saved(path, lambda: export_plot(self.course_plot, path))


__all__ = ["CourseMixin"]

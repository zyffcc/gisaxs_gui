"""Embeddable pyqtgraph plot for reduced 1D curves."""

from __future__ import annotations

import weakref
from typing import Callable, Optional, Sequence

import numpy as np
from PyQt5 import sip
from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QCheckBox, QHBoxLayout, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from src.gimap.shared.figures import break_at_gaps

from ..theme import theme_manager
from .marks import MarkLayers
from .box_zoom import tool_icon, zoom_button
from .curve_plot_extras import (
    CompactHeader, CursorReadout, EmptyOverlay, PlotMenu, axis_symbol, curves_text, folded_label,
)
from .curve_plot_parts import (  # noqa: F401 - names other modules import from here
    CURVE_COLORS, LEGEND_ALPHA, SIDE_TIPS, SIDES, LineStyle, Marker, _halves, _has_both_signs, _Title, legend_text,
    error_bar_geometry, readable_log_ticks, second_shade,
)
from .curve_plot_readout import BinReadout, PointReadout
from .curve_plot_window import CurveWindow
from .plot_wheel import install_plot_wheel
from .segmented import SegmentedControl


ERRORS_TITLE = "Error bars (1σ)"
"""The Marks kind of the ±σ bars of curves drawn with ``errors``."""
LEGEND_CORNERS = (((1, 0), (-10, 10)), ((0, 0), (10, 10)), ((0, 1), (10, -10)), ((1, 1), (-10, -10)))
"""Where the legend may stand (``(anchor, offset)`` in pyqtgraph's terms), in this order of preference: top right, top
left, bottom left, bottom right."""
LEGEND_BOX = (0.4, 0.3)
"""Share of the plot's width and height a corner is judged on: the points of the curves inside it."""


class CurvePlot(QWidget):
    """Titled plot of one or more curves with a log-y toggle and an optional x window."""

    windowChanged = pyqtSignal(float, float)
    curveClicked = pyqtSignal(int)
    """The index (in the last ``set_curves``) of a curve the user clicked."""
    positionClicked = pyqtSignal(float, float)
    """``(x, y)`` in data units (not log10) of a left click on the plot."""
    saveFigureRequested = pyqtSignal()
    saveDataRequested = pyqtSignal()
    """From the header's Save menu (``add_save_menu``)."""
    curvesRedrawn = pyqtSignal()
    """The plot drew the curves of the last ``set_curves`` again by itself — another theme, a log toggle, a
    half chosen. What a caller added with ``add_extra`` is still there; a caller whose additions depend on
    the scale (bars on a log axis) draws them again."""

    def __init__(
        self, title: str = "", parent: Optional[QWidget] = None, *, log_y: bool = True, log_x: Optional[bool] = None,
        sides: bool = True,
    ):
        """``log_x``: ``None`` keeps x linear (no toggle); ``True``/``False`` adds a "Log q" toggle.
        ``sides=False``: x is not a signed q or χ (e.g. a component), so no choice of halves."""
        import pyqtgraph as pg

        super().__init__(parent)
        self.setObjectName("curvePlot")
        self._sides = bool(sides)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        header = QHBoxLayout()
        self.header_layout = header
        header.setContentsMargins(0, 0, 0, 0)
        self.title_label = _Title(title, self)
        self.title_label.setObjectName("curvePlotTitle")
        self.title_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.full_log_range = False  # raw overlays may need every positive value, including narrow minima
        self.log_check = QCheckBox("Log I", self)
        self.log_check.setChecked(log_y)
        self.log_x_check = QCheckBox("Log q", self)
        self.log_x_check.setChecked(bool(log_x))
        self.log_x_check.setVisible(log_x is not None)
        header.addWidget(self.title_label, 1)
        header.addWidget(self.log_x_check)
        header.addWidget(self.log_check)
        layout.addLayout(header)
        self.plot_widget = pg.PlotWidget(self)
        install_plot_wheel(self.plot_widget)  # in a panel that scrolls, the wheel scrolls it (Ctrl or a click: zoom)
        self.plot = self.plot_widget.getPlotItem()
        # Which half of a curve with a signed x (qy of a GISAXS cut, χ of a ring) to show; shown only then.
        self.side_control = SegmentedControl(self)
        self.side_control.setObjectName("curvePlotSides")
        for text, key in SIDES:
            self.side_control.addItem(text, key)
        for index, tip in enumerate(SIDE_TIPS):
            self.side_control.setItemToolTip(index, tip)
        self.side_control.hide()
        self._side = "both"
        self.side_control.activated.connect(self._side_chosen)
        header.insertWidget(1, self.side_control)
        icon_color = theme_manager().color("plot_fg")
        self.zoom_button = zoom_button(self.plot.getViewBox(), self, icon_color=icon_color)
        self.reset_button = QToolButton(self)
        self.reset_button.setText("Reset")
        self.reset_button.setIcon(tool_icon("fit", icon_color))
        self.reset_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.reset_button.setAutoRaise(True)
        self.reset_button.setObjectName("curvePlotReset")
        self.reset_button.setToolTip("Show every curve again (after zooming or panning)")
        self.reset_button.clicked.connect(self.reset_view)
        self.marks = MarkLayers(self)
        self.marks.add_layer("window", "Window band")
        self.marks.add_layer("errors", ERRORS_TITLE, shown=False)  # (listed once a curve with σ is drawn)
        self.marks_button = self.marks.menu_button(self, icon=tool_icon("marks", icon_color))
        header.addWidget(self.zoom_button)
        header.addWidget(self.reset_button)
        header.addWidget(self.marks_button)
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        for side in ("left", "bottom"):
            # Scientific units are in the label; never rescale them to "x1e+06".
            self.plot.getAxis(side).enableAutoSIPrefix(False)
            self.plot.getAxis(side).logTickValues = readable_log_ticks
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self._legend_moved = False  # dragged by the person: it stays where they put it
        self.auto_legend = True
        """The legend goes to the corner with the fewest points at each draw (``_place_legend``); ``False``: the
        owner places it (a plot whose curves always leave one corner free, or that chooses the corner itself)."""
        dragged, owner = self.legend.mouseDragEvent, weakref.ref(self)  # (no cycle plot → legend → plot)

        def legend_dragged(event, dragged=dragged, owner=owner) -> None:
            dragged(event)
            plot = owner()
            if plot is not None and event.isAccepted():
                plot._legend_moved = True

        self.legend.mouseDragEvent = legend_dragged
        self.plot.setMenuEnabled(False)  # pyqtgraph's English menu: ours (``PlotMenu``) is translated
        self.plot_widget.scene().sigMouseClicked.connect(self._mouse_clicked)
        self.plot.setLogMode(x=bool(log_x), y=log_y)
        layout.addWidget(self.plot_widget, 1)
        self._window = CurveWindow(self)
        self.x_window = self._window.item
        self._items = []
        self._bar_items: list = []  # the ±σ bars drawn by ``_draw_bars``: not curves (``curve_count``)
        self._extras: list = []
        self._error_bars: list = []  # (x, y, error, colour) of add_error_bars, for a figure of the plot
        """Items a caller added to the curves shown (``add_extra``)."""
        self.figure_marks: Optional[Callable[[], tuple[Sequence, Sequence]]] = None
        """Vertical lines a caller drew over the curves, saved with the figure as on screen: ``(marks, names)``,
        ``(colour, x, label)`` each and the ``(name, colour)`` they belong to (the reflections of known phases)."""
        self._source: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._source_colors: Optional[list] = None
        self._source_markers: Optional[list] = None
        self._source_legend: Optional[list] = None
        self._source_line_styles: Optional[list] = None
        self._source_auto_range: Optional[list] = None
        self._source_errors: Optional[list] = None
        self._bars: list = []
        """``(x, y, σ, colour)`` of each half shown with σ (``set_curves(errors=…)``), as measured: a figure's bars."""
        self._curves: list[tuple[str, np.ndarray, np.ndarray]] = []
        """The curves as shown (after choosing a half); ``figure_state`` and the log range use them."""
        self._colors: list[str] = []
        self._styles: list = []
        self._origin: list[int] = []
        """For each curve shown, the index of the curve it comes from (``curveClicked``)."""
        self._shown_halves: list[str] = []
        """For each curve shown, which half it is (``_halves``): Copy Data labels a half on |x| as such."""
        self._source_line_colors: list[str] = []
        """The colour of each curve given to ``set_curves`` (``curve_colors``)."""
        self.copy_source = None
        """A callable giving the ``(name, x, y)`` curves Copy Data puts on the clipboard in place of those shown: a
        plot whose curves are shifted apart for display gives the measured ones."""
        self.log_check.toggled.connect(self._log_toggled)
        self.log_x_check.toggled.connect(self._log_toggled)
        self.compact_header = CompactHeader(self)
        """A narrow plot: the title on its own row, the halves and log toggles in a “⋯” menu."""
        self.title_wrapped = self.compact_header.title
        self.more_button = self.compact_header.more_button
        self.plot_menu = PlotMenu(self)
        """The right-click menu (``plot_menu.menu``)."""
        self.bin_readout = None
        self.readout = CursorReadout(self)
        """The values under the cursor, in a bottom corner of the plot area (``readout.label``)."""
        self.empty_overlay = EmptyOverlay(self)
        """The sentence shown while the plot has no curves (``set_empty_text``)."""
        self._apply_theme()
        theme_manager().changed.connect(self._apply_theme)

    def _apply_theme(self, *_args) -> None:
        """Plot background and axes follow the light/dark theme."""
        import pyqtgraph as pg

        manager = theme_manager()
        foreground = manager.color("plot_fg")
        self.plot_widget.setBackground(manager.color("plot_bg"))
        for side in ("left", "bottom"):
            axis = self.plot.getAxis(side)
            axis.setPen(pg.mkPen(foreground))
            axis.setTextPen(pg.mkPen(foreground))
        self.legend.setLabelTextColor(foreground)
        if hasattr(self, "reset_button"):
            self.zoom_button.setIcon(tool_icon("zoom", foreground))
            self.reset_button.setIcon(tool_icon("fit", foreground))
            self.marks_button.setIcon(tool_icon("marks", foreground))
        if self._source:
            self._redraw(preserve_view=True)  # legend labels take the new colour; keep the user's zoom
        self._style_legend()

    def _style_legend(self) -> None:
        """A translucent background and a frame behind the legend's entries; nothing at all without entries
        (an empty legend would draw an empty box over the data). Its visibility stays the owner's choice."""
        import pyqtgraph as pg

        if not self.legend.items:
            self.legend.setBrush(QColor(0, 0, 0, 0))
            self.legend.setPen(pg.mkPen(None))
            return
        manager = theme_manager()
        fill = QColor(manager.color("plot_bg"))
        fill.setAlpha(LEGEND_ALPHA)
        self.legend.setBrush(fill)
        self.legend.setPen(pg.mkPen(manager.color("plot_grid")))

    def set_title(self, title: str) -> None:
        from ..i18n import tr

        self.title_label.setText(tr(title))
        self.title_label.setToolTip(tr(title))
        self.compact_header.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.compact_header.update(event.size().width())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        """As narrow as the compact header allows: a narrower plot moves its title and toggles out of the row."""
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), self.compact_header.least_width()), hint.height())

    def set_labels(self, x_label: str, y_label: str) -> None:
        from ..i18n import tr

        self.plot.setLabel("bottom", x_label)  # figure content: not translated
        self.plot.setLabel("left", y_label)
        self.side_control.button(3).setText(f"|{axis_symbol(x_label)}|")  # “χ or |χ| (°)” → |χ|
        self.log_x_check.setText(tr({"χ": "Log χ", "2θ": "Log 2θ"}.get(axis_symbol(x_label), "Log q")))
        self.compact_header.update()

    def set_side(self, side: str) -> None:
        """``both``, ``positive``, ``negative`` or ``folded`` (both halves on |x|, the negative one dashed in a
        second shade)."""
        index = self.side_control.findData(side)
        if index >= 0:
            self.side_control.setCurrentIndex(index)
            self._side_chosen(index)

    def side(self) -> str:
        return self._side

    def _side_chosen(self, index: int) -> None:
        self._side = self.side_control.itemData(index) or "both"
        if self._source:
            self._redraw()

    def _redraw(self, *, preserve_view: bool = False) -> None:
        """The curves of the last ``set_curves`` again, with their colours, markers and legend choice; what a
        caller added to them (``add_extra``) stays, and the caller is told (``curvesRedrawn``)."""
        view = self._hold_view() if preserve_view else None
        self._draw(self._source, self._source_colors, self._source_markers, self._source_legend,
                   self._source_line_styles, self._source_auto_range, view)
        self.curvesRedrawn.emit()

    def add_extra(self, item):
        """An item of the caller's that belongs to the curves shown — error bars, a guide —, already added to
        ``plot``: it stays while the plot draws these curves again by itself, and goes with them at the next
        ``set_curves`` or ``clear_curves``. Returns the item."""
        self._extras.append(item)
        return item

    def add_error_bars(self, x, y, errors, color: Optional[str] = None, beam: float = 0.0):
        """±``errors`` bars at ``(x, y)`` over the curves shown (``color``: the first curve's), drawn here and in a
        figure of the plot; they go with the curves at the next ``set_curves`` or ``clear_curves``."""
        import pyqtgraph as pg

        x, y, errors = (np.asarray(values, dtype=float) for values in (x, y, errors))
        color = color or (self.curve_colors() or ["#377ac2"])[0]
        bars = pg.ErrorBarItem(x=x, y=y, top=errors, bottom=errors, beam=beam, pen=pg.mkPen(color, width=1.2))
        self.plot.addItem(bars)
        self._error_bars.append((x, y, errors, color))
        return self.add_extra(bars)

    def clear_curves(self) -> None:
        """No curves, and nothing a caller added to them."""
        self.bin_readout = None
        for item in self._extras:
            self.plot.removeItem(item)
        self._extras.clear()
        self._error_bars.clear()
        self._clear_items()

    def _clear_items(self) -> None:
        for item in self._items:
            self.plot.removeItem(item)
        self._items.clear()
        for item in self._bar_items:
            self.plot.removeItem(item)
        self._bar_items.clear()
        self.marks.withdraw("errors")  # offered again when a curve with σ is drawn
        self._bars = []
        self.legend.clear()
        self._style_legend()
        self.compact_header.show_sides(False)  # shown again by ``set_curves`` when a curve has both signs
        self._overlays()

    def _overlays(self) -> None:
        if hasattr(self, "save_button"):
            self.save_button.setEnabled(bool(self._items))
        self.empty_overlay.refresh()
        self.readout.refresh()

    def has_curves(self) -> bool:
        """Whether a curve with finite values is drawn (by ``set_curves``, until ``clear_curves``)."""
        return bool(self._items) and any(
            np.isfinite(np.asarray(x, dtype=np.float64)).any() and np.isfinite(np.asarray(y, dtype=np.float64)).any()
            for _name, x, y in self._curves
        )

    def set_empty_text(self, text: str, *, bare: bool = False) -> None:
        """A muted sentence centred on the plot area while the plot has no curves (``""``: none). Give the
        English: it is shown in the interface language (``tr`` when shown and after a switch of the language).
        ``bare``: without curves the frame has no ticks and grid also when there is no sentence (a plot whose
        empty state is said elsewhere on the page). Only for plots drawn with ``set_curves``."""
        self.empty_overlay.set_text(text, bare)

    def _log_toggled(self, _checked: bool) -> None:
        self.plot.setLogMode(x=self.log_x_check.isChecked(), y=self.log_check.isChecked())
        self._window.refresh()
        self._redraw()

    def add_save_menu(self) -> None:
        """A “Save” button in the header: the plot as a figure, or its curves as data."""
        from PyQt5.QtWidgets import QMenu, QToolButton

        button = QToolButton(self)
        button.setObjectName("curvePlotSave")
        button.setText("Save")
        button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(button)
        menu.addAction("Plot as Figure…", self.saveFigureRequested.emit)
        menu.addAction("Curves as Data…", self.saveDataRequested.emit)
        menu.addSeparator()
        menu.addAction("Copy Image", self.copy_image)
        menu.addAction("Copy Data", self.copy_data)
        button.setMenu(menu)
        self.header_layout.insertWidget(1, button)
        button.setToolTip("Save this plot as a figure, or its curves as data")
        self.save_button = button
        button.setEnabled(bool(self._items))
        self.compact_header.update()

    def copy_image(self) -> None:
        """The plot as shown (without the cursor readout or the empty text over it), as a picture on the clipboard."""
        from PyQt5.QtWidgets import QApplication

        shown = [item.label for item in (self.readout, self.empty_overlay) if item.alive() and not item.label.isHidden()]
        for label in shown:
            label.hide()
        QApplication.clipboard().setPixmap(self.plot_widget.grab())
        for label in shown:
            label.show()

    def copy_data(self) -> None:
        """The curves as shown, tab-separated with a header row, on the clipboard (``curves_text``).

        The header says what is shown: a half drawn on |x| has “|qy| (Å⁻¹)” over its x column (the
        negative half's x there is −qy), and a single half shown is named “(+)” or “(−)”."""
        from PyQt5.QtWidgets import QApplication

        state = self.figure_state()
        if self.copy_source is not None:
            QApplication.clipboard().setText(curves_text(list(self.copy_source()), state["x_label"], state["y_label"]))
            return
        curves, x_labels = [], []
        for index, ((name, x, y), half) in enumerate(zip(state["curves"], self._shown_halves)):
            if half in ("+", "−"):
                name = f"{name or f'curve {index + 1}'} ({half})"
            curves.append((name, x, y))
            x_labels.append(folded_label(state["x_label"]) if half.startswith("|") else state["x_label"])
        QApplication.clipboard().setText(curves_text(curves, state["x_label"], state["y_label"], x_labels=x_labels))

    def set_curves(self, curves: Sequence[tuple[str, np.ndarray, np.ndarray]], colors: Optional[Sequence[str]] = None,
                   *, markers: Optional[Sequence] = None, legend: Optional[Sequence[bool]] = None,
                   line_styles: Optional[Sequence[Optional[LineStyle]]] = None,
                   auto_range: Optional[Sequence[bool]] = None, preserve_view: bool = False,
                   bin_pixels: Optional[np.ndarray] = None, read_points: bool = False,
                   point_names: Optional[Sequence] = None, errors: Optional[Sequence] = None) -> None:
        """``curves`` is a sequence of ``(name, x, y)``; non-positive y is hidden in log mode.

        ``colors``: one colour per curve (e.g. the colour of the region it comes from); by default
        the plot's own sequence. ``markers``: per curve, points instead of a line (measured data) —
        ``True`` for dots, a pyqtgraph symbol (``"x"``, ``"s"`` …) or a ``Marker`` (symbol, size, hollow).
        ``legend``: per curve, ``False`` for no legend entry (a mark that belongs to a curve already in the
        legend: where a path starts, an odd frame); the curve keeps its name for Copy Data.
        ``line_styles``: optional width, dash and drawing order per curve. ``auto_range``: per curve,
        whether it determines automatic axis limits (including Reset); default ``True``. Excluding a
        curve only affects the view, never its stored or drawn values. ``preserve_view`` keeps the current
        ranges and automatic-range settings, useful for toggling supporting curves without losing a zoom.

        For a single ascending profile, supply ``bin_pixels`` to read the nearest measured bin
        instead of the cursor coordinates. Each count corresponds to the point at the same index.
        ``read_points``: the readout gives the measured point nearest the cursor along x (one point per frame of a
        series), with ``point_names`` (per curve, one name per point: the frame's file) under it.
        ``errors``: per curve, the 1σ of each point (or ``None``): ±σ bars, shown while Marks ▸ Error bars (1σ) is
        ticked (off at first), and in a figure of the plot when shown.

        A name is shown in the legend whole and in the interface language (``legend_text``); a figure of the
        plot (``plot_export.export_plot``) has it as given here, as its axis titles are.
        """
        view = self._hold_view() if preserve_view else None
        self.clear_curves()  # with what a caller added to the curves of before
        if bin_pixels is not None and len(curves) == 1:
            self.bin_readout = BinReadout(curves[0][1], curves[0][2], bin_pixels)
        elif read_points and curves:
            self.bin_readout = PointReadout(curves, point_names)
        self._source_errors = None if errors is None else list(errors)
        self._draw(list(curves), colors, markers, legend, line_styles, auto_range, view)
        self.readout.refresh()

    def _hold_view(self) -> tuple:
        """Freeze both axes before removing items can trigger pyqtgraph's automatic range."""
        view = self.plot.getViewBox()
        state = (view.viewRange(), list(view.autoRangeEnabled()))
        view.disableAutoRange()
        return state

    def _draw(self, curves, colors, markers, legend, line_styles, auto_range, view) -> None:
        import pyqtgraph as pg

        from ..i18n import tr

        self._clear_items()
        self._source = curves
        self._source_colors = None if colors is None else list(colors)
        self._source_markers = None if markers is None else list(markers)
        self._source_legend = None if legend is None else list(legend)
        self._source_line_styles = None if line_styles is None else list(line_styles)
        self._source_auto_range = None if auto_range is None else list(auto_range)
        source_colors = [
            (colors[index] if colors is not None and index < len(colors) and colors[index] else CURVE_COLORS[index % len(CURVE_COLORS)])
            for index in range(len(curves))
        ]
        signed = self._sides and any(_has_both_signs(x) for _name, x, _y in curves)
        self.compact_header.show_sides(signed)
        self._curves, self._colors, self._styles, self._origin, self._shown_halves = [], [], [], [], []
        self._source_line_colors = list(source_colors)
        self._markers = [markers[index] if markers is not None and index < len(markers) else False
                         for index in range(len(curves))]
        for index, (name, x, y) in enumerate(curves):
            for shown_name, shown_x, shown_y, half in _halves(name, x, y, self._side if signed else "both"):
                mirrored = half == "|−|"  # dashed, in a second shade: the two halves on |x| tell apart
                self._curves.append((shown_name, shown_x, shown_y))
                self._colors.append(second_shade(source_colors[index]) if mirrored else source_colors[index])
                spec = line_styles[index] if line_styles is not None and index < len(line_styles) else None
                self._styles.append(spec or LineStyle(style=Qt.DashLine if mirrored else Qt.SolidLine))
                self._origin.append(index)
                self._shown_halves.append(half)
        for index, (name, x, y) in enumerate(self._curves):
            x = np.asarray(x, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)
            if self.log_check.isChecked():
                y = np.where(y > 0, y, np.nan)
            if self.log_x_check.isChecked():
                y = np.where(x > 0, y, np.nan)
                x = np.where(x > 0, x, np.nan)
            marker = self._markers[self._origin[index]]
            listed = legend is None or self._origin[index] >= len(legend) or bool(legend[self._origin[index]])
            entry = legend_text(tr(name)) if name and listed else None  # an empty name: no entry either (a guide)
            if marker:
                keep = np.isfinite(x) & np.isfinite(y)
                spec = marker if isinstance(marker, Marker) else Marker(marker if isinstance(marker, str) else "o",
                                                                        4.0 if marker is True or marker == "o" else 7.0)
                dot = spec.symbol == "o" and not spec.hollow and spec.size <= 4.0  # measured points: no outline
                item = pg.PlotDataItem(x[keep], y[keep], pen=None, symbol=spec.symbol, symbolSize=spec.size,
                                      symbolPen=None if dot else pg.mkPen(self._colors[index], width=1.4),
                                      symbolBrush=pg.mkBrush(0, 0, 0, 0) if spec.hollow else self._colors[index],
                                      name=entry)
            else:
                x, y = break_at_gaps(x, y)  # no line across bins without pixels
                spec = self._styles[index]
                pen = pg.mkPen(self._colors[index], width=spec.width, style=spec.style)
                item = pg.PlotDataItem(x, y, pen=pen, name=entry, connect="finite")
                item.setCurveClickable(True, width=8)
                origin = self._origin[index]
                item.sigClicked.connect(lambda _item, *_args, origin=origin: self.curveClicked.emit(origin))
            self.plot.addItem(item, ignoreBounds=not self._in_auto_range(index))
            item.setZValue(self._styles[index].z)
            self._items.append(item)
            if entry is not None and self.legend.items:  # what a figure of the plot says: the name as given
                self.legend.items[-1][1].export_text = legend_text(name)
        self._draw_bars(curves, signed)
        self._style_legend()
        if view is None:
            self.reset_view()
        else:
            ranges, automatic = view
            box = self.plot.getViewBox()
            box.setRange(xRange=ranges[0], yRange=ranges[1], padding=0)
            for axis, enabled in enumerate(automatic):
                box.enableAutoRange(axis, enabled)
        self._place_legend()
        self._overlays()

    def _place_legend(self) -> None:
        """The legend in the corner of the view with the fewest points of the curves (``LEGEND_CORNERS``): a legend
        over the curves hides them, also in a saved figure. Not once the person moved it."""
        if self._legend_moved or not self.auto_legend or not self.legend.items:
            return
        (x0, x1), (y0, y1) = self.plot.getViewBox().viewRange()
        if not (x1 > x0 and y1 > y0):
            return
        xs, ys = [], []
        for _name, x, y in self._curves:
            x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
            if self.log_x_check.isChecked():
                x = np.log10(np.where(x > 0, x, np.nan))
            if self.log_check.isChecked():
                y = np.log10(np.where(y > 0, y, np.nan))
            if x.shape == y.shape:
                xs.append((x - x0) / (x1 - x0))
                ys.append((y - y0) / (y1 - y0))  # (0 at the bottom)
        if not xs:
            return
        x, y = np.concatenate(xs), np.concatenate(ys)
        shown = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
        x, y = x[shown], y[shown]
        width, height = LEGEND_BOX
        counts = [np.count_nonzero(((x >= 1 - width) if right else (x <= width))
                                   & ((y <= height) if bottom else (y >= 1 - height)))
                  for (right, bottom), _offset in LEGEND_CORNERS]
        anchor, offset = LEGEND_CORNERS[int(np.argmin(counts))]
        self.legend.anchor(itemPos=anchor, parentPos=anchor, offset=offset)

    def _draw_bars(self, curves, signed: bool) -> None:
        """±σ bars of the curves given with ``errors``, for the halves shown (in log10 on a log axis), tracked as the
        Marks kind ``errors``; they go with the curves (``_clear_items``)."""
        import pyqtgraph as pg

        self._bars = []
        errors = self._source_errors or ()
        positive = [values[np.isfinite(values) & (values > 0)]
                    for values in (np.asarray(y, float) for _name, _x, y in self._curves)]
        lowest = min((float(values.min()) for values in positive if values.size), default=None)
        floor = None if lowest is None else lowest / 10.0  # one for every curve: a bar to zero passes them all
        for origin, (name, x, _y) in enumerate(curves):
            sigma = errors[origin] if origin < len(errors) else None
            if sigma is None or len(sigma) != len(x):
                continue
            side = self._side if signed else "both"  # (the halves the curves are drawn with)
            for index, (_name, shown_x, shown_sigma, _half) in enumerate(_halves(name, x, sigma, side)):
                shown = [i for i, o in enumerate(self._origin) if o == origin]
                if index >= len(shown):
                    break
                _label, _x, shown_y = self._curves[shown[index]]
                color = self._colors[shown[index]]
                if not len(shown_x) == len(shown_y) == len(shown_sigma):
                    continue
                self._bars.append((np.asarray(shown_x, float), np.asarray(shown_y, float),
                                   np.asarray(shown_sigma, float), color))
                geometry = error_bar_geometry(shown_x, shown_y, shown_sigma, log_x=self.log_x_check.isChecked(),
                                              log_y=self.log_check.isChecked(), floor=floor)
                if geometry is None:
                    continue
                bx, by, top, bottom = geometry
                bars = pg.ErrorBarItem(x=bx, y=by, top=top, bottom=bottom, beam=0.0,
                                       pen=pg.mkPen(color, width=0.8))
                self.plot.addItem(bars, ignoreBounds=True)
                self.marks.track("errors", bars)
                self._bar_items.append(bars)

    def _in_auto_range(self, index: int) -> bool:
        source = self._origin[index]
        return self._source_auto_range is None or source >= len(self._source_auto_range) \
            or bool(self._source_auto_range[source])

    def reset_view(self) -> None:
        """Restore automatic limits, using the curves selected by ``auto_range``."""
        self.plot.enableAutoRange()
        if self.log_check.isChecked():
            self._robust_log_range()

    def _robust_log_range(self) -> None:
        """On a log axis, let the bulk of the data set the range: a few bins near zero (noise of
        dark-subtracted data, a bin with one pixel) would otherwise stretch it over many decades.
        The lower limit follows each curve after a 9-point running median, so a smooth tail stays in view."""
        from scipy.ndimage import median_filter

        lows, highs = [], []
        for index, (_name, _x, y) in enumerate(self._curves):
            if not self._in_auto_range(index):
                continue
            y = np.asarray(y, dtype=np.float64)
            y = y[np.isfinite(y) & (y > 0)]
            if y.size < 3:
                continue
            logs = np.log10(y)
            lower = logs if self.full_log_range else median_filter(logs, size=min(9, y.size) | 1, mode="nearest")
            lows.append(float(lower.min()))
            highs.append(float(np.log10(y.max())))
        if not lows:
            return
        low, high = min(lows), max(highs)
        if high <= low:
            return
        margin = 0.05 * (high - low) + 0.05
        self.plot.enableAutoRange(axis="y", enable=False)
        self.plot.setYRange(low - margin, high + margin, padding=0)

    def _mouse_clicked(self, event) -> None:
        from PyQt5.QtCore import Qt

        if event.button() != Qt.LeftButton or not self.plot.sceneBoundingRect().contains(event.scenePos()):
            return
        point = self.plot.getViewBox().mapSceneToView(event.scenePos())
        x, y = float(point.x()), float(point.y())
        if self.log_x_check.isChecked():
            x = 10.0 ** x
        if self.log_check.isChecked():
            y = 10.0 ** y
        self.positionClicked.emit(x, y)

    def curve_count(self) -> int:
        return len(self._items)

    def curve_colors(self) -> list[str]:
        """The colour of each curve given to ``set_curves``, one per curve in that order (a curve shown as two
        halves on |x| counts once: its own colour; ``figure_state()["colors"]`` has each line drawn)."""
        return list(self._source_line_colors)

    def figure_state(self) -> dict:
        """The curves and labels shown, for exporting the plot as a figure: the curves named as the legend names them
        (in the interface language), so that a figure does not mix languages with its axis titles."""
        from ..i18n import tr

        marks, names = self.figure_marks() if self.figure_marks is not None else ((), ())
        return {
            "curves": [(tr(name) if name else name, x, y) for name, x, y in self._curves],
            "colors": list(self._colors),
            "x_label": self.plot.getAxis("bottom").labelText,
            "y_label": self.plot.getAxis("left").labelText,
            "log_y": self.log_check.isChecked(),
            "log_x": self.log_x_check.isChecked(),
            "title": self.title_label.text(),
            "marks": list(marks), "mark_names": list(names),
            "show_points": [bool(self._markers[origin]) if origin < len(self._markers) else False
                            for origin in self._origin],
            "error_bars": list(self._error_bars) + (list(self._bars) if self.marks.is_visible("errors") else []),
        }

    def dispose(self) -> None:
        """Delete the pyqtgraph view before this widget's parent is destroyed."""
        try:
            theme_manager().changed.disconnect(self._apply_theme)
        except TypeError:
            pass
        self._items.clear()
        self._bar_items.clear()
        self._bars = []
        self._source_errors = None
        self._extras.clear()
        self._error_bars.clear()
        self.bin_readout = None
        self._curves = []
        self._colors = []
        self._shown_halves = []
        self._source_line_colors = []
        if not sip.isdeleted(self.plot_widget):
            self.plot_widget.deleteLater()

    def show_window(self, low: float, high: float, color: Optional[str] = None) -> None:
        """The x window ``low … high``; ``color`` (e.g. the colour of the ring it belongs to) for its lines
        and a translucent fill, ``None`` for the band's own orange."""
        self._window.show(low, high, color)

    def hide_window(self) -> None:
        self._window.hide()


__all__ = ["CURVE_COLORS", "CurvePlot", "LineStyle", "Marker"]

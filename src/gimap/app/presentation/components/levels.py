"""Colour limits of an image view: quick to drag, exact to type, automatic per frame or fixed.

As in ImageJ (Brightness & Contrast), silx / pyFAI (colormap dialog), napari (auto-contrast *once* or
*continuous*) and Mantid (the *Autoscale* check box that stops the scale reverting when new data arrive):

* **The bar** next to the image is a histogram of the displayed values with two handles at absolute
  positions: drag them (or the band between them) for a quick change; the mouse wheel over the bar zooms
  it for finer moves. No snapping back, no rounding.
* **Levels ▾**: *Auto for every frame* (each new frame gets its own limits by the chosen rule) or not
  (the limits stay: the same scale for every frame); the rule (1–99.7 %, 0.1–99.9 %, 5–95 %, min–max,
  mean ± 3σ); **Min** / **Max** typed in intensity units; **Auto Once**.
* Dragging or typing fixes the limits: they stay through redraws, other frames and re-analysis until
  Auto. Limits are kept in intensity units, so they mean the same in log and linear display, and per
  *context* (detector, q map, cake …) of the view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PyQt5.QtCore import QObject, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from .spin_input import NumberEdit

AUTO_RULES = (
    ("p1", "1–99.7 %"),
    ("p0.1", "0.1–99.9 %"),
    ("p5", "5–95 %"),
    ("minmax", "Min–max"),
    ("std3", "Mean ± 3σ"),
)
PERCENTILES = {"p1": (1.0, 99.7), "p0.1": (0.1, 99.9), "p5": (5.0, 95.0)}
DEFAULT_RULE = "p1"
HISTOGRAM_BINS = 64
COMPACT_HISTOGRAM_WIDTH = 18
"""The histogram of a narrow view's bar: slim, but its two handles can still be dragged."""
COMPACT_FONT_SCALE = 0.85
"""The values beside a narrow view's bar, a little smaller."""
SAMPLE = 400_000
"""Values sampled from a large frame to find its limits."""


def auto_levels(values, rule: str = DEFAULT_RULE) -> Optional[tuple[float, float]]:
    """Colour limits of the displayed values by ``rule`` (``None`` when nothing is finite)."""
    array = np.asarray(values)
    if rule == "minmax":
        return _extrema(array)
    stride = max(1, int(np.ceil(np.sqrt(array.size / SAMPLE)))) if array.ndim == 2 else 1
    sample = array[::stride, ::stride] if array.ndim == 2 else array.ravel()
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return None
    if rule == "std3":
        mean, spread = float(finite.mean()), float(finite.std())
        low, high = max(float(finite.min()), mean - 3 * spread), min(float(finite.max()), mean + 3 * spread)
    else:
        low, high = (float(value) for value in np.percentile(finite, PERCENTILES.get(rule, PERCENTILES[DEFAULT_RULE])))
    if not high > low:
        high = low + (abs(low) * 1e-6 or 1.0)
    return low, high


def _extrema(values, valid=None, log=False):
    """Use every valid intensity before conversion to the float32 display or log scale."""
    if values is None:
        return None
    keep = np.isfinite(values)
    if valid is not None:
        keep &= valid
    if log:
        keep &= values > 0
    if not keep.any():
        return None
    # Seed with a real element so masked reductions also work on signed and unsigned integers.
    seed = values.flat[keep.argmax()]
    low = float(np.min(values, where=keep, initial=seed))
    high = float(np.max(values, where=keep, initial=seed))
    return low, high if high > low else low + (abs(low) * 1e-6 or 1.0)


def to_display(levels, log: bool) -> Optional[tuple[float, float]]:
    """Intensity limits → the displayed values (log₁₀ I when ``log``)."""
    if levels is None:
        return None
    low, high = (float(value) for value in levels)
    if not log:
        return low, high
    if high <= 0:
        return None
    high_log = math.log10(high)
    low_log = math.log10(low) if low > 0 else high_log - 6.0
    return low_log, max(high_log, low_log + 1e-9)


def to_intensity(levels, log: bool) -> tuple[float, float]:
    low, high = (float(value) for value in levels)
    return (10.0 ** low, 10.0 ** high) if log else (low, high)


@dataclass
class LevelState:
    auto: bool = True
    rule: str = DEFAULT_RULE
    fixed: Optional[tuple[float, float]] = None
    """Intensity limits kept for every frame (``auto`` off)."""
    shown: Optional[tuple[float, float]] = None
    """The intensity limits last shown."""
    log: bool = False


_BAR_CLASS = None


def level_bar(image_item):
    """A slim vertical histogram with absolute min/max handles for ``image_item`` (pyqtgraph)."""
    global _BAR_CLASS
    if _BAR_CLASS is None:
        import pyqtgraph as pg

        class LevelBar(pg.HistogramLUTItem):
            def __init__(self, image):
                self._programmatic = True
                super().__init__(image=image, fillHistogram=True)
                self._programmatic = False
                self.edited = _Edits()
                self.gradient.showTicks(False)
                self.gradient.backgroundRect.hide()  # the hatch meant for transparent colour maps
                self.gradient.mouseClickEvent = lambda event: event.ignore()  # the colour map comes from the combo
                self.compact = False
                self._label = ""
                self.vb.setMaximumWidth(56)
                self.vb.setMinimumWidth(32)

            def show_values(self, shown: bool) -> None:
                """Clear the last image's histogram and hide its values, keeping any chosen limits."""
                if not shown:
                    self.plot.setData([], [])
                self.axis.setStyle(showValues=shown)
                self.region.setVisible(shown)

            def set_compact(self, compact: bool) -> None:
                """A narrow bar for a narrow view: a slim histogram whose handles still drag, the colour strip
                without its (hidden) tick row, smaller values and no axis title (in the tooltip instead).
                Off: the full bar again."""
                compact = bool(compact)
                if compact == self.compact:
                    return
                self.compact = compact
                self.vb.setMaximumWidth(COMPACT_HISTOGRAM_WIDTH if compact else 56)
                self.vb.setMinimumWidth(COMPACT_HISTOGRAM_WIDTH if compact else 32)
                self.gradient.setMaxDim(self.gradient.rectSize + (2 if compact else self.gradient.tickSize))
                self.gradient.setOrientation(self.gradient.orientation)
                if compact:
                    style = self.axis.style
                    self._full_style = {"tickFont": style["tickFont"], "tickTextWidth": style["tickTextWidth"],
                                        "tickTextOffset": style["tickTextOffset"][0], "autoExpandTextSpace": style["autoExpandTextSpace"]}  # [0]: a vertical axis
                    font = QFont(style["tickFont"] or self.axis.font())
                    if font.pointSizeF() > 0:
                        font.setPointSizeF(font.pointSizeF() * COMPACT_FONT_SCALE)
                    else:
                        font.setPixelSize(max(6, round(font.pixelSize() * COMPACT_FONT_SCALE)))
                    self.axis.setStyle(tickFont=font, tickTextWidth=20, tickTextOffset=3, autoExpandTextSpace=False)
                else:
                    self.axis.setStyle(**self._full_style)
                self.set_label(self._label)

            def regionChanged(self):  # noqa: N802 - pyqtgraph API
                super().regionChanged()
                if not self._programmatic:
                    low, high = self.getLevels()
                    self.edited.levels.emit(float(low), float(high))

            def imageChanged(self, autoLevel=False, autoRange=False):  # noqa: N802 - pyqtgraph API
                """A readable histogram (64 bins; counts on a log axis are spiky with fine bins); the handles
                where the image's levels are."""
                image = self.imageItem()
                if image is None:
                    return
                self._programmatic = True
                try:
                    levels = image.getLevels()
                    window = {}
                    data = image.image if getattr(image, "full_image", None) is None else image.full_image
                    if levels is not None and np.size(levels) == 2 and float(levels[1]) > float(levels[0]) \
                            and data is not None and data.ndim == 2:
                        # No wider than the limits and their span on each side: a linear frame whose brightest
                        # pixels are 1000 times its typical ones keeps a readable bar with handles that can be seen.
                        low, high = float(levels[0]), float(levels[1])
                        step = max(1, int(np.ceil(np.sqrt(data.size / 160_000))))
                        with np.errstate(invalid="ignore"):
                            seen = data[::step, ::step]
                            seen = seen[np.isfinite(seen)]
                        if seen.size:
                            window = {"range": (max(low - (high - low), float(seen.min())),
                                                min(high + (high - low), float(seen.max())))}
                            if not window["range"][1] > window["range"][0]:
                                window = {}
                    histogram = image.getHistogram(bins=HISTOGRAM_BINS, targetImageSize=400, **window)
                    if histogram[0] is not None:
                        self.plot.setData(*histogram)
                    if levels is not None and np.size(levels) == 2:
                        self.region.setRegion([float(levels[0]), float(levels[1])])
                finally:
                    self._programmatic = False

            def set_levels(self, levels) -> None:
                self._programmatic = True
                try:
                    self.setLevels(*levels)
                finally:
                    self._programmatic = False

            def levels(self):
                return tuple(float(value) for value in self.getLevels())

            def setColorMap(self, colormap):  # noqa: N802 - Qt-style API
                self.gradient.setColorMap(colormap)
                self.gradient.showTicks(False)  # a new map brings a tick per colour stop: they would hatch the bar

            def set_label(self, text: str) -> None:
                self._label = str(text)
                self.axis.setLabel(self._label)
                if self.compact:
                    self.axis.showLabel(False)
                self.setToolTip(self._label if self.compact else "")

        _BAR_CLASS = LevelBar
    return _BAR_CLASS(image_item)


class _Edits(QObject):
    levels = pyqtSignal(float, float)
    """The person dragged the handles to these displayed limits."""


class LevelControl(QObject):
    """The limits of one view, per context, and its **Levels ▾** button."""

    lockChanged = pyqtSignal(str)
    """A user fixed the limits or returned to automatic scaling in this view."""
    changed = pyqtSignal()
    """The limits or the mode changed: apply them to the image."""

    def __init__(self, parent: Optional[QObject] = None, *, intensities=None):
        super().__init__(parent)
        self._intensities = intensities
        self._states: dict[str, LevelState] = {}
        self.context = "image"
        self.unit = "I"
        self.button: Optional[QToolButton] = None
        self._panel_layout: Optional[QVBoxLayout] = None
        self._choices = False
        from ..i18n import language_changed

        # The button's tooltip is composed from the state (the rule, the limits): the language walker does not
        # know it, so it is said again after each switch of the interface language.
        language_changed().connect(self._language_changed)

    @property
    def state(self) -> LevelState:
        return self._states.setdefault(self.context, LevelState())

    def state_for(self, context: str) -> LevelState:
        return self._states.setdefault(context, LevelState())

    def set_context(self, context: str) -> None:
        self.context = str(context or "image")
        self._refresh_button()

    # -- the limits ----------------------------------------------------------------------

    def clear_limits(self) -> None:
        """A new file list starts with automatic limits, retaining the chosen rules."""
        for state in self._states.values():
            state.auto, state.shown, state.fixed = True, None, None
        self._refresh_button()

    def _automatic(self, shown, log, sample):
        if self.state.rule == "minmax" and self._intensities is not None:
            limits = _extrema(*self._intensities(), log=log)
            return to_display(limits, log), limits
        values = shown if sample is None or self.state.rule == "minmax" else sample
        levels = auto_levels(values, self.state.rule) if values is not None else None
        return levels, None if levels is None else to_intensity(levels, log)

    def levels_for(self, shown, log: bool, sample=None) -> Optional[tuple[float, float]]:
        """The displayed limits for ``shown`` (auto by the rule over ``sample``, the values they are taken from:
        ``shown`` when not given; or the fixed ones), recorded as shown."""
        state = self.state
        state.log = log
        levels = None if state.auto else to_display(state.fixed, log)
        if levels is None:
            levels, state.shown = self._automatic(shown, log, sample)
        else:
            state.shown = state.fixed
        return levels

    def edited(self, low: float, high: float, log: bool) -> None:
        """The person dragged the handles: these limits stay."""
        state = self.state
        state.fixed = state.shown = to_intensity((low, high), log)
        state.auto = False
        self.lockChanged.emit(self.context)
        self._refresh_button()

    def fix(self, low: float, high: float) -> None:
        """Typed intensity limits: they stay for every frame."""
        low, high = sorted((float(low), float(high)))
        if not high > low:
            high = low + (abs(low) * 1e-6 or 1.0)
        state = self.state
        state.fixed, state.auto = (low, high), False
        self.lockChanged.emit(self.context)
        self._refresh_button()
        self.changed.emit()

    def auto_once(self, shown, log: bool, sample=None) -> None:
        """The rule's limits for the image shown now (over ``sample`` when given), kept for the next frames."""
        _, levels = self._automatic(shown, log, sample)
        if levels is None:
            return
        self.state.fixed, self.state.auto = levels, False
        self.lockChanged.emit(self.context)
        self._refresh_button()
        self.changed.emit()

    def set_auto(self, auto: bool) -> None:
        """On: each frame its own limits. Off: the limits shown now stay."""
        if not auto:
            self.state.fixed = self.state.shown or self.state.fixed
        self.state.auto = bool(auto)
        self.lockChanged.emit(self.context)
        self._refresh_button()
        self.changed.emit()

    def set_rule(self, rule: str) -> None:
        if rule in dict(AUTO_RULES):
            self.state.rule = rule
            self.changed.emit()

    def describe(self) -> str:
        from ..i18n import tr

        state = self.state
        rule = tr(dict(AUTO_RULES)[state.rule])
        if state.auto:
            return tr("Auto for every frame ({rule})").format(rule=rule)
        low, high = state.fixed or state.shown or (math.nan, math.nan)
        return tr("Fixed for every frame: {low} … {high}").format(low=f"{low:.4g}", high=f"{high:.4g}")

    # -- the button and its panel ----------------------------------------------------------

    def make_button(self, parent: QWidget, auto_once) -> QToolButton:
        """``auto_once()`` is what a click on the button itself does."""
        from ..i18n import tr

        button = QToolButton(parent)
        button.setObjectName("levelsButton")
        button.setPopupMode(QToolButton.MenuButtonPopup)
        button.clicked.connect(auto_once)
        menu = QMenu(button)
        panel = QWidget(menu)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        self.auto_check = QCheckBox(tr("Auto for every frame"), panel)
        self.auto_check.setToolTip(tr(
            "Each new frame gets its own limits by the rule. Off: the limits stay the same for every frame "
            "(to compare frames); dragging the bar or typing limits turns it off"))
        rule_row = QHBoxLayout()
        rule_row.addWidget(QLabel(tr("Rule"), panel))
        self.rule_combo = QComboBox(panel)
        for key, text in AUTO_RULES:
            self.rule_combo.addItem(tr(text), key)
        rule_row.addWidget(self.rule_combo, 1)
        grid = QGridLayout()
        self.min_edit, self.max_edit = NumberEdit(panel), NumberEdit(panel)
        for row, (label, edit) in enumerate(((tr("Min"), self.min_edit), (tr("Max"), self.max_edit))):
            edit.textChanged.connect(self._validate_limits)
            edit.setMinimumWidth(110)
            edit.returnPressed.connect(self._apply_typed)
            grid.addWidget(QLabel(label, panel), row, 0)
            grid.addWidget(edit, row, 1)
        self.unit_label = QLabel("", panel)
        self.unit_label.setProperty("gimapRole", "muted")
        grid.addWidget(self.unit_label, 0, 2, 2, 1, Qt.AlignVCenter)
        buttons = QHBoxLayout()
        once = QPushButton(tr("Auto Once"), panel)
        once.setToolTip(tr("The rule's limits for this frame, kept for the next frames"))
        apply = self.apply_button = QPushButton(tr("Apply"), panel)
        apply.setProperty("gimapRole", "primary")
        buttons.addWidget(once)
        buttons.addStretch(1)
        buttons.addWidget(apply)
        hint = QLabel(tr("Drag the handles of the bar for a quick change (the wheel zooms the bar); typed limits "
                         "are exact. Changed limits stay for every frame until Auto."), panel)
        hint.setWordWrap(True)
        hint.setProperty("gimapRole", "muted")
        hint.setMaximumWidth(280)
        self.limit_error = QLabel(panel)
        self.limit_error.setWordWrap(True)
        self.limit_error.setMaximumWidth(280)
        self.limit_error.setProperty("gimapRole", "warning")
        self.limit_error.hide()
        self.limit_hint = hint
        for item in (self.auto_check, rule_row, grid, buttons, self.limit_error, hint):
            (layout.addWidget if isinstance(item, QWidget) else layout.addLayout)(item)
        self._panel_layout = layout
        action = QWidgetAction(menu)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        menu.aboutToShow.connect(self._fill_panel)
        self.auto_check.toggled.connect(lambda on: self.set_auto(on) if on != self.state.auto else None)
        self.rule_combo.activated.connect(lambda _index: self.set_rule(self.rule_combo.currentData()))
        apply.clicked.connect(self._apply_typed)
        once.clicked.connect(lambda: (auto_once(), menu.close()))
        button.setMenu(menu)
        self.button = button
        self._refresh_button()
        return button

    def add_choice(self, text: str, widget: QWidget) -> None:
        """A row at the top of the ▾ panel, before the limits: another choice of how the image is shown (its colour
        map). Call it after ``make_button``."""
        from ..i18n import tr

        row = QHBoxLayout()
        panel = self._panel_layout.parentWidget()
        row.addWidget(QLabel(tr(text), panel))
        widget.setParent(panel)
        row.addWidget(widget, 1)
        self._panel_layout.insertLayout(0, row)
        self._choices = True
        self._refresh_button()

    def _fill_panel(self) -> None:
        state = self.state
        self.auto_check.blockSignals(True)
        self.auto_check.setChecked(state.auto)
        self.auto_check.blockSignals(False)
        self.rule_combo.setCurrentIndex(max(0, self.rule_combo.findData(state.rule)))
        low, high = state.fixed if not state.auto and state.fixed else (state.shown or (None, None))
        self.min_edit.setText("" if low is None else f"{low:.6g}")
        self.max_edit.setText("" if high is None else f"{high:.6g}")
        self.unit_label.setText(self.unit)
        self._validate_limits()

    def _validate_limits(self):
        from ..i18n import tr

        def number(field):
            text = field.text().strip().replace("−", "-").replace(",", ".")
            if "_" in text:
                raise ValueError
            return float(text)

        problem = ""
        try:
            low, high = number(self.min_edit), number(self.max_edit)
            if not math.isfinite(low) or not math.isfinite(high):
                raise ValueError
            if low >= high:
                problem = tr("Min must be less than Max.")
            elif self.state.log and low <= 0:
                problem = tr("Log scale needs a positive Min. Use linear scale to include zero or negative values.")
        except ValueError:
            problem = tr("Enter two finite numbers without units or thousands separators.")
        self.limit_error.setText(problem)
        self.limit_error.setVisible(bool(problem))
        self.limit_hint.setVisible(not problem)
        self.apply_button.setEnabled(not problem)
        return None if problem else (low, high)

    def _apply_typed(self) -> None:
        limits = self._validate_limits()
        if limits is not None:
            self.fix(*limits)
            self.button.menu().close()

    def _refresh_button(self) -> None:
        if self.button is None:
            return
        from ..i18n import tr

        self.button.setText(tr("Levels") if self.state.auto else tr("Levels (fixed)"))
        menu = (tr("Click: auto once; ▾ for the colour map, the options and exact limits") if self._choices
                else tr("Click: auto once; ▾ for the options and exact limits"))
        self.button.setToolTip(self.describe() + "\n" + menu)

    @pyqtSlot(str)
    def _language_changed(self, _language: str) -> None:
        try:
            self._refresh_button()
        except RuntimeError:  # the button is gone with its view
            pass


__all__ = ["AUTO_RULES", "DEFAULT_RULE", "LevelControl", "LevelState", "auto_levels", "level_bar", "to_display",
           "to_intensity"]

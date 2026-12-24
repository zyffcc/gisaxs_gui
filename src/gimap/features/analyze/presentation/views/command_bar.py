"""The Analyze command bar: never clips a control, drops the least important ones when narrow.

With the AI panel docked, or on a small screen, the bar can be ~800 px wide. Below
``COMPACT_WIDTH``, or as soon as the full row does not fit (several files listed add the
stepping arrows, “3 / 40” and Batch Export…), it hides the file stepping arrows and the file
details and shortens the long button texts; the full texts stay in the tooltips. A bar too
narrow even for that puts the actions on a second row, and the stepping arrows and “3 / 40” at its start when
they fit there. The file name is elided in the middle rather than cut.
"""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import QEvent, QSize, Qt
from PyQt5.QtWidgets import QFrame, QLabel, QSizePolicy, QToolButton, QWidget

from src.gimap.app.presentation.i18n import tr

COMPACT_WIDTH = 1180
"""Below this bar width the compact texts and the hidden extras apply (also when the full row would fit)."""
FULL_AGAIN = 12
"""A compact bar shows the full row again once it has this much room (px) more than the row needs."""
NAME_ROOM = 140
"""Outside the compact row the file name keeps this much room (px; less when it is shorter): the long button
texts are made short before the name is."""


class ElidedLabel(QLabel):
    """A label that shows as much of its text as fits, with “…” in the middle; the tooltip has it all. A tooltip
    the caller set (the file's path) stays; the label's own follows the text — it is the text whole while the
    text is shortened, none while it fits (it never keeps an earlier text such as “reading…”)."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None, *, padding: int = 16):
        super().__init__(parent)
        self._padding = padding
        self._full = ""
        self._own_tip = ""  # the tooltip this label set itself ("" : none, or the caller's)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.setMinimumWidth(60)
        self.setText(text)

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt API
        self._own_tip = ""  # the caller's from now on
        super().setToolTip(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._full = str(text)
        self._refresh()

    def full_text(self) -> str:
        return self._full

    def text(self) -> str:  # noqa: D401 - Qt API
        """The whole text, not the shortened one drawn: what a caller set, and what the language walker looks up
        (“No data yet — o…detector frames” is in no table, so a narrow bar kept the sentence in English)."""
        return self._full

    def sizeHint(self):  # noqa: N802 - Qt API
        hint = super().sizeHint()
        hint.setWidth(min(self.fontMetrics().horizontalAdvance(self._full) + 24, 320))
        return hint

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        room = max(20, self.width() - self._padding)
        shown = self.fontMetrics().elidedText(self._full, Qt.ElideMiddle, room)
        super().setText(shown)
        if self.toolTip() and self.toolTip() != self._own_tip:
            return  # the caller's tooltip (the whole path) says more than the text
        tip = self._full if shown != self._full else ""
        self._own_tip = tip
        super().setToolTip(tip)


def least_width(widget: QWidget) -> int:
    """The least width a box layout gives ``widget`` (Qt's rule): its minimum width when one is set; else nothing
    for an ``Ignored`` policy, the minimum size hint when it may shrink, the size hint when it may not."""
    if widget.minimumWidth() > 0:
        return widget.minimumWidth()
    policy = widget.sizePolicy().horizontalPolicy()
    if policy == QSizePolicy.Ignored:
        return 0
    width = widget.minimumSizeHint().width()
    if not policy & QSizePolicy.ShrinkFlag:
        width = max(width, widget.sizeHint().width())
    return min(width, widget.maximumWidth())


class CommandBar(QFrame):
    """The bar's row, in four states by the room it has — what each needs is computed from the widgets
    (``row_need``), so more files (the arrows, “3 / 40”, Batch Export…) or a longer language change state earlier
    instead of clipping the mode control and the buttons:

    * full — every part, the full button texts;
    * ``short`` — when the full row does not fit: the texts of ``set_compact_parts(texts=...)`` are made short, one
      after the other in their order, as few as make the row fit (``shortened`` of them);
    * ``compact`` — below ``COMPACT_WIDTH``, or when that does not fit either: the parts named in
      ``set_compact_parts(hidden=...)`` are left out too, except its ``steps`` (the stepping arrows and the
      position) while they are wanted: a series is stepped through often, so they are not left out silently;
    * ``wrapped`` — when the compact row with the wanted steps does not fit: the actions (``set_rows``) go to a
      second row, and the steps at its start when they fit there.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._hidden: tuple = ()
        self._steps: tuple = ()
        self._step_slots: list = []
        """``(index, widget)`` of the steps in the first row while they are on the second."""
        self._texts: tuple = ()
        self._row = self._second = self._separator = self._filler = None
        self._actions: tuple = ()
        self.compact: Optional[bool] = None
        self.short = False
        self.shortened = 0
        """How many of the texts (the first ones) are short now; ``short``: any of them."""
        self.wrapped = False

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        # The outer scroll area must let a wide row shrink before resizeEvent can
        # shorten or wrap it. Only the two-row layout needs its full minimum.
        size = super().minimumSizeHint()
        if self._second is not None and not self.wrapped:
            size.setWidth(0)
        return size

    def set_rows(self, row, second, *, actions=(), separator: Optional[QWidget] = None,
                 filler: Optional[QWidget] = None) -> None:
        """``row``: the box layout holding every part in order, the ``actions`` last (after ``separator``);
        ``second``: the box layout under it, where the actions go when the bar is too narrow for one row;
        ``filler``: the part that takes the room left over while the bar is compact (the file name: the part
        with the stretch is left out then, and the buttons would be stretched instead)."""
        self._row, self._second = row, second
        self._actions, self._separator, self._filler = tuple(actions), separator, filler
        self._filler_least = least_width(filler) if filler is not None else 0

    def set_compact_parts(self, *, hidden=(), texts=(), steps=()) -> None:
        """``texts``: ``(button, full, short)``; buttons keep at least their text width. ``steps``: parts of
        ``hidden`` shown at the start of the second row while the bar is wrapped, when they fit there."""
        self._restore_steps()  # (steps of an earlier call back in the first row first)
        self._hidden = tuple(hidden)
        self._steps = tuple(widget for widget in steps if widget in self._hidden)
        self._texts = tuple(texts)
        self._fit()

    def refresh(self) -> None:
        """Choose the state again after a part became wanted or not (``gimapWanted``) without a resize."""
        self._fit()

    def steps_below(self) -> bool:
        """Whether the steps are at the start of the second row (``set_compact_parts``)."""
        return bool(self._step_slots)

    def shown(self, widget: QWidget, wanted: bool) -> bool:
        """Whether a part of ``hidden`` that is ``wanted`` shows in the bar's state now: the steps in the compact
        row, or at the start of the second row when it has room for them."""
        return bool(wanted) and (not self.compact or (widget in self._steps
                                                      and (not self.wrapped or self.steps_below())))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._fit()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._fit()

    def event(self, event) -> bool:  # noqa: N802 - Qt API
        # A part appeared or changed its text without a resize (the file arrows, Batch Export…, the language).
        if event.type() == QEvent.LayoutRequest and self.isVisible():
            self._fit()
        return super().event(event)

    def _parts(self) -> list:
        """Every widget of the bar, in the order of the one row."""
        layouts = [layout for layout in (self._row, self._second) if layout is not None] or (
            [self.layout()] if self.layout() is not None else [])
        found = [layout.itemAt(index).widget() for layout in layouts for index in range(layout.count())]
        return [widget for widget in found if widget is not None]

    def row_need(self, *, short=False, compact: bool = False, steps: bool = False) -> int:
        """The least width (px) of the bar as one row: with the full texts and every wanted part; with the
        ``short`` texts (``True``: all; a number: the first so many); or ``compact``, the short texts and without
        the parts left out (with ``steps``: but with the wanted steps). Computed from the widgets in the same way
        whatever the bar's state is now, so a state never changes what the next needs."""
        count = len(self._texts) if short is True or compact else int(short or 0)
        need = parts = 0
        for widget in self._parts():
            if widget in self._hidden:
                kept = not compact or (steps and widget in self._steps)
                shown = kept and widget.property("gimapWanted") is not False
            else:  # (the separator of the actions is hidden only while they are on the second row)
                shown = widget is self._separator or not widget.isHidden()
            if shown:
                need += self._name_room(compact) if widget is self._filler else least_width(widget)
                parts += 1
        for index, (button, full, brief) in enumerate(self._texts):  # the texts they would have, against those they have
            if not button.isHidden():
                metrics = button.fontMetrics()
                wanted, now = tr(brief if index < count else full), tr(brief if index < self.shortened else full)
                # measured as QPushButton measures its text: rounded up (horizontalAdvance rounds to the nearest,
                # which differs by a pixel where a font's widths are fractional, as on Linux)
                need += (metrics.size(Qt.TextShowMnemonic, wanted).width()
                         - metrics.size(Qt.TextShowMnemonic, now).width())
        layout = self.layout()
        margins = layout.contentsMargins() if layout is not None else self.contentsMargins()
        spacing = max(0, self._row.spacing() if self._row is not None else layout.spacing() if layout is not None else 0)
        return need + margins.left() + margins.right() + spacing * max(0, parts - 1)

    def _name_room(self, compact: bool) -> int:
        """The least width of the file name: its own least in the compact row, else up to ``NAME_ROOM``."""
        if compact or self._filler is None:
            return self._filler_least
        return max(self._filler_least, min(NAME_ROOM, self._filler.sizeHint().width()))

    def full_need(self) -> int:
        """``row_need()``: what the full row needs."""
        return self.row_need()

    def _fit(self) -> None:
        """Choose the state for the room there is (a few px more are needed to go back to a wider state, so a
        width at the edge never flips the bar to and fro)."""
        room = self.contentsRect().width()

        def lacks(need: int, now: bool) -> bool:
            return room < need + (FULL_AGAIN if now else 0)

        compact = self.width() < COMPACT_WIDTH or lacks(self.row_need(short=True), bool(self.compact))
        count = len(self._texts)
        if not compact:  # as few short texts as make the row fit (more room to give one back)
            count = next((number for number in range(len(self._texts) + 1)
                          if not lacks(self.row_need(short=number), number < self.shortened)), count)
        if self._filler is not None:
            self._filler.setMinimumWidth(self._name_room(compact))
        self._apply(compact)
        self._shorten(count)
        self._wrap(compact and lacks(self.row_need(compact=True, steps=True), self.wrapped))
        self._place_steps(room)

    def _second_need(self) -> int:
        """The least width (px) of the second row with the actions shown and the wanted steps."""
        widgets = [widget for widget in self._actions if not widget.isHidden()]
        widgets += [widget for widget in self._steps if widget.property("gimapWanted") is not False]
        layout = self.layout()
        margins = layout.contentsMargins() if layout is not None else self.contentsMargins()
        spacing = max(0, self._second.spacing()) if self._second is not None else 0
        return (sum(least_width(widget) for widget in widgets) + margins.left() + margins.right()
                + spacing * max(0, len(widgets) - 1))

    def _restore_steps(self) -> None:
        """The steps back at their places in the first row (nothing when they are there)."""
        if not self._step_slots or self._row is None or self._second is None:
            self._step_slots = []
            return
        for index, widget in sorted(self._step_slots, key=lambda slot: slot[0]):
            self._second.removeWidget(widget)
            self._row.insertWidget(index, widget)
        self._step_slots = []

    def _place_steps(self, room: int) -> None:
        """The steps at the start of the second row while wrapped and they fit there, else back in the first row;
        shown where they are (``shown``)."""
        if not self._steps or self._row is None or self._second is None:
            return
        wanted = any(widget.property("gimapWanted") is not False for widget in self._steps)
        below = self.wrapped and wanted and self._second_need() <= room - (0 if self.steps_below() else FULL_AGAIN)
        if below and not self._step_slots:
            self._step_slots = [(self._row.indexOf(widget), widget) for widget in self._steps]
            for position, widget in enumerate(self._steps):
                self._row.removeWidget(widget)
                self._second.insertWidget(position, widget)
        elif not below:
            self._restore_steps()
        for widget in self._steps:
            show = self.shown(widget, widget.property("gimapWanted") is not False)
            if widget.isHidden() == show:
                widget.setVisible(show)

    def _apply(self, compact: bool) -> None:
        """The compact row or not: its parts left out, and its texts (short with it, full without)."""
        if compact == self.compact:
            return
        self.compact = compact
        for widget in self._hidden:
            widget.setVisible(not compact and widget.property("gimapWanted") is not False)
        self.shortened = -1  # so that the texts are set, also the first time
        self._shorten(len(self._texts) if compact else 0)
        if self._row is not None and self._filler is not None:
            self._row.setStretchFactor(self._filler, 1 if compact else 0)

    def _shorten(self, count: int) -> None:
        """The first ``count`` texts short, the others full."""
        if count == self.shortened:
            return
        self.shortened, self.short = count, count > 0
        for index, (button, full, brief) in enumerate(self._texts):
            _set_text(button, tr(brief if index < count else full))
            button.setToolTip(button.toolTip() or tr(full))

    def retranslate(self) -> None:
        """After a switch of the interface language: the texts of the state the bar is in, said again. A text
        the bar set itself in the other language is not one the language walker can turn back exactly (the
        short “拟合” of “Fitting” is also the Chinese of “fit”)."""
        for index, (button, full, brief) in enumerate(self._texts):
            _set_text(button, tr(brief if index < self.shortened else full))

    def _wrap(self, wrapped: bool) -> None:
        """The actions on the second row (their separator is not needed there), or back at the end of the first."""
        if wrapped == self.wrapped or self._row is None or self._second is None:
            return
        self.wrapped = wrapped
        source, target = (self._row, self._second) if wrapped else (self._second, self._row)
        if self._separator is not None:
            self._separator.setVisible(not wrapped)
        for widget in self._actions:
            source.removeWidget(widget)
            target.addWidget(widget)


def _set_text(button, text: str) -> None:
    """The text a button shows. A tool button that shows an action shows the action's icon text: set there, it stays
    when the action changes (enabled or not), and the action's menu entries keep their whole text."""
    action = button.defaultAction() if isinstance(button, QToolButton) else None
    if action is not None:
        action.setIconText(text)
    else:
        button.setText(text)


__all__ = ["COMPACT_WIDTH", "FULL_AGAIN", "CommandBar", "ElidedLabel", "least_width"]

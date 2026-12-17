"""The mouse wheel over a plot inside a panel that scrolls (the Results tab, a long step) scrolls the panel; it zooms
the plot with Ctrl held, or once the plot has the focus (clicked). A plot whose panel does not scroll — one that fills
its pane — zooms with the plain wheel as before. Like ``numeric_inputs.SafeWheelInputFilter`` for the inputs: the page
under the pointer keeps scrolling."""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QObject, Qt
from PyQt5.QtWidgets import QAbstractScrollArea, QWidget


def scrolling_ancestor(widget: QWidget):
    """The nearest panel above ``widget`` that can scroll now (its content is taller than it), else ``None``."""
    parent = widget.parentWidget()
    while parent is not None:
        if (isinstance(parent, QAbstractScrollArea) and parent.verticalScrollBarPolicy() != Qt.ScrollBarAlwaysOff
                and parent.verticalScrollBar().maximum() > 0):
            return parent
        parent = parent.parentWidget()
    return None


class PlotWheelFilter(QObject):
    """On a plot's viewport: a plain wheel scrolls the panel the plot sits in, when it can scroll."""

    def eventFilter(self, watched, event):
        if event.type() != QEvent.Wheel:
            return False
        view = watched.parentWidget()
        if view is None or view.hasFocus() or event.modifiers() & Qt.ControlModifier:
            return False  # Ctrl, or a plot clicked into: the plot zooms
        area = scrolling_ancestor(view)
        if area is None:
            return False  # nothing to scroll: the wheel zooms
        bar = area.verticalScrollBar()
        pixels, angle = event.pixelDelta().y(), event.angleDelta().y()
        movement = pixels or int((angle / 120.0) * max(24, bar.singleStep() * 3))
        bar.setValue(bar.value() - movement)
        event.accept()
        return True


def install_plot_wheel(plot_view) -> PlotWheelFilter:
    """Let the wheel over ``plot_view`` (a ``pg.PlotWidget``) scroll its panel (kept on the view)."""
    wheel = PlotWheelFilter(plot_view)
    plot_view.viewport().installEventFilter(wheel)
    plot_view._gimap_plot_wheel = wheel
    return wheel


__all__ = ["PlotWheelFilter", "install_plot_wheel", "scrolling_ancestor"]

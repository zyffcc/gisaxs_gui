"""The ranked incidence angles: a bar of the gain for each, what it would narrow, and the operator's choice."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtCore import QPointF, QRectF, QSize, Qt
from PyQt5.QtGui import QPainter, QPen
from PyQt5.QtWidgets import QGridLayout, QLabel, QPushButton, QSizePolicy, QWidget

from src.gimap.app.presentation.theme import theme_color, theme_manager


@dataclass(frozen=True)
class AngleRow:
    angle: float
    title: str
    bits: float
    low: float
    high: float
    gain: str
    narrows: str
    best: bool
    button: str
    """The text of its button (empty: none)."""
    chosen: bool = False


class GainBar(QWidget):
    """A gain against the largest one, with its range over the states it was computed for."""

    def __init__(self, row: AngleRow, largest: float, parent=None):
        super().__init__(parent)
        self._row, self._largest = row, max(largest, 1e-9)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        theme_manager().changed.connect(self._repaint)

    def _repaint(self, *_args) -> None:
        try:
            self.update()
        except RuntimeError:  # the bar is gone
            pass

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(140, 18)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(60, 18)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        area = QRectF(self.rect()).adjusted(1, 3, -1, -3)

        def at(bits: float) -> float:
            return area.left() + min(max(bits / self._largest, 0.0), 1.0) * area.width()

        painter.setPen(Qt.NoPen)
        painter.setBrush(theme_color("surface_sunken"))
        painter.drawRoundedRect(area, 3, 3)
        painter.setBrush(theme_color("accent") if self._row.best else theme_color("accent_border"))
        painter.drawRoundedRect(QRectF(area.left(), area.top(), at(self._row.bits) - area.left(), area.height()), 3, 3)
        painter.setPen(QPen(theme_color("text"), 1.4))
        y = area.center().y()
        painter.drawLine(QPointF(at(self._row.low), y), QPointF(at(self._row.high), y))


class AngleRows:
    """Fills a widget with the rows of an advice (``chosen`` of the page is told the angle of a pressed button)."""

    def __init__(self, box: QWidget, chosen):
        self._chosen = chosen
        self._grid = QGridLayout(box)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(6)
        self._grid.setColumnStretch(1, 1)
        self._grid.setColumnStretch(3, 2)
        self._box = box
        self.buttons: dict[float, QPushButton] = {}

    def show(self, rows: list[AngleRow]) -> None:
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.buttons = {}
        largest = max((row.high for row in rows), default=0.0)
        for number, row in enumerate(rows):
            title, gain, narrows = (QLabel(text, self._box) for text in (row.title, row.gain, row.narrows))
            title.setProperty("gimapRole", "strong" if row.best else "")
            narrows.setProperty("gimapRole", "muted")
            narrows.setWordWrap(True)
            for column, widget in enumerate((title, GainBar(row, largest, self._box), gain, narrows)):
                self._grid.addWidget(widget, number, column)
            if row.button:
                button = QPushButton(row.button, self._box)
                button.setObjectName(f"sprayChoose{number}")
                if row.best:
                    button.setProperty("gimapRole", "primary")
                button.setEnabled(not row.chosen)
                button.clicked.connect(lambda _checked=False, angle=row.angle: self._chosen(angle))
                self._grid.addWidget(button, number, 4)
                self.buttons[row.angle] = button


__all__ = ["AngleRow", "AngleRows", "GainBar"]

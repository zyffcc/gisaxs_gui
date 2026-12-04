"""The table of a state's values: each with its 68 % interval drawn inside the range of the model.

A value the data say little about is drawn pale; the network's estimate stays visible as a diamond beside a fit. A
click on a row shows how that value changed over the run.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPolygonF
from PyQt5.QtWidgets import QAbstractItemView, QHeaderView, QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem

from src.gimap.app.presentation.components.table_copy import enable_table_copy
from src.gimap.app.presentation.i18n import tr
from src.gimap.app.presentation.theme import theme_color

COLUMNS = ("Quantity", "Value", "68 % interval", "Range")
RANGE_TIP = "The value and its interval inside the range of the model"
INTERVAL, KEY = Qt.UserRole + 1, Qt.UserRole + 2


@dataclass(frozen=True)
class Interval:
    """Positions inside the range (0–1) and how to draw them."""

    low: float
    value: float
    high: float
    determined: bool = True
    other: float | None = None
    """The network's estimate beside a fit."""


@dataclass(frozen=True)
class Row:
    """One row: a heading (``key`` empty) or a quantity."""

    key: str
    name: str
    value: str = ""
    interval: str = ""
    drawn: Interval | None = None
    tip: str = ""


class IntervalDelegate(QStyledItemDelegate):
    def paint(self, painter: QPainter, option, index) -> None:
        shown: Interval | None = index.data(INTERVAL)
        if option.state & QStyle.State_Selected:
            painter.fillRect(option.rect, theme_color("selection"))
        if shown is None:
            return
        area = QRectF(option.rect).adjusted(8, 0, -8, 0)
        middle = area.center().y()

        def at(share: float) -> float:
            return area.left() + min(max(share, 0.0), 1.0) * area.width()

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(theme_color("surface_sunken"))
        painter.drawRoundedRect(QRectF(area.left(), middle - 3, area.width(), 6), 3, 3)
        color = theme_color("accent")
        band = QColor(color)
        band.setAlpha(150 if shown.determined else 55)
        painter.setBrush(band)
        left, right = at(shown.low), at(shown.high)
        painter.drawRoundedRect(QRectF(left, middle - 3, max(right - left, 3.0), 6), 3, 3)
        if shown.other is not None:
            x = at(shown.other)
            painter.setBrush(theme_color("surface"))
            painter.setPen(theme_color("text_muted"))
            painter.drawPolygon(QPolygonF([QPointF(x, middle - 5), QPointF(x + 4, middle), QPointF(x, middle + 5),
                                           QPointF(x - 4, middle)]))
        painter.setPen(theme_color("surface"))
        painter.setBrush(color if shown.determined else theme_color("text_faint"))
        painter.drawEllipse(QPointF(at(shown.value), middle), 4.5, 4.5)
        painter.restore()

    def sizeHint(self, option, index) -> QSize:  # noqa: N802 - Qt API
        return QSize(120, super().sizeHint(option, index).height())


class ValuesTable(QTableWidget):
    quantityChosen = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(0, len(COLUMNS), parent)
        self.verticalHeader().hide()
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setShowGrid(False)
        self.setItemDelegateForColumn(3, IntervalDelegate(self))
        header = self.horizontalHeader()
        for column in range(3):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setMinimumSectionSize(60)
        enable_table_copy(self)
        self._rows: list[Row] = []
        self._chosen = ""
        self._filling = False
        self.refresh_language()
        self.itemSelectionChanged.connect(self._selection_changed)

    def refresh_language(self) -> None:
        self.setHorizontalHeaderLabels([tr(column) for column in COLUMNS])
        self.horizontalHeaderItem(3).setToolTip(tr(RANGE_TIP))

    def chosen(self) -> str:
        return self._chosen

    def choose(self, key: str) -> None:
        """Select the row of a quantity (its course is shown)."""
        self._chosen = key
        for number, row in enumerate(self._rows):
            if row.key == key:
                self._filling = True
                self.selectRow(number)
                self._filling = False
                return

    def set_rows(self, rows: list[Row]) -> None:
        self._filling = True
        self._rows = list(rows)
        self.setRowCount(len(rows))
        for number, row in enumerate(rows):
            heading = not row.key
            for column, text in enumerate((row.name, row.value, row.interval, "")):
                item = QTableWidgetItem(text)
                item.setToolTip(row.tip)
                item.setData(KEY, row.key)
                if heading:
                    item.setFlags(Qt.ItemIsEnabled)
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                elif column == 1:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if column == 3:
                    item.setData(INTERVAL, row.drawn)
                self.setItem(number, column, item)
        self._filling = False
        self.choose(self._chosen)

    def _selection_changed(self) -> None:
        if self._filling:
            return
        items = self.selectedItems()
        key = items[0].data(KEY) if items else ""
        if key and key != self._chosen:
            self._chosen = key
            self.quantityChosen.emit(key)


__all__ = ["Interval", "IntervalDelegate", "Row", "ValuesTable"]

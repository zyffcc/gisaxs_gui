"""Read-only, virtual comparison of input and analyzed pixels."""
from PyQt5.QtCore import QAbstractTableModel, Qt
from PyQt5.QtWidgets import QAbstractItemView, QTableView

from src.gimap.app.presentation.components.table_copy import enable_table_copy
from src.gimap.app.presentation.i18n import current_language, language_changed, tr, trf


def number(value):
    if value is None:
        return "—"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class PixelModel(QAbstractTableModel):
    headers = ("Frame", "Input type", "Input min", "Input max", "Input < 0", "Invalid", "Hot pixels",
               "Analysis min", "Analysis max", "Analysis valid")

    def __init__(self, parent):
        super().__init__(parent)
        self.rows = self.requests = ()
        language_changed().connect(self.refresh_language)

    def refresh_language(self):
        self.headerDataChanged.emit(Qt.Horizontal, 0, len(self.headers) - 1)
        if self.rows:
            self.dataChanged.emit(self.index(0, 1), self.index(len(self.rows) - 1, 1))

    def replace(self, rows=(), requests=()):
        self.beginResetModel()
        self.rows, self.requests = rows, requests
        self.endResetModel()

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.UserRole and orientation == Qt.Horizontal:
            return tr(self.headers[section])
        if role == Qt.DisplayRole:
            if orientation == Qt.Horizontal:
                title = tr(self.headers[section])
                if current_language() == "zh" and self.headers[section].startswith(("Input ", "Analysis ")):
                    return title[:2] + "\n" + title[2:]
                return title.replace(" ", "\n", 1)
            return f"#{section + 1}"

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.ToolTipRole, Qt.TextAlignmentRole):
            return None
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        row, req = self.rows[index.row()], self.requests[index.row()]
        stats = row.detector
        kind = tr("Sum") if stats.summed else stats.dtype or "—"
        cell = (req.frame_index + 1, kind, stats.minimum, stats.maximum, stats.negatives,
                stats.invalid, stats.hot, row.minimum, row.maximum, stats.analysis_valid)[index.column()]
        if role == Qt.ToolTipRole:
            return str(trf("{value} · {path} · Frame {n}", value=number(cell), path=str(req.path), n=req.frame_index + 1))
        return number(cell)


class PixelTable(QTableView):
    def __init__(self, parent):
        super().__init__(parent)
        self.setModel(PixelModel(self))
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.horizontalHeader().setResizeContentsPrecision(24)
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setMinimumSectionSize(34)
        self.verticalHeader().setDefaultSectionSize(24)
        self.setMinimumHeight(118)
        self.setMaximumHeight(184)
        enable_table_copy(self)
        self.hide()

    def display(self, rows, requests):
        self.model().replace(rows, requests)
        self.show()
        self.resizeColumnsToContents()

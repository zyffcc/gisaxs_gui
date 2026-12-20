"""Read-only inspection of a single exported peak table across file entry points."""

from pathlib import Path

from PyQt5.QtCore import QAbstractTableModel, Qt
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QHeaderView, QLabel, QStyledItemDelegate, QTableView, QVBoxLayout

from src.gimap.shared.peak_tables import INVALID, read_peak_table

from .components import show_toast
from .components.table_copy import enable_table_copy
from .i18n import DATA_HEADERS, language_changed, tr, trf
from .theme import set_role


class _PeakRows(QAbstractTableModel):
    # Put position, spacing and the quality flag together even on a small screen.
    columns = (0, 2, 9, 1, 3, 4, 5, 6, 7, 8)
    titles = ("q (Å⁻¹)", "d (Å)", "flags", "σq (Å⁻¹)", "σd (Å)", "FWHM (Å⁻¹)", "σFWHM (Å⁻¹)", "area", "σarea", "SNR")

    def __init__(self, rows, parent):
        super().__init__(parent)
        self.rows = rows

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role):
        if role == Qt.DisplayRole:
            return self.titles[section] if orientation == Qt.Horizontal else str(section + 1)

    def data(self, index, role):
        if index.isValid() and role in (Qt.DisplayRole, Qt.ToolTipRole):
            return self.rows[index.row()][self.columns[index.column()]]


class _Reading(QStyledItemDelegate):
    """Shorten the on-screen numbers only. Clipboard and tooltips use the CSV text."""

    def displayText(self, value, locale):
        if not value:
            return ""
        try:
            return format(float(value), ".6g")
        except ValueError:
            return value


class PeakTableDialog(QDialog):
    def __init__(self, path, peaks, parent):
        super().__init__(parent)
        self.peaks = peaks
        self.name = Path(path).name
        self.resize(950, 565)
        layout = QVBoxLayout(self)
        self.title, self.checks, self.warning, self.note = (QLabel(self) for _ in range(4))
        for label in (self.title, self.checks, self.warning, self.note):
            label.setWordWrap(True)
            label.setTextFormat(Qt.PlainText)
            layout.addWidget(label)
        set_role(self.title, "strong")
        set_role(self.warning, "warning")
        self.table = QTableView(self)
        self.table.setProperty(DATA_HEADERS, True)
        self.table.setModel(_PeakRows(peaks.rows, self.table))
        self.table.setWordWrap(False)
        self.table.setHorizontalScrollMode(QTableView.ScrollPerPixel)
        self.table.setItemDelegate(_Reading(self.table))
        self.table.horizontalHeader().setMinimumSectionSize(self.fontMetrics().horizontalAdvance("0.123456") + 12)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setMinimumSectionSize(20)
        self.table.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 6)
        enable_table_copy(self.table)
        layout.addWidget(self.table, 1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        language_changed().connect(self.refresh_language)
        self.refresh_language()

    def refresh_language(self, *_):
        self.setWindowTitle(trf("GIWAXS peak table · {name}", name=self.name))
        flagged = sum(bool(row[-1]) for row in self.peaks.rows)
        self.title.setText(trf("{total} peaks · {flagged} flagged · Read only", total=len(self.peaks.rows),
                                flagged=flagged))
        states = {"conflict": tr("conflict"), "within_tolerance": tr("within tolerance"),
                  "unverified": tr("unverified")}
        wave, distance, angle = [states[key] for key in self.peaks.checks]
        self.checks.setText(trf("File header checks · Incidence angle {angle} · Wavelength {wave} · Distance {distance}",
                                 angle=angle, wave=wave, distance=distance))
        messages = []
        if "conflict" in self.peaks.checks:
            messages.append(tr("Check the conflicting geometry against the measurement log before comparing q or d."))
        if self.peaks.review_angle and self.peaks.checks[2] != "conflict":
            messages.append(tr("Check the incidence angle before using these peaks."))
        if self.peaks.truncated:
            messages.append(tr("The peak search reached its limit. Other peaks may be missing."))
        if self.peaks.truncated is None:
            messages.append(tr("The table does not say whether the peak search reached its limit."))
        self.warning.setText(" ".join(messages))
        self.warning.setVisible(bool(messages))
        note = tr("These are discrete peaks. Fitting and Compare need a measured intensity curve I(q).")
        if self.peaks.limited:
            note += " " + tr("This copy omits the original settings. Ask the sender for the analysis record.")
        else:
            note += " " + tr("This view shows measurements and flags only. See the CSV for the full record.")
        if flagged:
            note += " " + tr("Check flagged rows in the report. poor_fit indicates a poor fit.")
        self.note.setText(note + " " + tr("Hover or copy for the original values. The display uses six significant digits."))
        self.buttons.button(QDialogButtonBox.Close).setText(tr("Close"))


def show_peak_table(parent, paths):
    """True means this selection was handled without replacing a workspace's current data."""
    if len(paths) != 1:
        return False
    try:
        table = read_peak_table(paths[0])
    except OSError:
        return False  # Let the regular importer explain the file access problem.
    except ValueError:
        show_toast(parent, tr(INVALID), level="warning")
        return True
    if table is None:
        return False
    dialog = PeakTableDialog(paths[0], table, parent)
    try:
        dialog.exec_()
    finally:
        dialog.deleteLater()
    return True

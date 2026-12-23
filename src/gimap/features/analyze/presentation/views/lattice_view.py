"""Static layout of the Lattice window of Analyze (GISAXS): an ordered structure in the film, its spacing and how the
positions of its reflections are drawn. The behaviour is in ``lattice_dialog.py``."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components.table_copy import enable_table_copy

from ...domain.mesophase_lattice import STRUCTURES

COLUMNS = ("Reflection index", "q∥ (Å⁻¹)", "qz in the film (Å⁻¹)", "qz of T (Å⁻¹)", "qz of R (Å⁻¹)", "αf of T (°)",
           "αf of R (°)")


def make_lattice_button(parent: QWidget) -> QToolButton:
    """The button of the image toolbar that opens the Lattice window (GISAXS frames)."""
    button = QToolButton(parent)
    button.setObjectName("analyzeLatticeButton")
    button.setText("Lattice")
    button.setCheckable(True)
    button.setToolTip("Draw where the reflections of an ordered film (lamellae, cylinders, BCC or FCC spheres) appear, "
                      "with refraction and the reflected channel")
    return button


def _spin(parent: QWidget, low: float, high: float, value: float, decimals: int, suffix: str) -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent)
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    spin.setSuffix(suffix)
    return spin


class LatticeView:
    """``setup_ui(dialog)`` builds the window."""

    def setup_ui(self, dialog) -> None:
        dialog.setObjectName("analyzeLatticeWindow")
        dialog.setWindowTitle("Lattice of an Ordered Film")
        dialog.resize(660, 620)
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        self.structure_combo = QComboBox(dialog)
        for structure in STRUCTURES:
            self.structure_combo.addItem(structure.name, structure.key)
        form.addRow("Structure", self.structure_combo)
        self.origin_label = QLabel(dialog)
        self.origin_label.setObjectName("analyzeLatticeOrigin")
        self.origin_label.setWordWrap(True)
        self.origin_label.setProperty("gimapRole", "muted")
        self.origin_label.setVisible(False)
        form.addRow("", self.origin_label)
        spacing = QHBoxLayout()
        self.spacing_spin = _spin(dialog, 1.0, 1000.0, 20.0, 3, " nm")
        self.spacing_spin.setToolTip("d₁ of the first reflection: the lamellar period, d₁₀ of the cylinders, d₁₁₀ of "
                                     "BCC or d₁₁₁ of FCC (2π/q₁)")
        self.length_label = QLabel(dialog)
        self.length_label.setProperty("gimapRole", "muted")
        spacing.addWidget(self.spacing_spin)
        spacing.addWidget(self.length_label, 1)
        form.addRow("First spacing d₁", spacing)
        self.scale_spin = _spin(dialog, 0.3, 2.0, 1.0, 4, "")
        self.scale_spin.setSingleStep(0.01)
        self.scale_spin.setToolTip("The lattice's spacing normal to the substrate divided by its spacing in the plane: "
                                   "below 1 for a film that shrank on drying or calcination. d₁ is the spacing before "
                                   "it shrank, s·d₁ the one normal to the substrate; the spots move to q_z / s")
        scale = QHBoxLayout()
        scale.addWidget(self.scale_spin)
        self.normal_label = QLabel(dialog)
        self.normal_label.setObjectName("analyzeLatticeNormal")
        self.normal_label.setProperty("gimapRole", "muted")
        scale.addWidget(self.normal_label, 1)
        form.addRow("Spacing normal ÷ in plane", scale)
        self.critical_spin = _spin(dialog, 0.0, 2.0, 0.0, 3, " °")
        self.critical_spin.setSpecialValueText("as Mask & corrections")
        self.critical_spin.setToolTip("Critical angle of the film, which refracts the scattered waves; at 0 the one "
                                      "of Mask & corrections ▸ Refraction in the film, if ticked")
        form.addRow("αc of the film", self.critical_spin)
        self.transmitted_check = QCheckBox("T: scattered from the incident wave (filled)", dialog)
        self.transmitted_check.setChecked(True)
        self.reflected_check = QCheckBox("R: scattered from the wave the substrate reflected (hollow)", dialog)
        self.reflected_check.setChecked(True)
        self.reflected_check.setToolTip("Each spot and Bragg sheet appears twice: R lies about 2 k_z,i higher in q_z "
                                        "than T (the distorted-wave Born approximation)")
        form.addRow(self.transmitted_check)
        form.addRow(self.reflected_check)
        self.show_check = QCheckBox("Show on the image and the cuts", dialog)
        self.show_check.setChecked(True)
        form.addRow(self.show_check)
        layout.addLayout(form)
        refine = QHBoxLayout()
        self.refine_button = QPushButton("Refine from the Frame", dialog)
        self.refine_button.setObjectName("analyzeLatticeRefine")
        self.refine_button.setToolTip("Find the spots drawn on the frame and fit d₁ and s (and αc, if ticked) to their "
                                      "positions; start with the drawn spots near the bright ones")
        self.critical_fit_check = QCheckBox("Also fit αc", dialog)
        self.critical_fit_check.setToolTip("αc moves the spots up as a smaller s does; it is fitted only when T and R "
                                           "spots of two rows or more are found, and kept when the two cannot be told "
                                           "apart")
        self.apply_fit_button = QPushButton("Apply", dialog)
        self.apply_fit_button.setToolTip("Put the refined values in the fields above")
        self.undo_fit_button = QPushButton("Undo", dialog)
        self.undo_fit_button.setToolTip("Put back the values from before Apply")
        refine.addWidget(self.refine_button)
        refine.addWidget(self.critical_fit_check)
        refine.addStretch(1)
        refine.addWidget(self.apply_fit_button)
        refine.addWidget(self.undo_fit_button)
        layout.addLayout(refine)
        self.fit_label = QLabel(dialog)
        self.fit_label.setObjectName("analyzeLatticeFit")
        self.fit_label.setWordWrap(True)
        self.fit_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.fit_label)
        self.note_label = QLabel(dialog)
        self.note_label.setObjectName("analyzeLatticeNote")
        self.note_label.setWordWrap(True)
        self.note_label.setProperty("gimapRole", "muted")
        self.note_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.note_label)
        self.table = QTableWidget(0, len(COLUMNS), dialog)
        self.table.setObjectName("analyzeLatticeTable")
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        enable_table_copy(self.table)
        layout.addWidget(self.table, 1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Close, dialog)
        layout.addWidget(self.buttons)
        for button in dialog.findChildren(QPushButton):  # (Return in a field applies it, not Close or Refine)
            button.setAutoDefault(False)
            button.setDefault(False)


__all__ = ["COLUMNS", "LatticeView", "make_lattice_button"]

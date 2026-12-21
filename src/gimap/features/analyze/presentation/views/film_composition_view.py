"""Layout of the film composition dialog (``film_composition_dialog.py``)."""

from __future__ import annotations

from PyQt5.QtWidgets import QComboBox, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout

from src.gimap.app.presentation.components.spin_input import NumberEdit


class FilmCompositionView:
    def setup_film_composition(self) -> None:
        self.setWindowTitle("Film from Its Composition")
        layout = QVBoxLayout(self)
        intro = QLabel("δ, β and the critical angle αc of a film from its chemical formula and mass density, or from "
                       "a phase in Phases, at the wavelength of the frame (Henke's scattering factors).", self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.source_combo = QComboBox(self)  # the formula typed, or a phase of Phases (shown when one is loaded)
        self.source_combo.setToolTip(
            "A phase gives the composition and density of its crystal (the CIF's formula and cell): a porous or mixed "
            "film is less dense, with a smaller δ and αc")
        form.addRow("From", self.source_combo)
        self.formula_edit = QLineEdit(self)
        self.formula_edit.setPlaceholderText("CH3NH3PbI3")
        self.formula_edit.setToolTip(
            "The chemical formula: element symbols with counts, parentheses, MA and FA for the perovskite cations "
            "(FA0.85MA0.15PbI3). δ and β follow from Henke's scattering factors of H, C, N, O, Na, Si, Ca, I, Au and "
            "Pb at the wavelength of the frames.")
        self.density_edit = NumberEdit("", self)
        self.density_edit.setPlaceholderText("g/cm³")
        self.density_edit.setToolTip("The mass density of the film in g/cm³ (MAPbI₃ about 4.1; a porous film less).")
        form.addRow("Formula", self.formula_edit)
        form.addRow("Density (g/cm³)", self.density_edit)
        layout.addLayout(form)
        self.feedback = QLabel("", self)
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        layout.addWidget(self.buttons)
        self.resize(420, self.sizeHint().height())


__all__ = ["FilmCompositionView"]

"""Layout of the film dialog of the Series depth (``depth_film_dialog.py``)."""

from __future__ import annotations

from PyQt5.QtWidgets import (
    QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QRadioButton, QVBoxLayout,
)

from src.gimap.app.presentation.components.spin_input import NumberEdit


class DepthFilmView:
    def setup_depth_film(self) -> None:
        self.setWindowTitle("Film for the Penetration Depth")
        layout = QVBoxLayout(self)
        intro = QLabel("The penetration depth Λ at each incidence angle needs the film's refractive index "
                       "n = 1 − δ + iβ at the wavelength of the frames.", self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.wavelength_label = QLabel("", self)
        self.wavelength_label.setWordWrap(True)
        self.wavelength_label.setProperty("gimapRole", "muted")
        layout.addWidget(self.wavelength_label)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.cif_radio = QRadioButton("From a CIF of the film", self)
        self.cif_label = QLabel("", self)
        self.cif_label.setProperty("gimapRole", "muted")
        self.cif_button = QPushButton("Choose CIF…", self)
        grid.addWidget(self.cif_radio, 0, 0)
        grid.addWidget(self.cif_label, 0, 1)
        grid.addWidget(self.cif_button, 0, 2)
        self.formula_radio = QRadioButton("Composition and density", self)
        self.formula_edit = QLineEdit(self)
        self.formula_edit.setPlaceholderText("CH3NH3PbI3")
        self.formula_edit.setToolTip(
            "The chemical formula: element symbols with counts, parentheses, MA and FA for the perovskite cations "
            "(FA0.85MA0.15PbI3). δ and β follow from Henke's scattering factors of H, C, N, O, Na, Si, Ca, I, Au and "
            "Pb at the wavelength of the frames.")
        self.density_edit = NumberEdit("", self)
        self.density_edit.setPlaceholderText("g/cm³")
        self.density_edit.setToolTip("The mass density of the film in g/cm³ (MAPbI₃ about 4.1; a porous film less).")
        composition = QHBoxLayout()
        composition.addWidget(self.formula_edit, 2)
        composition.addWidget(self.density_edit, 1)
        grid.addWidget(self.formula_radio, 1, 0)
        grid.addLayout(composition, 1, 1, 1, 2)
        self.entered_radio = QRadioButton("δ and β (× 10⁻⁶)", self)
        self.delta_edit, self.beta_edit = NumberEdit("", self), NumberEdit("", self)
        self.delta_edit.setPlaceholderText("δ")
        self.beta_edit.setPlaceholderText("β")
        typed = QHBoxLayout()
        typed.addWidget(self.delta_edit)
        typed.addWidget(self.beta_edit)
        grid.addWidget(self.entered_radio, 2, 0)
        grid.addLayout(typed, 2, 1, 1, 2)
        self.critical_radio = QRadioButton("Critical angle αc (°)", self)
        self.critical_edit = NumberEdit("", self)
        self.critical_edit.setPlaceholderText("αc")
        grid.addWidget(self.critical_radio, 3, 0)
        grid.addWidget(self.critical_edit, 3, 1, 1, 2)
        layout.addLayout(grid)
        note = QLabel("With only αc, β is taken as δ / 100: Λ is right below αc, and above it, where absorption "
                      "limits it, several times too large for a film of heavy elements (Pb, I). Give the composition "
                      "for Λ above αc.", self)
        note.setWordWrap(True)
        note.setProperty("gimapRole", "muted")
        layout.addWidget(note)
        self.feedback = QLabel("", self)
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        layout.addWidget(self.buttons)
        self.resize(460, self.sizeHint().height())


__all__ = ["DepthFilmView"]

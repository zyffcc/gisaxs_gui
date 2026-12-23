"""Layout of the film composition dialog (``film_composition_dialog.py``)."""

from __future__ import annotations

from PyQt5.QtWidgets import QCheckBox, QComboBox, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QVBoxLayout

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
        self.material_combo = QComboBox(self)  # Custom, then the common materials (filled by the dialog)
        self.material_combo.setToolTip(
            "Fills the formula and the bulk density of a common material: change the density for a porous or "
            "spin-coated film")
        form.addRow("Material", self.material_combo)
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
        self.mixture_check = QCheckBox("Mix with a second material", self)
        self.mixture_check.setToolTip(
            "A blend or a block copolymer of two materials: δ and β of the two weighted by their volumes")
        form.addRow("", self.mixture_check)
        self.second_combo = QComboBox(self)  # the common materials (filled by the dialog)
        form.addRow("Second material", self.second_combo)
        self.fraction_edit = NumberEdit("0.5", self)
        self.fraction_edit.setToolTip("The volume fraction of the first material, between 0 and 1 (0.7 for 70 vol%).")
        form.addRow("Volume fraction of the first material", self.fraction_edit)
        self.mixture_rows = (self.second_combo, self.fraction_edit)
        layout.addLayout(form)
        self.feedback = QLabel("", self)
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        layout.addWidget(self.buttons)
        self.resize(480, self.sizeHint().height())


__all__ = ["FilmCompositionView"]

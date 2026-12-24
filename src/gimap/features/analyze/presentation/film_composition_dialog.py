"""δ, β and αc of a film from its formula and density (``application.series_depth.film_from_formula``; a common
material fills both), of two such materials mixed by volume (``film_mixture``), or from a phase loaded in Phases
(``film_from_phase``: its CIF's composition and cell, a crystal's density): fills the film's critical angle
(Corrections ▸ Refraction in the film) or its δ and β (Intensity corrections ▸ Absorption in the film) with what the
person knows of the film."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QFormLayout

from src.gimap.app.presentation.i18n import apply_to, current_language, language_changed, tr, trf
from src.gimap.shared.material_optics import FILM_PRESETS, MATERIALS

from ..application.series_depth import DepthFilm, film_from_formula, film_from_phase, film_mixture
from .depth_film_dialog import NEEDS_DENSITY, NO_WAVELENGTH, RESULT, assumed_text, fit_height
from .texts import message_text
from .views.film_composition_view import FilmCompositionView

AT_WAVELENGTH = " at {value} Å"
TYPED = "Formula and density"
PHASE = "Phase {name} (its CIF)"
CRYSTAL = ("The density of the crystal in the CIF: a porous or mixed film is less dense, with a smaller αc. Type its "
           "formula and density when you know them.")
CUSTOM = "Custom"
PRESET = "{name}: {formula}, {density} g/cm³"
RESULT_NO_BETA = "δ = {delta} × 10⁻⁶, αc = {alpha_c}°"
NO_BETA_LIGHT = (" (GIMaP's table has no row for {elements}: f₁ is taken as the atomic number, within 3 % for these "
                 "light elements; β is not known and is left empty for you to type)")
NO_BETA_ELEMENT = (" (GIMaP holds no absorption factor f₂ of an element of this composition: β is left empty for "
                   "you to type)")
MIXED = ("Mixed by volume: δ and β of the two materials (αc {first}° and {second}° alone) weighted by their volumes, "
         "and αc = √(2δ) of the mixture.")


def _preset_text(key: str) -> str:
    material = MATERIALS[key]
    return trf(PRESET, name=tr(material.label), formula=material.formula, density=f"{material.density:g}")


class FilmCompositionDialog(QDialog, FilmCompositionView):
    def __init__(self, parent, *, wavelength_angstrom: Optional[float], formula: str = "", density: str = "",
                 phases=(), phase: str = "", mixture: tuple = ("", ""), absorption: bool = False):
        """``phases``: the ``PhaseSpec`` of Phases; ``phase``: the one chosen before (none, with a formula typed: the
        formula; else the first phase); ``mixture``: the second material (a key of ``MATERIALS``, ``""``: none) and
        the volume fraction of the first chosen before; ``absorption``: for the absorption correction, which takes
        no assumed β (one not known is shown as left to type)."""
        super().__init__(parent)
        self.film: Optional[DepthFilm] = None
        self._absorption = bool(absorption)
        self._wavelength = wavelength_angstrom
        self._phases = tuple(phases)
        self.setup_film_composition()
        self.material_combo.addItem(CUSTOM, "")
        for key in FILM_PRESETS:
            self.material_combo.addItem(_preset_text(key), key)
            self.second_combo.addItem(_preset_text(key), key)
        self.formula_edit.setText(formula)
        self.density_edit.setText(density)
        self._show_material()
        second, fraction = (tuple(mixture) + ("", ""))[:2]
        if second in FILM_PRESETS:
            self.second_combo.setCurrentIndex(self.second_combo.findData(second))
            self.fraction_edit.setText(str(fraction or "0.5"))
            self.mixture_check.setChecked(True)
        self._show_mixture()
        names = [str(spec.name) for spec in self._phases]
        self.source_combo.addItem(TYPED, "")
        for name in names:
            self.source_combo.addItem(trf(PHASE, name=name), name)
        start = names.index(phase) + 1 if phase in names else (1 if names and not formula.strip() else 0)
        self.source_combo.setCurrentIndex(start)
        self._show_source(bool(names))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        for edit in (self.formula_edit, self.density_edit):
            edit.textChanged.connect(lambda _text: (self._show_material(), self._check()))
        self.material_combo.activated.connect(self._fill_material)
        self.mixture_check.toggled.connect(lambda _on: (self._show_mixture(), self._check()))
        self.second_combo.currentIndexChanged.connect(lambda _index: self._check())
        self.fraction_edit.textChanged.connect(lambda _text: self._check())
        self.source_combo.currentIndexChanged.connect(lambda _index: self._check())
        language_changed().connect(self.refresh_language)
        self.finished.connect(self._finished)
        self.refresh_language()

    def _finished(self, *_) -> None:
        try:
            language_changed().disconnect(self.refresh_language)
        except (TypeError, RuntimeError):
            pass

    @property
    def phase_name(self) -> str:
        """The phase chosen (``""``: the formula typed)."""
        return str(self.source_combo.currentData() or "")

    def _show_source(self, shown: bool) -> None:
        self._show_row(self.source_combo, shown)

    def _show_row(self, field, shown: bool) -> None:
        field.setVisible(shown)
        for form in self.findChildren(QFormLayout):
            label = form.labelForField(field)
            if label is not None:
                label.setVisible(shown)

    def _fill_material(self, index: int) -> None:
        """A common material: its formula and bulk density into the fields (``Custom`` leaves them)."""
        key = self.material_combo.itemData(index)
        if key in MATERIALS:
            self.formula_edit.setText(MATERIALS[key].formula)
            self.density_edit.setText(format(MATERIALS[key].density, "g"))

    def _show_material(self) -> None:
        """The common material whose formula and density the fields hold, else ``Custom``."""
        formula, density = self.formula_edit.text().strip(), self.density_edit.text().strip().replace(",", ".")
        key = next((key for key in FILM_PRESETS if MATERIALS[key].formula == formula
                    and density == f"{MATERIALS[key].density:g}"), "")
        self.material_combo.setCurrentIndex(max(0, self.material_combo.findData(key)))

    def _show_mixture(self) -> None:
        for field in self.mixture_rows:
            self._show_row(field, self.mixture_check.isChecked())

    @property
    def mixture(self) -> tuple:
        """The second material and the volume fraction of the first, as ``__init__`` takes them (``("", "")``: none)."""
        if not self.mixture_check.isChecked():
            return "", ""
        return str(self.second_combo.currentData() or ""), self.fraction_edit.text().strip()

    def refresh_language(self, *_args) -> None:
        apply_to(self, current_language())
        for index in range(self.source_combo.count()):
            name = self.source_combo.itemData(index)
            self.source_combo.setItemText(index, trf(PHASE, name=name) if name else tr(TYPED))
        for combo in (self.material_combo, self.second_combo):
            for index in range(combo.count()):
                key = combo.itemData(index)
                combo.setItemText(index, _preset_text(key) if key else tr(CUSTOM))
        self._check()

    def _check(self) -> None:
        self.film, text = None, ""
        spec = next((item for item in self._phases if str(item.name) == self.phase_name), None)
        for edit in (self.formula_edit, self.density_edit, self.material_combo, self.mixture_check,
                     *self.mixture_rows):
            edit.setEnabled(spec is None)
        parts = None
        try:
            if not self._wavelength:
                raise ValueError(NO_WAVELENGTH)
            if spec is not None:
                self.film = film_from_phase(spec, self._wavelength)
            elif self.formula_edit.text().strip():
                if not self.density_edit.text().strip():
                    raise ValueError(NEEDS_DENSITY)
                density = float(self.density_edit.text().strip().replace(",", "."))
                film = film_from_formula(self.formula_edit.text(), density, self._wavelength)
                if self.mixture_check.isChecked():  # (no film taken until the mixture is complete)
                    material = MATERIALS[self.second_combo.currentData()]
                    fraction = float(self.fraction_edit.text().strip().replace(",", "."))
                    parts = (film, film_from_formula(material.formula, material.density, self._wavelength))
                    film = film_mixture(*parts, fraction)
                self.film = film
        except ValueError as exc:
            text = tr("Enter numbers.") if "could not convert" in str(exc) else message_text(exc)
        if self.film is not None and self._absorption and self.film.beta_assumed:
            text = RESULT_NO_BETA.format(delta=f"{self.film.delta * 1e6:.4g}",
                                         alpha_c=f"{self.film.critical_angle_deg:.4g}") + trf(
                AT_WAVELENGTH, value=f"{self._wavelength:.6g}")
            text += (trf(NO_BETA_LIGHT, elements=", ".join(self.film.f1_as_z)) if self.film.f1_as_z
                     else tr(NO_BETA_ELEMENT))
        elif self.film is not None:
            text = RESULT.format(delta=f"{self.film.delta * 1e6:.4g}", beta=f"{self.film.beta * 1e6:.4g}",
                                 alpha_c=f"{self.film.critical_angle_deg:.4g}") + trf(
                AT_WAVELENGTH, value=f"{self._wavelength:.6g}")
            text += assumed_text(self.film)
            if spec is not None:
                text += "\n" + tr(CRYSTAL)
            if parts is not None:
                text += "\n" + trf(MIXED, first=f"{parts[0].critical_angle_deg:.4g}",
                                    second=f"{parts[1].critical_angle_deg:.4g}")
        self.feedback.setText(text)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(self.film is not None)
        fit_height(self)


__all__ = ["FilmCompositionDialog", "NO_BETA_ELEMENT", "NO_BETA_LIGHT"]

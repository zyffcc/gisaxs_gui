"""δ, β and αc of a film from its formula and density (``application.series_depth.film_from_formula``), or from a phase
loaded in Phases (``film_from_phase``: its CIF's composition and cell, a crystal's density): fills the film's critical
angle (Corrections ▸ Refraction in the film) or its δ and β (Intensity corrections ▸ Absorption in the film) with what
the person knows of the film."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QFormLayout

from src.gimap.app.presentation.i18n import apply_to, current_language, language_changed, tr, trf

from ..application.series_depth import DepthFilm, film_from_formula, film_from_phase
from .depth_film_dialog import NEEDS_DENSITY, NO_WAVELENGTH, RESULT, assumed_text, fit_height
from .texts import message_text
from .views.film_composition_view import FilmCompositionView

AT_WAVELENGTH = " at {value} Å"
TYPED = "Formula and density"
PHASE = "Phase {name} (its CIF)"
CRYSTAL = ("The density of the crystal in the CIF: a porous or mixed film is less dense, with a smaller αc. Type its "
           "formula and density when you know them.")


class FilmCompositionDialog(QDialog, FilmCompositionView):
    def __init__(self, parent, *, wavelength_angstrom: Optional[float], formula: str = "", density: str = "",
                 phases=(), phase: str = ""):
        """``phases``: the ``PhaseSpec`` of Phases; ``phase``: the one chosen before (none, with a formula typed: the
        formula; else the first phase)."""
        super().__init__(parent)
        self.film: Optional[DepthFilm] = None
        self._wavelength = wavelength_angstrom
        self._phases = tuple(phases)
        self.setup_film_composition()
        self.formula_edit.setText(formula)
        self.density_edit.setText(density)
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
            edit.textChanged.connect(lambda _text: self._check())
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
        self.source_combo.setVisible(shown)
        for form in self.findChildren(QFormLayout):
            label = form.labelForField(self.source_combo)
            if label is not None:
                label.setVisible(shown)

    def refresh_language(self, *_args) -> None:
        apply_to(self, current_language())
        for index in range(self.source_combo.count()):
            name = self.source_combo.itemData(index)
            self.source_combo.setItemText(index, trf(PHASE, name=name) if name else tr(TYPED))
        self._check()

    def _check(self) -> None:
        self.film, text = None, ""
        spec = next((item for item in self._phases if str(item.name) == self.phase_name), None)
        for edit in (self.formula_edit, self.density_edit):
            edit.setEnabled(spec is None)
        try:
            if not self._wavelength:
                raise ValueError(NO_WAVELENGTH)
            if spec is not None:
                self.film = film_from_phase(spec, self._wavelength)
            elif self.formula_edit.text().strip():
                if not self.density_edit.text().strip():
                    raise ValueError(NEEDS_DENSITY)
                density = float(self.density_edit.text().strip().replace(",", "."))
                self.film = film_from_formula(self.formula_edit.text(), density, self._wavelength)
        except ValueError as exc:
            text = tr("Enter numbers.") if "could not convert" in str(exc) else message_text(exc)
        if self.film is not None:
            text = RESULT.format(delta=f"{self.film.delta * 1e6:.4g}", beta=f"{self.film.beta * 1e6:.4g}",
                                 alpha_c=f"{self.film.critical_angle_deg:.4g}") + trf(
                AT_WAVELENGTH, value=f"{self._wavelength:.6g}")
            text += assumed_text(self.film)
            if spec is not None:
                text += "\n" + tr(CRYSTAL)
        self.feedback.setText(text)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(self.film is not None)
        fit_height(self)


__all__ = ["FilmCompositionDialog"]

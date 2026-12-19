"""δ, β and αc of a film from its formula and density (``application.series_depth.film_from_formula``): fills the
film's critical angle (Corrections ▸ Refraction in the film) or its δ and β (Intensity corrections ▸ Absorption in the
film) with what the person knows of the film."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from src.gimap.app.presentation.i18n import apply_to, current_language, language_changed, tr, trf

from ..application.series_depth import DepthFilm, film_from_formula
from .depth_film_dialog import NEEDS_DENSITY, NO_WAVELENGTH, RESULT
from .texts import message_text
from .views.film_composition_view import FilmCompositionView

AT_WAVELENGTH = " at {value} Å"


class FilmCompositionDialog(QDialog, FilmCompositionView):
    def __init__(self, parent, *, wavelength_angstrom: Optional[float], formula: str = "", density: str = ""):
        super().__init__(parent)
        self.film: Optional[DepthFilm] = None
        self._wavelength = wavelength_angstrom
        self.setup_film_composition()
        self.formula_edit.setText(formula)
        self.density_edit.setText(density)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        for edit in (self.formula_edit, self.density_edit):
            edit.textChanged.connect(lambda _text: self._check())
        language_changed().connect(self.refresh_language)
        self.refresh_language()

    def refresh_language(self, *_args) -> None:
        apply_to(self, current_language())
        self._check()

    def _check(self) -> None:
        self.film, text = None, ""
        try:
            if not self._wavelength:
                raise ValueError(NO_WAVELENGTH)
            if self.formula_edit.text().strip():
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
        self.feedback.setText(text)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(self.film is not None)


__all__ = ["FilmCompositionDialog"]

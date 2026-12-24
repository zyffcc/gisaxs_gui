"""The film the Series depth is computed in: from a CIF at the frames' wavelength, typed δ and β, or the critical
angle with β assumed (``application/series_depth.py``). Offered first: what Mask & Corrections already holds."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QFileDialog

from src.gimap.app.presentation.i18n import apply_to, current_language, language_changed, tr, trf

from ..application.series_depth import (
    DepthFilm, film_entered, film_from_cif, film_from_critical_angle, film_from_formula,
)
from .texts import message_text
from .views.depth_film_view import DepthFilmView

WAVELENGTH = "Wavelength {value} Å, from the geometry of the frame on screen."
NO_WAVELENGTH = "No wavelength yet: open a frame of the series first (a CIF needs it, and so does Λ)."
CHOOSE = "Choose one of the four ways to give the film."
NEEDS_DENSITY = "Enter the density in g/cm³."
RESULT = "δ = {delta} × 10⁻⁶, β = {beta} × 10⁻⁶, αc = {alpha_c}°"
ASSUMED = " (β assumed δ / 100: Λ above αc is approximate; give the composition or a CIF for β)"
ASSUMED_ELEMENTS = (" (GIMaP holds no absorption factor f₂ of an element of this composition, so β is taken as δ / "
                    "100: it matters only for the depth Λ above αc, not for αc)")
LIGHT_ASSUMED = (" (GIMaP's table has no row for {elements}: f₁ is taken as the atomic number, within 3 % for these "
                 "light elements, and β as δ / 100, which matters only for the depth Λ above αc, not for αc)")
CIF_FILTER = "CIF files (*.cif);;All files (*)"


def assumed_text(film: DepthFilm) -> str:
    """What a film with β assumed says beside δ and β: an element without f₂ for a composition, else how to give β."""
    if not film.beta_assumed:
        return ""
    if film.f1_as_z:
        return trf(LIGHT_ASSUMED, elements=", ".join(film.f1_as_z))
    return tr(ASSUMED_ELEMENTS if film.source in ("cif", "composition") else ASSUMED)


def fit_height(dialog: QDialog) -> None:
    """Grow ``dialog`` to the height its wrapped text needs at its width (a longer result is not cut off)."""
    layout = dialog.layout()
    if layout is None:
        return
    width = dialog.width()
    needed = layout.totalHeightForWidth(width) if layout.hasHeightForWidth() else layout.totalSizeHint().height()
    if needed > dialog.height():
        dialog.resize(width, needed)


class DepthFilmDialog(QDialog, DepthFilmView):
    def __init__(self, parent, *, film: Optional[DepthFilm] = None, corrections=None,
                 wavelength_angstrom: Optional[float] = None, folder: str = ""):
        super().__init__(parent)
        self.film: Optional[DepthFilm] = None
        self._wavelength = wavelength_angstrom
        self._folder = folder
        self._cif: Optional[str] = None
        self.setup_depth_film()
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.cif_button.clicked.connect(self._choose_cif)
        for radio in (self.cif_radio, self.formula_radio, self.entered_radio, self.critical_radio):
            radio.toggled.connect(lambda _on: self._check())
        for edit in (self.formula_edit, self.density_edit, self.delta_edit, self.beta_edit, self.critical_edit):
            edit.textChanged.connect(lambda _text: self._check())
            edit.textEdited.connect(lambda _text, edit=edit: self._chosen_with(edit))
        self._offer(film, corrections)
        language_changed().connect(self.refresh_language)
        self.refresh_language()

    def _offer(self, film: Optional[DepthFilm], corrections) -> None:
        """The film set before; else δ and β, the CIF or αc of Mask & Corrections (not chosen until looked at)."""
        cif = getattr(corrections, "film_cif_path", None)
        delta, beta = getattr(corrections, "film_delta", None), getattr(corrections, "film_beta", None)
        alpha_c = getattr(corrections, "critical_angle_deg", None)
        if film is not None:
            if film.source == "cif":
                cif = film.detail.split(" (")[0] if cif is None else cif
            elif film.source == "entered":
                delta, beta = film.delta, film.beta
            elif film.source == "composition":
                self.formula_edit.setText(film.formula)
                self.density_edit.setText(format(film.density_g_cm3, ".6g"))
            else:
                alpha_c = film.critical_angle_deg
        if cif:
            self._cif = str(cif)
            self.cif_label.setText(str(cif).replace("\\", "/").rsplit("/", 1)[-1])
        if delta is not None and beta is not None:
            self.delta_edit.setText(format(delta * 1e6, ".6g"))
            self.beta_edit.setText(format(beta * 1e6, ".6g"))
        if alpha_c:
            self.critical_edit.setText(format(alpha_c, ".6g"))
        source = film.source if film is not None else ("cif" if cif else "entered" if delta is not None else
                                                        "critical angle" if alpha_c else None)
        radio = {"cif": self.cif_radio, "composition": self.formula_radio, "entered": self.entered_radio,
                 "critical angle": self.critical_radio}.get(source)
        if radio is not None:
            radio.setChecked(True)

    def refresh_language(self, *_args) -> None:
        apply_to(self, current_language())
        self.wavelength_label.setText(trf(WAVELENGTH, value=f"{self._wavelength:.6g}") if self._wavelength
                                      else tr(NO_WAVELENGTH))
        self._check()

    def _chosen_with(self, edit) -> None:
        radio = (self.critical_radio if edit is self.critical_edit else
                 self.formula_radio if edit in (self.formula_edit, self.density_edit) else self.entered_radio)
        radio.setChecked(True)

    def _choose_cif(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Film CIF"), self._folder, tr(CIF_FILTER))
        if path:
            self._cif = path
            self.cif_label.setText(path.replace("\\", "/").rsplit("/", 1)[-1])
            self.cif_radio.setChecked(True)
            self._check()

    @staticmethod
    def _number(edit) -> float:
        return float(edit.text().strip().replace(",", "."))

    def _check(self) -> None:
        self.film, text = None, tr(CHOOSE)
        try:
            if self.cif_radio.isChecked():
                if not self._cif:
                    raise ValueError("Choose a CIF of the film.")
                if not self._wavelength:
                    raise ValueError(NO_WAVELENGTH)
                self.film = film_from_cif(self._cif, self._wavelength)
            elif self.formula_radio.isChecked():
                if not self._wavelength:
                    raise ValueError(NO_WAVELENGTH)
                if not self.density_edit.text().strip():
                    raise ValueError(NEEDS_DENSITY)
                self.film = film_from_formula(self.formula_edit.text(), self._number(self.density_edit),
                                              self._wavelength)
            elif self.entered_radio.isChecked():
                self.film = film_entered(1e-6 * self._number(self.delta_edit), 1e-6 * self._number(self.beta_edit))
            elif self.critical_radio.isChecked():
                self.film = film_from_critical_angle(self._number(self.critical_edit))
        except (OSError, ValueError) as exc:
            text = tr("Enter numbers.") if "could not convert" in str(exc) else message_text(exc)
        if self.film is not None:
            text = RESULT.format(delta=f"{self.film.delta * 1e6:.4g}", beta=f"{self.film.beta * 1e6:.4g}",
                       alpha_c=f"{self.film.critical_angle_deg:.4g}") + assumed_text(self.film)
        self.feedback.setText(text)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(self.film is not None)
        fit_height(self)


__all__ = ["ASSUMED_ELEMENTS", "DepthFilmDialog", "LIGHT_ASSUMED", "assumed_text", "fit_height"]

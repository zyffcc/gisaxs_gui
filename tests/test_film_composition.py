"""A film given by its chemical formula and density: δ and β from Henke's factors of the elements GIMaP holds (the
penetration depth of a scan of αi, Physics and Methods 9.17), with the perovskite cations MA and FA, and the
elements it does not hold named; the film dialog of the Series depth offers it and keeps it."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.gimap.shared.material_formula import formula_optics, parse_formula
from src.gimap.shared.material_optics import optical_constants

WAVELENGTH_NM = 0.10332


def test_a_formula_is_read_with_groups_decimal_counts_and_the_perovskite_cations() -> None:
    mapi = {"C": 1.0, "H": 6.0, "N": 1.0, "Pb": 1.0, "I": 3.0}
    assert parse_formula("CH3NH3PbI3") == mapi == parse_formula("(CH3NH3)PbI3") == parse_formula("MAPbI3")
    assert parse_formula("FA0.85MA0.15PbI3") == {"C": 1.0, "H": 5.15, "N": 1.85, "Pb": 1.0, "I": 3.0}
    assert parse_formula("Ca(OH)2") == {"Ca": 1.0, "O": 2.0, "H": 2.0}
    for bad, words in (("", "Enter a formula"), ("CH3)", "closing parenthesis"), ("(Pb", "not closed"),
                       ("3Pb", "follows no element"), ("Pb-I", "Cannot read")):
        with pytest.raises(ValueError, match=words):
            parse_formula(bad)


def test_delta_and_beta_of_a_formula_agree_with_the_table_of_substrates_and_name_missing_elements() -> None:
    assert formula_optics("SiO2", 2.20, WAVELENGTH_NM) == pytest.approx(optical_constants("SiO2", WAVELENGTH_NM),
                                                                        rel=1e-5)
    delta, beta = formula_optics("CH3NH3PbI3", 4.09, WAVELENGTH_NM)  # 12.0 keV
    assert delta == pytest.approx(4.82e-6, rel=0.01) and 0.05 < beta / delta < 0.07  # heavy elements: β ≫ δ / 100
    with pytest.raises(ValueError, match="Br, Cs: not in GIMaP's table"):
        formula_optics("Cs0.05FA0.95PbBr3", 4.0, WAVELENGTH_NM)
    with pytest.raises(ValueError, match="between 0 and 30"):
        formula_optics("PbI2", 0.0, WAVELENGTH_NM)


def test_the_film_dialog_takes_a_composition_and_keeps_it() -> None:
    from PyQt5.QtWidgets import QApplication, QDialogButtonBox

    from src.gimap.app.presentation.i18n import ZH, apply_language
    from src.gimap.features.analyze.presentation.depth_film_dialog import DepthFilmDialog

    QApplication.instance() or QApplication([])
    apply_language("en")
    dialog = DepthFilmDialog(None, wavelength_angstrom=1.0332)
    try:
        dialog.formula_edit.setText("CH3NH3PbI3")
        dialog.formula_edit.textEdited.emit("CH3NH3PbI3")
        assert dialog.formula_radio.isChecked() and "density" in dialog.feedback.text()
        dialog.density_edit.setText("4.09")
        film = dialog.film
        assert film is not None and film.source == "composition" and not film.beta_assumed
        assert film.record()["formula"] == "CH3NH3PbI3" and film.record()["density_g_cm3"] == 4.09
        assert "β assumed" not in dialog.feedback.text()
        assert dialog.buttons.button(QDialogButtonBox.Ok).isEnabled()
        dialog.formula_edit.setText("CsPbBr3")
        assert dialog.film is None and "Br, Cs" in dialog.feedback.text()
        apply_language("zh", [dialog])
        assert "不在 GIMaP 的散射因子表中" in dialog.feedback.text()
        assert dialog.formula_radio.text() == ZH["Composition and density"]
    finally:
        apply_language("en")
        dialog.deleteLater()
    again = DepthFilmDialog(None, film=film, wavelength_angstrom=1.0332)
    try:
        assert again.formula_radio.isChecked() and again.formula_edit.text() == "CH3NH3PbI3"
        assert again.film is not None and again.film.delta == pytest.approx(film.delta)
    finally:
        again.deleteLater()


def test_mask_and_corrections_take_the_film_from_its_composition(monkeypatch) -> None:
    """Refraction in the film: From composition… sets αc and ticks it; Absorption in the film: it enters δ and β."""
    from PyQt5.QtWidgets import QDialog

    from src.gimap.features.analyze.presentation import film_composition_dialog as dialogs
    from tests.test_analyze_workspace import _context, _done, _page
    from tests.test_review_analyze_run_and_clear import _frames, _profiles

    def accept(dialog):
        dialog.formula_edit.setText("CH3NH3PbI3")
        dialog.density_edit.setText("4.09")
        return QDialog.Accepted

    monkeypatch.setattr(dialogs.FilmCompositionDialog, "exec_", accept)
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in _frames(Path(os.environ["GIMAP_HOME"]), 1)])
        _done(page)
        wavelength = page.view_model.state.analysis.geometry.wavelength_angstrom
        expected = formula_optics("CH3NH3PbI3", 4.09, wavelength / 10.0)
        page.critical_angle_composition_button.click()
        _done(page)
        assert page.refraction_check.isChecked()
        import math
        assert page.critical_angle_spin.value() == pytest.approx(math.degrees(math.sqrt(2 * expected[0])), abs=6e-4)
        page.film_controls.compositionRequested.emit()
        _done(page)
        values = page.film_controls.values()
        assert values["film_delta"] == pytest.approx(expected[0], rel=1e-5)
        assert values["film_beta"] == pytest.approx(expected[1], rel=1e-5)
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()

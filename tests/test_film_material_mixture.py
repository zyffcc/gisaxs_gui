"""Film from Its Composition offers common materials, which fill the formula and the bulk density, and a mixture of
two by volume (a blend or a block copolymer): δ and β add in proportion to the volumes, and the critical angle is
√(2δ) of the mixture, not a mean of the two critical angles."""

from __future__ import annotations

import math

import pytest

WAVELENGTH = 1.0332  # Å (12 keV)


def test_the_common_materials_give_the_optical_constants_of_the_table() -> None:
    from src.gimap.features.analyze.application.series_depth import film_from_formula
    from src.gimap.shared.material_optics import FILM_PRESETS, MATERIALS, optical_constants

    for key in FILM_PRESETS:
        material = MATERIALS[key]
        film = film_from_formula(material.formula, material.density, WAVELENGTH)
        delta, beta = optical_constants(key, WAVELENGTH / 10)
        assert film.delta == pytest.approx(delta, rel=2e-4) and film.beta == pytest.approx(beta, rel=2e-4), key


def test_a_mixture_adds_delta_by_volume_and_not_the_critical_angles() -> None:
    from src.gimap.features.analyze.application.series_depth import (
        composition_source, film_from_formula, film_mixture,
    )

    ps, pmma = film_from_formula("C8H8", 1.05, WAVELENGTH), film_from_formula("C5H8O2", 1.18, WAVELENGTH)
    half = film_mixture(ps, pmma, 0.5)
    expected = math.sqrt(0.5 * (ps.critical_angle_deg ** 2 + pmma.critical_angle_deg ** 2))
    assert half.critical_angle_deg == pytest.approx(expected, abs=1e-9)
    assert half.beta == pytest.approx(0.5 * (ps.beta + pmma.beta))
    gold = film_from_formula("Au", 19.32, WAVELENGTH)
    loaded = film_mixture(ps, gold, 0.9)  # 10 vol% gold: far from the mean of the two critical angles
    linear = 0.9 * ps.critical_angle_deg + 0.1 * gold.critical_angle_deg
    assert loaded.critical_angle_deg == pytest.approx(math.degrees(math.sqrt(2 * (0.9 * ps.delta + 0.1 * gold.delta))))
    assert loaded.critical_angle_deg - linear > 0.015  # 0.147° against 0.128°
    blend = film_mixture(ps, pmma, 0.7)
    source = composition_source(blend)
    assert source == ("computed from the compositions of a mixture of 70 vol% C8H8 at 1.05 g/cm³ and 30 vol% C5H8O2 "
                      "at 1.18 g/cm³")
    assert blend.record()["mixture"][1] == {"volume_percent": 30.0, "formula": "C5H8O2", "density_g_cm3": 1.18}
    for fraction in (0.0, 1.0, float("nan")):
        with pytest.raises(ValueError):
            film_mixture(ps, pmma, fraction)


def test_methods_names_the_mixture() -> None:
    from src.gimap.shared.methods_text import CRITICAL_MIXTURE, _critical_source

    phrase = _critical_source("computed from the compositions of a mixture of 70 vol% C8H8 at 1.05 g/cm³ and 30 vol% "
                              "C5H8O2 at 1.18 g/cm³")
    assert phrase.template == CRITICAL_MIXTURE
    assert phrase.values == {"first_percent": "70", "first": "C8H8", "first_density": "1.05",
                             "second_percent": "30", "second": "C5H8O2", "second_density": "1.18"}


def test_the_dialog_fills_a_material_and_mixes_a_second() -> None:
    from PyQt5.QtWidgets import QApplication, QDialogButtonBox

    from src.gimap.features.analyze.application.series_depth import film_from_formula, film_mixture
    from src.gimap.features.analyze.presentation.film_composition_dialog import FilmCompositionDialog

    QApplication.instance() or QApplication([])
    dialog = FilmCompositionDialog(None, wavelength_angstrom=WAVELENGTH)
    try:
        assert dialog.material_combo.currentData() == "" and not dialog.second_combo.isVisibleTo(dialog)
        dialog.material_combo.setCurrentIndex(dialog.material_combo.findData("PS"))
        dialog.material_combo.activated.emit(dialog.material_combo.currentIndex())
        assert (dialog.formula_edit.text(), dialog.density_edit.text()) == ("C8H8", "1.05")
        ps = film_from_formula("C8H8", 1.05, WAVELENGTH)
        assert dialog.film.delta == pytest.approx(ps.delta)
        dialog.density_edit.setText("1.0")  # a less dense film: no longer the bulk material
        assert dialog.material_combo.currentData() == ""
        dialog.density_edit.setText("1.05")
        assert dialog.material_combo.currentData() == "PS"
        dialog.mixture_check.setChecked(True)
        assert dialog.second_combo.isVisibleTo(dialog) and dialog.fraction_edit.isVisibleTo(dialog)
        dialog.second_combo.setCurrentIndex(dialog.second_combo.findData("PMMA"))
        dialog.fraction_edit.setText("0.7")
        expected = film_mixture(ps, film_from_formula("C5H8O2", 1.18, WAVELENGTH), 0.7)
        assert dialog.film.delta == pytest.approx(expected.delta) and dialog.film.mixture == expected.mixture
        assert "Mixed by volume" in dialog.feedback.text() and dialog.mixture == ("PMMA", "0.7")
        dialog.fraction_edit.setText("1.5")  # no film until the mixture is complete
        assert dialog.film is None and not dialog.buttons.button(QDialogButtonBox.Ok).isEnabled()
    finally:
        dialog.deleteLater()
    again = FilmCompositionDialog(None, wavelength_angstrom=WAVELENGTH, formula="C8H8", density="1.05",
                                  mixture=("PMMA", "0.7"))
    try:
        assert again.material_combo.currentData() == "PS" and again.mixture_check.isChecked()
        assert again.film.mixture[0] == (70.0, "C8H8", 1.05)
    finally:
        again.deleteLater()

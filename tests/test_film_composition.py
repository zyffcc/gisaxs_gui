"""A film given by its chemical formula and density: δ and β from Henke's factors of the elements GIMaP holds (the
penetration depth of a scan of αi, Physics and Methods 9.17), with the perovskite cations MA and FA, and the
elements it does not hold named; the film dialog of the Series depth offers it and keeps it."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.gimap.shared.material_formula import ATOMIC_WEIGHT, formula_optics, parse_formula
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


CIF = Path(__file__).parent / "data" / "external" / "giwaxs_p08_mapi" / "MAPbI3_reference.cif"


def test_the_film_dialog_takes_a_phase_of_phases_and_says_it_is_a_crystal_density() -> None:
    from PyQt5.QtWidgets import QApplication, QDialogButtonBox

    from src.gimap.features.analyze.application.indexing import phase_from_cif
    from src.gimap.features.analyze.application.series_depth import film_from_cif, film_from_formula
    from src.gimap.features.analyze.presentation.film_composition_dialog import CRYSTAL, FilmCompositionDialog

    QApplication.instance() or QApplication([])
    spec = phase_from_cif(CIF)
    dialog = FilmCompositionDialog(None, wavelength_angstrom=1.0, phases=(spec,))
    try:
        assert dialog.source_combo.isVisibleTo(dialog) and dialog.phase_name == spec.name  # nothing typed: the phase
        assert not dialog.formula_edit.isEnabled()
        expected = film_from_cif(CIF, 1.0)
        assert dialog.film.delta == pytest.approx(expected.delta) and dialog.film.beta == pytest.approx(expected.beta)
        # the CIF's 4 formula units in 8.874² × 12.671 Å³: the same δ as its formula at that density
        grams = sum(n * ATOMIC_WEIGHT[element] for element, n in parse_formula("CH3NH3PbI3").items())
        density = 4 * grams / (6.02214076e23 * 8.874 ** 2 * 12.671e-24)
        assert density == pytest.approx(4.127, abs=1e-3)
        assert dialog.film.delta == pytest.approx(film_from_formula("CH3NH3PbI3", density, 1.0).delta, rel=1e-3)
        feedback = dialog.feedback.text()
        assert CRYSTAL in feedback and f"αc = {expected.critical_angle_deg:.4g}°" in feedback
        assert dialog.buttons.button(QDialogButtonBox.Ok).isEnabled()
        dialog.source_combo.setCurrentIndex(0)  # back to the formula: nothing typed, nothing to take
        assert dialog.formula_edit.isEnabled() and dialog.film is None and dialog.phase_name == ""
        assert not dialog.buttons.button(QDialogButtonBox.Ok).isEnabled()
    finally:
        dialog.deleteLater()
    typed = FilmCompositionDialog(None, wavelength_angstrom=1.0, formula="PbI2", density="6.16", phases=(spec,))
    try:
        assert typed.phase_name == "" and typed.film.source == "composition"  # a formula typed before stays chosen
    finally:
        typed.deleteLater()
    alone = FilmCompositionDialog(None, wavelength_angstrom=1.0)
    try:
        assert not alone.source_combo.isVisibleTo(alone)  # no phase loaded: the formula only, as before
    finally:
        alone.deleteLater()


def test_corrections_take_alpha_c_from_a_phase_and_offer_it_again(monkeypatch) -> None:
    import math

    from PyQt5.QtWidgets import QDialog

    from src.gimap.features.analyze.application.indexing import phase_from_cif
    from src.gimap.features.analyze.application.series_depth import film_from_cif
    from src.gimap.features.analyze.presentation import film_composition_dialog as dialogs
    from tests.test_analyze_workspace import _context, _done, _page
    from tests.test_review_analyze_run_and_clear import _frames, _profiles

    chosen = []

    def accept(dialog):
        chosen.append(dialog.phase_name)
        return QDialog.Accepted

    monkeypatch.setattr(dialogs.FilmCompositionDialog, "exec_", accept)
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in _frames(Path(os.environ["GIMAP_HOME"]), 1)])
        _done(page)
        spec = phase_from_cif(CIF)
        from dataclasses import replace

        page.indexing.phases.append(replace(spec, name="hidden", visible=False))  # (not offered)
        page.indexing.phases.append(spec)
        page.critical_angle_composition_button.click()
        _done(page)
        wavelength = page.view_model.state.analysis.geometry.wavelength_angstrom
        assert page.refraction_check.isChecked()
        assert page.critical_angle_spin.value() == pytest.approx(
            round(film_from_cif(CIF, wavelength).critical_angle_deg, 3), abs=1e-9)
        page.critical_angle_composition_button.click()  # the phase chosen is chosen again
        _done(page)
        assert chosen == [spec.name, spec.name] and math.isfinite(page.critical_angle_spin.value())
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_ticking_refraction_with_the_fields_starting_value_says_so_and_a_typed_one_does_not(monkeypatch) -> None:
    """The αc field starts at a value that belongs to no film: ticked untouched, the source says so, a warning shows,
    and the run lists it under Needs attention; a value typed, or computed, is the film's."""
    from src.gimap.features.analyze.presentation.bindings import options
    from src.gimap.features.assistant.application.giwaxs_checks import default_critical_check
    from src.gimap.shared.refraction_notes import CRITICAL_DEFAULT
    from tests.test_analyze_workspace import _context, _done, _page
    from tests.test_review_analyze_run_and_clear import _frames, _profiles

    toasts = []

    class Shown(str):
        closed = False

        def close(self):
            self.closed = True

    def show(_window, text, **_kw):
        toasts.append(Shown(text))
        return toasts[-1]
    monkeypatch.setattr(options, "show_toast", show)
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in _frames(Path(os.environ["GIMAP_HOME"]), 1)])
        _done(page)
        page.refraction_check.setChecked(True)
        _done(page)
        corrections = page.view_model.state.corrections
        assert corrections.critical_angle_source == CRITICAL_DEFAULT and corrections.critical_angle_deg == 0.15
        assert len(toasts) == 1 and "the field's starting value" in toasts[0]
        geometry = {"critical_angle_deg": 0.15, "critical_angle_source": CRITICAL_DEFAULT}
        assert default_critical_check(geometry).startswith("q_z is calculated inside a film of αc = 0.15°, the start")
        page.critical_angle_spin.lineEdit().textEdited.emit("0.15")  # (the starting value typed again: no value change)
        _done(page)
        corrections = page.view_model.state.corrections
        assert corrections.critical_angle_source == "entered in Mask & Corrections" and len(toasts) == 1
        assert toasts[0].closed  # (its warning no longer holds)
        page.critical_angle_spin.setValue(0.21)
        _done(page)
        corrections = page.view_model.state.corrections
        assert corrections.critical_angle_source == "entered in Mask & Corrections" and len(toasts) == 1
        assert default_critical_check({**geometry, "critical_angle_source": corrections.critical_angle_source}) is None
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_a_phase_with_an_element_without_f2_says_why_beta_is_assumed_and_the_dialog_shows_it_all() -> None:
    """PbTe: Te has no absorption factor in GIMaP's table, so β is δ / 100, which does not change αc; the text says
    so (not "give the composition or a CIF", which was given) and the dialog grows to show it."""
    from PyQt5.QtWidgets import QApplication

    from src.gimap.features.analyze.application.indexing import phase_from_cif
    from src.gimap.features.analyze.presentation.depth_film_dialog import ASSUMED, ASSUMED_ELEMENTS
    from src.gimap.features.analyze.presentation.film_composition_dialog import FilmCompositionDialog

    QApplication.instance() or QApplication([])
    spec = phase_from_cif(Path(__file__).parent / "data" / "external" / "giwaxs_xeuss_pbte" / "PbTe_bulk_reference.cif")
    dialog = FilmCompositionDialog(None, wavelength_angstrom=1.5406, phases=(spec,))
    try:
        dialog.show()
        QApplication.processEvents()
        assert dialog.film.beta_assumed and ASSUMED_ELEMENTS in dialog.feedback.text()
        assert ASSUMED not in dialog.feedback.text()
        layout = dialog.layout()
        assert dialog.height() >= layout.totalHeightForWidth(dialog.width())
        assert dialog.feedback.geometry().bottom() <= dialog.buttons.geometry().top()
    finally:
        dialog.close()
        dialog.deleteLater()

"""A film formula with a light element that has no row in GIMaP's Henke tables (S of a thiophene polymer, F, Cl, P):
δ with f₁ = Z for that element, β not known and so assumed for the depth (and said so), and left empty for the
absorption correction; heavier elements without a row are still refused by name (Physics and Methods 9.17)."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.gimap.shared.material_formula import AVOGADRO, formula_optics, without_f2
from src.gimap.shared.xray_scattering import R_E_NM, scattering_factors

WAVELENGTH_NM = 12.398419843320026 / 12.0 / 10  # 12 keV


def test_sulphur_counts_with_its_atomic_number_and_leaves_beta_unknown() -> None:
    delta, beta = formula_optics("C10H14S", 1.10, WAVELENGTH_NM)  # (a P3HT repeat unit)
    units = 1.10 * AVOGADRO / (10 * 12.011 + 14 * 1.008 + 32.06) * 1e-21
    f1 = 10 * scattering_factors("C", 12.0)[0] + 14 * scattering_factors("H", 12.0)[0] + 16
    assert delta == pytest.approx(R_E_NM * WAVELENGTH_NM ** 2 / (2 * math.pi) * units * f1, rel=1e-12)
    assert math.degrees(math.sqrt(2 * delta)) == pytest.approx(0.1062, abs=5e-5) and math.isnan(beta)
    assert without_f2("C10H14S") == ("S",) and without_f2("C8H8") == ()
    for formula in ("C2H2F2", "C6H4Cl2", "Al2O3", "Ca5(PO4)3OH", "Li2CO3"):
        assert math.isfinite(formula_optics(formula, 1.5, WAVELENGTH_NM)[0])
    with pytest.raises(ValueError, match="Br, Cs: not in GIMaP's table .*S, Cl"):
        formula_optics("CsPbBr3", 4.8, WAVELENGTH_NM)


def test_the_film_records_the_approximation_and_assumes_beta_only_for_the_depth() -> None:
    from src.gimap.features.analyze.application.series_depth import (
        ASSUMED_RATIO, composition_source, film_from_formula, film_mixture,
    )

    film = film_from_formula("C10H14S", 1.10, 10 * WAVELENGTH_NM)
    assert film.beta_assumed and film.f1_as_z == ("S",) and film.beta == pytest.approx(ASSUMED_RATIO * film.delta)
    assert film.record()["f1_as_atomic_number"] == ["S"] and "f1 = Z and no f2 for S" in film.detail
    source = composition_source(film)  # (Methods reads it, with the approximation)
    assert source == "computed from the composition C10H14S at 1.1 g/cm³ (f1 of S taken as the atomic number)"
    from src.gimap.shared.methods_text import CRITICAL_COMPOSITION, CRITICAL_LIGHT, CRITICAL_MIXTURE, _critical_source
    phrase = _critical_source(source)
    assert phrase.template == CRITICAL_LIGHT and phrase.values["elements"] == "S"
    assert phrase.values["source"].values == {"formula": "C10H14S", "density": "1.1"}
    assert _critical_source(composition_source(film_from_formula("C8H8", 1.05, 10 * WAVELENGTH_NM))).template == \
        CRITICAL_COMPOSITION
    blend = film_mixture(film, film_from_formula("C72H14O2", 1.6, 10 * WAVELENGTH_NM), 0.5)  # (with a fullerene)
    assert blend.beta_assumed and blend.f1_as_z == ("S",) and "no f2 for S" in blend.detail
    phrase = _critical_source(composition_source(blend))
    assert phrase.template == CRITICAL_LIGHT and phrase.values["source"].template == CRITICAL_MIXTURE
    plain = film_from_formula("C8H8", 1.05, 10 * WAVELENGTH_NM)
    assert not plain.beta_assumed and plain.f1_as_z == () and "f1_as_atomic_number" not in plain.record()


def test_the_dialog_says_it_in_both_languages() -> None:
    from PyQt5.QtWidgets import QApplication

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.presentation.film_composition_dialog import FilmCompositionDialog

    QApplication.instance() or QApplication([])
    apply_language("en")
    dialog = FilmCompositionDialog(None, wavelength_angstrom=10 * WAVELENGTH_NM)
    try:
        dialog.formula_edit.setText("C10H14S")
        dialog.density_edit.setText("1.10")
        dialog.formula_edit.textEdited.emit("C10H14S")
        assert dialog.film is not None and "αc = 0.1062°" in dialog.feedback.text()
        assert "no row for S: f₁ is taken as the atomic number" in dialog.feedback.text()
        apply_language("zh", [dialog])
        dialog.formula_edit.textEdited.emit("C10H14S")
        assert "GIMaP 的表中没有 S" in dialog.feedback.text()
    finally:
        apply_language("en")
        dialog.deleteLater()


def test_absorption_in_the_film_leaves_beta_to_type(monkeypatch) -> None:
    """From composition… of Absorption in the film enters δ but not an assumed β: the correction waits for it."""
    from PyQt5.QtWidgets import QDialog

    from src.gimap.features.analyze.presentation import film_composition_dialog as dialogs
    from src.gimap.features.analyze.presentation.bindings import options
    from tests.test_analyze_workspace import _context, _done, _page
    from tests.test_review_analyze_run_and_clear import _frames, _profiles

    previews = []

    def accept(dialog):
        dialog.formula_edit.setText("C10H14S")
        dialog.density_edit.setText("1.10")
        previews.append(dialog.feedback.text())
        return QDialog.Accepted

    said = []
    monkeypatch.setattr(dialogs.FilmCompositionDialog, "exec_", accept)
    monkeypatch.setattr(options, "show_toast", lambda _parent, text, **_kwargs: said.append(text))
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in _frames(Path(os.environ["GIMAP_HOME"]), 1)])
        _done(page)
        page.film_controls.compositionRequested.emit()
        _done(page)
        values = page.film_controls.values()
        assert values["film_delta"] is None and values["film_beta"] is None  # (not applied without β)
        assert page.film_controls.delta.text() and not page.film_controls.beta.text()
        assert said == []  # (the line under the fields says it, as long as β is empty: no toast)
        hint = page.film_controls.hint
        assert hint.isVisibleTo(page.film_controls) and hint.text() == options.NO_BETA.format(elements="S")
        assert "β =" not in previews[0] and "β is not known and is left empty for you to type" in previews[0]
        page.film_controls.beta.setText("0.004")
        assert page.film_controls.values()["film_beta"] == pytest.approx(4e-9) and not hint.isVisibleTo(
            page.film_controls)
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()

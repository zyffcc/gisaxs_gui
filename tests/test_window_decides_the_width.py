"""A poor fit in a window far wider than its peak (invented cuts with Poisson noise): the peak is fitted again within
± 2.5 FWHM; when its FWHM then changes by more than 15 %, the wide window decides the width, so FWHM and L are not
determined and the note, the saved table and the dialog give the narrower window. A good fit, a narrow window, or a
width that does not change says nothing."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests.test_peak_window_dialog import _fit, page  # noqa: F401  (the Analyze page fixture)

Q = np.arange(0.005, 0.08, 0.0002)
FWHM = 0.0016
WIDE = (0.012, 0.07)


def _cut(background, seed: int = 0):
    """A Lorentzian peak at 0.02 Å⁻¹ (FWHM 0.0016 Å⁻¹, L = 2π·0.9/FWHM ≈ 353 nm) on ``background``, counted."""
    from src.gimap.features.analyze.application.peak_window import WindowCurve

    true = 20000 / (1 + ((Q - 0.02) / (FWHM / 2)) ** 2) + background(Q) + 20
    counts = np.random.default_rng(seed).poisson(true).astype(float)
    return WindowCurve("horizontal", "Horizontal cut I(qy)", Q, counts, np.sqrt(np.maximum(counts, 1.0)), "film.tif",
                       lateral=True, small_angle=True, grazing=True)


def _near_lobe(q):  # a decay and a form-factor lobe close above the peak: no straight line over a wide window
    return 5000 * np.exp(-q / 0.01) + 2500 * np.exp(-0.5 * ((q - 0.03) / 0.0042) ** 2)


def _far_lobe(q):  # a flat level and a lobe far above the peak: a poor fit whose width does not depend on the window
    return 300 + 800 * np.exp(-0.5 * ((q - 0.045) / 0.0057) ** 2)


def _fit_cut(curve, window):
    from src.gimap.features.analyze.application.peak_window import WindowSetup, fit_peaks_in_window

    return fit_peaks_in_window(curve, WindowSetup(window=window, seeds=(0.0201,)))


@pytest.mark.parametrize("seed", [0, 3])
def test_a_wide_window_over_a_lobe_leaves_the_width_and_l_not_determined(seed: int) -> None:
    from src.gimap.features.analyze.application.peak_window_narrow import NO_SIZE_WINDOW
    from src.gimap.features.analyze.application.peak_window_table import (
        table_columns, table_comments, table_rows,
    )
    from src.gimap.features.analyze.domain.peak_window import WIDTH_BY_WINDOW

    result = _fit_cut(_cut(_near_lobe, seed), WIDE)
    assert result.ok and result.fit.chi2_red > 10
    row = result.rows[0]
    assert result.narrow["changed"] == [0] and row.fwhm > 1.2 * FWHM  # the wide window broadens the peak
    assert result.narrow["fwhm"][0] == pytest.approx(FWHM, rel=0.06)  # within ± 2.5 FWHM: the peak's own width
    low, high = result.narrow["window"]
    assert 0.0155 < low < 0.0175 and 0.0225 < high < 0.0245
    assert WIDTH_BY_WINDOW in row.note.split("; ") and "narrow it before quoting FWHM or L" in row.note
    assert row.size_nm is None and row.size_note == NO_SIZE_WINDOW
    values = dict(zip(table_columns(result), table_rows(result)[0]))
    assert math.isnan(values["FWHM (1/A)"]) and math.isnan(values["L (nm)"])  # not a number from the wide window
    assert not math.isnan(values["q (1/A)"])  # the position stays (its ± holds how the window moves it)
    said = [line for line in table_comments(result) if line.startswith("narrower window:")]
    assert len(said) == 1 and "peak 1 changed by more than 15 %" in said[0]
    assert result.record()["narrower_window"]["changed"] == [0]

    narrowed = _fit_cut(_cut(_near_lobe, seed), tuple(result.narrow["window"]))
    assert not narrowed.narrow and narrowed.rows[0].size_nm is not None  # fitted there: nothing more to say
    assert narrowed.rows[0].size_nm == pytest.approx(2 * math.pi * 0.9 / FWHM / 10, rel=0.07)


def test_a_poor_fit_whose_width_does_not_follow_the_window_keeps_it() -> None:
    from src.gimap.features.analyze.application.peak_window_table import table_comments

    result = _fit_cut(_cut(_far_lobe), WIDE)
    assert result.fit.chi2_red > 10 and result.narrow and result.narrow["changed"] == []
    row = result.rows[0]
    assert row.size_nm is not None and "the window decides the width" not in row.note
    assert row.fwhm == pytest.approx(FWHM, rel=0.1)
    assert any(line.startswith("narrower window:") and "within 15 %" in line for line in table_comments(result))


def test_a_wide_angle_curve_names_the_halo_too_and_a_fit_no_better_there_keeps_the_width() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.peak_window import WindowCurve
    from src.gimap.features.analyze.application.peak_window_narrow import OR_HALO, narrow_check
    from src.gimap.features.analyze.domain.peak_window import WindowPeak

    lateral = _cut(_near_lobe)
    giwaxs = WindowCurve("radial", "I(q)", lateral.q, lateral.intensity, lateral.sigma, "film.tif")
    assert OR_HALO in _fit_cut(giwaxs, WIDE).rows[0].note  # (a GIWAXS peak can sit on an amorphous halo)
    assert OR_HALO not in _fit_cut(lateral, WIDE).rows[0].note  # (a GISAXS cut has none)

    def fit(fwhm, chi2):
        return SimpleNamespace(ok=True, weighted=True, chi2_red=chi2, points=40,
                               peaks=(WindowPeak(0.02, 1e-5, fwhm, 1e-5, 1.0, 0.1, 1.0, 1.0),),
                               as_start=lambda: [{"center": 0.02, "fwhm": fwhm, "area": 1.0}])

    wide = fit(0.002, 50.0)
    no_better = narrow_check(wide, WIDE, (0.02,), lambda window, start: fit(0.0016, 40.0))
    assert no_better["better"] is False and no_better["changed"] == []  # (the peak's shape, not the window)
    better = narrow_check(wide, WIDE, (0.02,), lambda window, start: fit(0.0016, 20.0))
    assert better["better"] is True and better["changed"] == [0]


def test_a_good_fit_or_a_window_near_the_peak_is_not_tested() -> None:
    near = _fit_cut(_cut(_near_lobe), (0.016, 0.024))  # ± 2.5 FWHM already
    assert near.narrow == {} and near.rows[0].size_nm is not None
    flat = _fit_cut(_cut(lambda q: 50 + 0 * q), WIDE)  # a straight background: the wide window fits
    assert flat.fit.chi2_red < 10 and flat.narrow == {} and flat.rows[0].size_nm is not None


def test_narrow_window_in_the_dialog_fits_the_peak_again_within_its_flanks(page) -> None:  # noqa: F811
    from src.gimap.app.presentation.i18n import apply_language
    from tests.test_analyze_workspace import _app

    dialog = page.peak_window_dialog()
    dialog.load([_cut(_near_lobe)], ("a.tif", 0))
    dialog._set_window(*WIDE)
    dialog._window_typed()
    dialog.set_seeds([0.0201])
    _fit(page, dialog)
    assert dialog._result is not None and dialog._result.ok
    assert not dialog.narrow_button.isHidden() and "depends on it" in dialog.feedback.text()
    assert dialog.peak_table.item(0, 3).text() == "not determined (depends on the window)"
    assert dialog.peak_table.item(0, 5).text() == "—"
    apply_language("zh", [dialog])
    try:
        dialog._language()
        assert dialog.narrow_button.text() == "收窄窗口" and "宽度随窗口而变" in dialog.feedback.text()
        assert "宽度由窗口决定" in dialog.peak_table.item(0, dialog.peak_table.columnCount() - 1).text()
    finally:
        apply_language("en", [dialog])
        dialog._language()
    window = dialog._result.narrow["window"]
    dialog.narrow_button.click()
    page.tasks.wait(60)
    _app().processEvents()
    assert dialog._window() == pytest.approx(tuple(window), abs=1e-4)
    assert dialog._result is not None and dialog._result.ok and not dialog._result.narrow
    assert dialog.narrow_button.isHidden() and dialog.peak_table.item(0, 5).text().startswith("≥")

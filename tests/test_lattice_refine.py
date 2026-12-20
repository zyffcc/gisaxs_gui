"""Analyze ▸ Lattice ▸ Refine from the Frame: d₁, s and αc of an ordered film from the positions of its spots.

The frames are invented: spots drawn at the positions of the Lattice window (T and R), a Yoneda band, a falling
background and Poisson noise, so that each test knows the true values."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.application.indexing import map_critical_angle
from src.gimap.features.analyze.application.lattice_overlay import LatticeSetup, lattice_overlay
from src.gimap.features.analyze.application.lattice_refine import (
    BLENDED,
    BOTH,
    CRITICAL_CAN,
    CRITICAL_NEEDS,
    LEAST_SPOTS,
    LEFT_RIGHT,
    LEFT_RIGHT_OFF,
    LOWEST_MISSING,
    MOSTLY_UNEXPLAINED,
    MOSTLY_UNEXPLAINED_CYLINDERS,
    NEEDS_SPOTS,
    POOR_FIT,
    ROW_OFF,
    TOO_FEW,
    UNSEEN,
    UNSETTLED,
    FoundSpot,
    _fit,
    find_maximum,
    refine_lattice,
)
from src.gimap.features.analyze.presentation.lattice_dialog import APPLIED, APPLY_HINT
from src.gimap.features.analyze.domain.mesophase_lattice import (
    BCC_110,
    CYLINDERS_LYING,
    CYLINDERS_STANDING,
    FCC_111,
    LAMELLAE_PARALLEL,
    LAMELLAE_STANDING,
)
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile, grazing_q_map

SHAPE = (600, 600)
GEOMETRY = DetectorGeometry(172e-6, 172e-6, 3.0, 300.5, 560.5, 1.0, 0.25)
"""αi = 0.25° near the film's αc = 0.16°: T and R spots both on the frame."""
FILM = LatticeSetup(BCC_110, 15.0, 0.85, critical_angle_deg=0.16)
REFUSED = (LOWEST_MISSING, POOR_FIT, ROW_OFF, MOSTLY_UNEXPLAINED, MOSTLY_UNEXPLAINED_CYLINDERS, TOO_FEW)


def _span(geometry=GEOMETRY, shape=SHAPE):
    q = grazing_q_map(shape, geometry)
    return (float(np.nanmin(q.qy)), float(np.nanmax(q.qy))), (float(np.nanmin(q.qz)), float(np.nanmax(q.qz)))


def _film(setup=FILM, *, reflected=0.375, tilt_px=0.0, critical=0.16, seed=3, geometry=GEOMETRY,
          shape=SHAPE) -> np.ndarray:
    """Counts of a film with the spots of ``setup`` (R at ``reflected`` × T), the spots right of the beam ``tilt_px``
    lower and those left of it higher."""
    q = grazing_q_map(shape, geometry)
    overlay = lattice_overlay(replace(setup, transmitted=True, reflected=True), geometry, _span(geometry, shape))
    rows, columns = np.indices(shape)
    image = 3.0 + 0.002 / np.maximum(np.hypot(q.qy, q.qz), 0.002) ** 1.5
    for spot in overlay.spots:
        if spot.wedge > 0 or not math.isfinite(spot.x_px):
            continue
        shift = tilt_px if spot.x_px > geometry.beam_center_x_px else -tilt_px
        strength = 400.0 * (1.0 if spot.channel == "T" else reflected)
        strength *= math.exp(-(spot.q_parallel ** 2 + spot.qz ** 2) / 0.06 ** 2)
        image += strength * np.exp(-0.5 * (((columns + 0.5 - spot.x_px) / 1.6) ** 2
                                           + ((rows + 0.5 - spot.y_px - shift) / 2.2) ** 2))
    k = geometry.wavevector_inv_angstrom
    exit_deg = np.degrees(np.arcsin(np.clip(q.qz / k - math.sin(math.radians(geometry.incidence_deg)), -1, 1)))
    image += 80.0 * np.exp(-0.5 * ((exit_deg - critical) / 0.01) ** 2) * np.exp(-np.abs(q.qy) / 0.01)
    image[exit_deg < 0] *= 0.02
    return np.random.default_rng(seed).poisson(image).astype(float)


def _refine(data, setup, **options):
    return refine_lattice(setup, GEOMETRY, _span(), data, np.ones(SHAPE, dtype=bool), **options)


def _close(value, error, truth, floor):
    return abs(value - truth) <= max(3.0 * error, floor)


def test_the_spacing_and_the_shrinkage_come_back_from_a_start_several_percent_off() -> None:
    data = _film()
    for d1, scale in ((14.2, 0.92), (15.8, 0.79)):
        fit = _refine(data, LatticeSetup(BCC_110, d1, scale, critical_angle_deg=0.16))
        assert fit.fitted and fit.notes == (CRITICAL_CAN,)  # (T and R of several rows: αc could be fitted)
        assert _close(fit.setup.d1_nm, fit.d1_error, 15.0, 0.01) and fit.d1_error < 0.02
        normal = fit.setup.vertical_scale * fit.setup.d1_nm
        assert _close(normal, fit.normal_error, 12.75, 0.01) and 0 < fit.normal_error < 0.02
        assert math.isfinite(fit.scale_per_incidence) and math.isfinite(fit.scale_per_critical)
        assert _close(fit.setup.vertical_scale, fit.scale_error, 0.85, 0.002) and fit.scale_error < 0.002
        assert fit.rms_px < 0.6 and len(fit.spots) >= 20
        assert {spot.channel for spot in fit.spots} == {"T", "R"}
        assert math.isnan(fit.critical_error) and fit.scale_per_critical > 0  # (αc kept: what it would move)
    record = fit.record()
    assert record["spots_used"] == len(fit.spots) and record["vertical_scale_error"] == fit.scale_error
    assert "scatter of the spot positions only" in record["errors_are"]


def test_alpha_c_is_fitted_when_asked_and_a_wrong_fixed_one_is_not_hidden() -> None:
    data = _film()
    start = LatticeSetup(BCC_110, 14.2, 0.92, critical_angle_deg=0.14)
    fitted = _refine(data, start, fit_critical=True)
    assert fitted.fitted and _close(fitted.critical_deg, fitted.critical_error, 0.16, 0.002)
    assert fitted.setup.critical_angle_deg == pytest.approx(fitted.critical_deg)
    assert _close(fitted.setup.vertical_scale, fitted.scale_error, 0.85, 0.002)
    kept = _refine(data, start)  # αc 0.02° too small and kept: R no longer follows T
    assert not kept.fitted and kept.reason == POOR_FIT and "Also fit αc" in POOR_FIT


def test_without_R_spots_αc_is_not_fitted_and_stays_as_set() -> None:
    fit = _refine(_film(reflected=0.0), LatticeSetup(BCC_110, 14.2, 0.92, critical_angle_deg=0.16), fit_critical=True)
    assert fit.fitted and CRITICAL_NEEDS in fit.notes
    assert fit.setup.critical_angle_deg == 0.16 and math.isnan(fit.critical_error)


def test_a_parameter_the_spots_cannot_fix_is_reported_unsettled_not_fitted() -> None:
    """R spots of q_z = 0 in the film leave at α_f = α_i whatever s is: s moves none of them."""
    overlay = lattice_overlay(FILM, GEOMETRY, _span())
    row = []
    for spot in overlay.spots:
        feature = overlay.features[spot.feature]
        if spot.channel == "R" and abs(feature.qz) < 1e-9 and feature.q_parallel > 1e-9 and math.isfinite(spot.x_px):
            row.append(FoundSpot(feature.label, "R", 1.0 if spot.q_parallel >= 0 else -1.0, feature.q_parallel, 0.0,
                                 spot.x_px + 0.3, spot.y_px - 0.2, BOTH))
    assert len(row) >= LEAST_SPOTS
    _values, errors, _correlation, _rms, unsettled = _fit(GEOMETRY, row, FILM, (15.0, 0.85, 0.16), ["d1", "scale"],
                                                          map_critical_angle(GEOMETRY))
    assert "scale" in unsettled and math.isnan(errors["scale"])  # (no error without a fixed s: nothing is given)
    assert "s" in UNSETTLED.format(names="s")


def test_without_R_spots_on_the_frame_only_T_spots_are_used_and_this_is_said() -> None:
    fit = _refine(_film(reflected=0.0), LatticeSetup(BCC_110, 14.2, 0.92, critical_angle_deg=0.16))
    assert fit.fitted and UNSEEN["R"] in fit.notes
    assert {spot.channel for spot in fit.spots} == {"T"}
    assert _close(fit.setup.d1_nm, fit.d1_error, 15.0, 0.01)
    assert fit.setup.reflected  # (the window's ticks stay)


def test_a_wrong_structure_is_refused_not_fitted() -> None:
    fcc = _film(LatticeSetup(FCC_111, 15.0, 0.85, critical_angle_deg=0.16))
    for wrong in (BCC_110, CYLINDERS_LYING):
        fit = _refine(fcc, LatticeSetup(wrong, 15.0, 0.85, critical_angle_deg=0.16))
        assert not fit.fitted and fit.reason in REFUSED, (wrong, fit.reason)
        assert fit.setup == fit.start  # (nothing to apply)


def test_lying_cylinders_on_a_bcc_film_point_to_bcc() -> None:
    """Every spot of lying cylinders is a spot of BCC (110) with d₁₀ = d₁₁₀: they fit, but more spots of the frame lie
    away from them than on them."""
    fit = _refine(_film(), LatticeSetup(CYLINDERS_LYING, 15.0, 0.85, critical_angle_deg=0.16))
    assert not fit.fitted and fit.reason == MOSTLY_UNEXPLAINED_CYLINDERS
    assert fit.values["count"] > fit.values["used"]


def test_a_start_beyond_the_search_is_refused_with_what_to_do() -> None:
    cylinders = LatticeSetup(CYLINDERS_LYING, 20.0, 0.8, critical_angle_deg=0.16)
    data = _film(cylinders)
    near = _refine(data, replace(cylinders, d1_nm=19.0, vertical_scale=0.85))
    assert near.fitted and _close(near.setup.d1_nm, near.d1_error, 20.0, 0.02)
    far = _refine(data, replace(cylinders, d1_nm=17.0, vertical_scale=1.0))
    assert not far.fitted and far.reason in (TOO_FEW, LOWEST_MISSING, ROW_OFF)
    assert "d₁ and s" in TOO_FEW and "d₁ and s" in ROW_OFF


def test_a_left_right_offset_points_to_the_beam_centre_and_the_roll() -> None:
    small = _refine(_film(tilt_px=1.5), LatticeSetup(BCC_110, 14.6, 0.88, critical_angle_deg=0.16))
    assert small.fitted and LEFT_RIGHT in small.notes and small.values["way"] == "higher"
    assert _close(small.setup.d1_nm, small.d1_error, 15.0, 0.02)
    large = _refine(_film(tilt_px=4.0), LatticeSetup(BCC_110, 14.6, 0.88, critical_angle_deg=0.16))
    assert (large.fitted and LEFT_RIGHT in large.notes) or large.reason == LEFT_RIGHT_OFF


def test_rods_and_sheets_are_not_refined_and_it_says_where_d1_comes_from() -> None:
    for structure in (LAMELLAE_STANDING, CYLINDERS_STANDING, LAMELLAE_PARALLEL):
        fit = _refine(_film(), LatticeSetup(structure, 15.0))
        assert not fit.fitted and fit.reason == NEEDS_SPOTS
    assert "q* in Results" in NEEDS_SPOTS and "vertical cut" in NEEDS_SPOTS
    assert "only T spots" in BLENDED["R"]


def test_a_band_along_q_y_is_no_spot_and_a_spot_on_the_band_is() -> None:
    rows, columns = np.indices((80, 80))
    band = 5.0 + 200.0 * np.exp(-0.5 * ((rows + 0.5 - 40.0) / 2.0) ** 2)
    noise = np.random.default_rng(1)
    valid = np.ones(band.shape, dtype=bool)
    assert find_maximum(noise.poisson(band).astype(float), valid, 40.0, 40.0, 6.0, counts=True) is None
    spot = band + 300.0 * np.exp(-0.5 * (((columns + 0.5 - 42.3) / 1.6) ** 2 + ((rows + 0.5 - 40.0) / 2.2) ** 2))
    found = find_maximum(noise.poisson(spot).astype(float), valid, 40.0, 40.0, 6.0, counts=True)
    assert found is not None and found[0] == pytest.approx(42.3, abs=0.4)


# -- the window --------------------------------------------------------------------------------------------------


@pytest.fixture
def page(tmp_path: Path):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from tests.test_analyze_workspace import _app, _context
    from tests.test_normalisation import _save_edf

    _app()
    path = _save_edf(tmp_path / "film_00001.edf", _film(), {"count_time": "1"})
    profile = InstrumentProfile("synthetic GISAXS", GEOMETRY, None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1400, 900)
    page.show()
    page.choose_mode("gisaxs")
    page.add_paths([str(path)])
    page.tasks.wait(60)
    _app().processEvents()
    yield page
    page.dispose()
    time.sleep(0.05)


def test_refine_from_the_frame_applies_records_and_undoes(page, tmp_path) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from tests.test_analyze_workspace import _app

    dialog = page.open_lattice()
    dialog.set_setup(LatticeSetup(BCC_110, 14.2, 0.92, critical_angle_deg=0.16))
    dialog.changed.emit()
    _app().processEvents()
    drawn = page.lattice_count()
    assert not dialog.apply_fit_button.isVisibleTo(dialog)
    dialog.refine_button.click()
    assert "Looking for the spots" in dialog.fit_label.text()
    page.tasks.wait(60)
    _app().processEvents()
    fit = dialog.fit
    assert fit is not None and fit.fitted, dialog.fit_label.text()
    text = dialog.fit_label.text()
    shown = re.match(r"d₁ = ([0-9.]+) ± ([0-9.]+) nm; s = ([0-9.]+) ± ([0-9.]+): the spacing normal to the "
                     r"substrate is [0-9.]+ ± [0-9.]+ nm, ([0-9.]+) ± [0-9.]+ % smaller", text)
    assert shown, text
    assert _close(float(shown[1]), float(shown[2]), 15.0, 0.01) and _close(float(shown[3]), float(shown[4]), 0.85, 0.002)
    assert float(shown[5]) == pytest.approx(15.0, abs=0.3)
    assert "RMS" in text and "scatter of the spot positions only" in text and "for +0.01° of αi" in text
    assert APPLY_HINT in text
    assert dialog.apply_fit_button.isVisibleTo(dialog) and page.lattice_count() > drawn  # (the maxima used, drawn)
    assert dialog.spacing_spin.value() == pytest.approx(14.2)  # (nothing changes before Apply)

    dialog.apply_fit_button.click()
    _app().processEvents()
    assert dialog.spacing_spin.value() == pytest.approx(fit.setup.d1_nm, abs=0.0005)
    assert APPLIED in dialog.fit_label.text() and not dialog.apply_fit_button.isVisibleTo(dialog)
    dialog.show_check.setChecked(False)  # (what is drawn is no value Apply set: Undo stays)
    dialog.show_check.setChecked(True)
    assert dialog.undo_fit_button.isVisibleTo(dialog)
    assert dialog.scale_spin.value() == pytest.approx(fit.setup.vertical_scale, abs=0.00005)
    assert page.lattice_setup.d1_nm == pytest.approx(fit.setup.d1_nm, abs=0.0005)
    written = page.view_model.export(tmp_path / "out")
    record = json.loads(next(path for path in written if path.name.endswith("_analysis.json")).read_text(encoding="utf-8"))
    refined = record["lattice_overlay"]["refined_from_frame"]
    assert refined["d1_nm"] == pytest.approx(fit.setup.d1_nm) and refined["spots_used"] == len(fit.spots)

    dialog.undo_fit_button.click()
    _app().processEvents()
    assert dialog.spacing_spin.value() == pytest.approx(14.2)
    assert dialog.apply_fit_button.isVisibleTo(dialog) and APPLY_HINT in dialog.fit_label.text()
    assert "refined_from_frame" not in page.view_model.lattice_notes["lattice_overlay"]
    dialog.apply_fit_button.click()
    dialog.spacing_spin.setValue(15.2)  # (typed after Apply: Undo would overwrite it)
    assert not dialog.undo_fit_button.isVisibleTo(dialog)

    dialog.set_setup(LatticeSetup(CYLINDERS_STANDING, 15.0))
    dialog.changed.emit()
    assert not dialog.refine_button.isEnabled() and "q* in Results" in dialog.refine_button.toolTip()
    try:
        apply_language("zh", [dialog])
        dialog.set_setup(LatticeSetup(BCC_110, 15.0, 0.85, critical_angle_deg=0.16))
        dialog.changed.emit()
        dialog.refine_button.click()
        page.tasks.wait(60)
        _app().processEvents()
        assert dialog.refine_button.text() == "从帧精修"
        assert "来自镜面反射杆以外画出的" in dialog.fit_label.text() and "只来自衍射点位置的离散" in dialog.fit_label.text()
    finally:
        apply_language("en", [dialog])

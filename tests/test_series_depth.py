"""Frames at several incidence angles in the Series tab: αi and the penetration depth on the frame axis, the ratio of
two peak areas with its error, the sentence on which peak lies nearer the surface, the film dialog and the export.
Frames and side files are synthetic."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
from tests.test_normalisation import _save_edf
from tests.test_series_map import _wait

ANGLES = (0.08, 0.12, 0.16, 0.2, 0.3)
WINDOW_A, WINDOW_B = (1.0, 1.2), (1.5, 1.7)


def _two_rings(surface: float, bulk: float, seed: int) -> np.ndarray:
    rows, columns = np.indices(SHAPE)
    radius = np.hypot((columns + 0.5 - CENTER[0]) * PIXEL, (rows + 0.5 - CENTER[1]) * PIXEL)
    q = 4 * math.pi * np.sin(np.arctan2(radius, DISTANCE_M) / 2) / WAVELENGTH
    ring = lambda q0: np.exp(-4 * np.log(2) * (q - q0) ** 2 / 0.04 ** 2)  # noqa: E731
    image = 30.0 + 300.0 * np.exp(-q / 0.25) + surface * ring(1.1) + bulk * ring(1.6)
    return np.random.default_rng(seed).poisson(image).astype(np.int32)


@pytest.fixture
def page(tmp_path: Path, request):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    _app()
    same = getattr(request, "param", "surface") == "same"  # both rings from the whole film: one ratio throughout
    paths = []
    for index, alpha in enumerate(ANGLES):  # the first ring from a surface layer: weaker as the wave goes deeper
        rings = (400.0 * (1 + alpha), 300.0 * (1 + alpha)) if same else (400.0 * 0.08 / alpha, 300.0)
        path = _save_edf(tmp_path / f"scan_{index:03d}.edf", _two_rings(*rings, index), {"count_time": "1"})
        path.with_suffix(".txt").write_text(f"0 0 0\nMotors: 1\nSample Alpha Stage: {alpha}\n", encoding="utf-8")
        paths.append(path)
    profile = InstrumentProfile("synthetic", DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1],
                                                              WAVELENGTH, 0.2), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1600, 1000)
    page.show()
    page.set_mode_choice("giwaxs")
    page.add_paths([str(path) for path in paths])
    page.tasks.wait(60)
    page.show_right("series")
    _app().processEvents()
    page.series_build_button.click()
    _wait(page, lambda: page._series_map is not None and page._series_map.rows == len(ANGLES)
          and not page.batch_running())
    _app().processEvents()
    yield page
    page.dispose()
    time.sleep(0.05)


def _axis(page, key: str) -> None:
    combo = page.series_axis_combo
    combo.setCurrentIndex(combo.findData(key))
    page._series_axis_chosen()
    _app().processEvents()


def _ratio(page) -> None:
    combo = page.series_trace_combo
    combo.setCurrentIndex(combo.findData("ratio"))
    page._series_pick_q(*WINDOW_A)
    page._series_pick_q_b(*WINDOW_B)
    _app().processEvents()


def test_a_scan_of_the_incidence_angle_offers_alpha_and_asks_for_the_film_before_the_depth(page) -> None:
    from src.gimap.features.analyze.application.series_depth import film_from_critical_angle

    combo = page.series_axis_combo
    angle, depth = combo.findData("depth:alpha"), combo.findData("depth:depth")
    assert angle >= 0 and depth >= 0
    assert not combo.model().item(depth).isEnabled()
    assert "Film" in combo.itemData(depth, 3)  # (Qt.ToolTipRole: where to set it)
    assert not page.series_film_row.isHidden() and "Not set" in page.series_film_label.text()
    _axis(page, "depth:alpha")
    series = page._series_map
    np.testing.assert_allclose(page._series_axis_values(series), ANGLES)
    assert page._series_axis_label(series) == "Incidence angle αi (°)"
    page.set_series_film(film_from_critical_angle(0.15))
    assert combo.model().item(depth).isEnabled()
    assert "β assumed δ / 100" in page.series_film_label.text()
    _axis(page, "depth:depth")
    values = page._series_axis_values(series)
    assert np.all(np.diff(values) > 0) and values[0] < 10.0 < values[-1]
    assert series.built_with["depth_axis"]["film"]["beta_assumed"] is True


def test_the_ratio_of_two_peaks_says_the_first_lies_nearer_the_surface(page, tmp_path: Path) -> None:
    from src.gimap.features.analyze.application.series_depth import film_entered

    _axis(page, "depth:alpha")
    _ratio(page)
    plot = page.series_trace_plot
    assert plot.has_curves() and page.series_window_b_button.isVisibleTo(page)
    assert page.series_map_view.second_band.isVisible()
    table = page._series_ratio
    assert np.all(np.isfinite(table.value)) and np.all(table.sigma > 0)
    assert table.trend.verdict == "surface"
    # A ratio within a factor of 10 on a linear axis; on a log one the bars are drawn in its coordinates.
    assert not plot.log_check.isChecked() and page.series_peak_window_button.text() == "Window A…"
    plot.log_check.setChecked(True)
    _app().processEvents()
    import pyqtgraph as pg
    bars = [item for item in plot._extras if isinstance(item, pg.ErrorBarItem)]
    assert len(bars) == 1 and np.nanmax(bars[0].opts["y"]) == pytest.approx(np.log10(np.nanmax(table.value)))
    plot.log_check.setChecked(False)
    _app().processEvents()
    hint = page.series_trace_hint.text()
    assert hint.startswith("A / B falls from") and "nearer" not in hint and "near the surface" in hint
    assert "similar exit angles" in hint
    # Solid angle and polarisation left off in the run's curves change the ratio of areas at two q, not its trend;
    # the sentence names those that were off when the map's frames were analysed, whatever the frame on screen now.
    from src.gimap.features.analyze.domain.correction_spread import CorrectionSpread

    kept = page._series_built.get("correction_spread")
    page._series_built["correction_spread"] = CorrectionSpread(("solid_angle",), 0.3, (0.5, 2.0)).record()
    assert page._series_ratio_sentence(table).endswith(
        "The solid angle is not corrected in these curves (Mask & corrections): it could change the ratio itself by "
        "up to 30 %, but not how it changes from frame to frame. A / B is not the ratio of the amounts of two phases: "
        "each peak's area also carries its structure factor, multiplicity, texture and absorption. Follow how the "
        "ratio changes from frame to frame.")
    page._series_built["correction_spread"] = CorrectionSpread(("solid_angle", "polarization"), 0.05, (0.01, 0.2)).record()
    assert "not corrected" not in page._series_ratio_sentence(table)
    # With the radial factor known, the change between the windows' centres (1.1 and 1.6 Å⁻¹), not over the curves.
    whole = CorrectionSpread(("solid_angle",), 0.3, (0.5, 2.0)).record()
    page._series_built["correction_spread"] = {**whole, "radial": {"q": [0.5, 2.0], "factor": [1.0, 1.01]}}
    assert "not corrected" not in page._series_ratio_sentence(table)  # 0.3 % between the windows
    page._series_built["correction_spread"] = {**whole, "radial": {"q": [0.5, 2.0], "factor": [1.0, 1.75]}}
    assert "could change the ratio itself by up to 19 %" in page._series_ratio_sentence(table)
    page._series_built["correction_spread"] = kept
    page.set_series_film(film_entered(4.0e-6, 2.0e-7))
    assert "Λ" in page.series_trace_hint.text()
    written = page.export_series_trace_table(tmp_path / "ratio.csv")
    lines = [line for line in written.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    rows = list(csv.DictReader(lines))
    assert [float(row["incidence_deg"]) for row in rows] == list(ANGLES)
    assert all(float(row["sigma_ratio"]) > 0 for row in rows) and float(rows[0]["depth_nm"]) < float(rows[-1]["depth_nm"])
    record = json.loads(written.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["ratio"]["depth_verdict"] == "surface" and record["film"]["source"] == "entered"
    assert record["depth_axis"]["column"] == "Incidence angle αi (°)"


def test_the_film_dialog_offers_what_mask_and_corrections_hold(page) -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.presentation.depth_film_dialog import DepthFilmDialog

    corrections = SimpleNamespace(film_cif_path=None, film_delta=None, film_beta=None, critical_angle_deg=0.21)
    dialog = DepthFilmDialog(page, corrections=corrections, wavelength_angstrom=1.0)
    try:
        assert dialog.critical_radio.isChecked() and dialog.film is not None and dialog.film.beta_assumed
        dialog.delta_edit.setText("5")
        dialog.delta_edit.textEdited.emit("5")
        assert dialog.entered_radio.isChecked() and dialog.film is None  # (β still missing)
        dialog.beta_edit.setText("0.2")
        assert dialog.film.delta == pytest.approx(5e-6) and dialog.film.beta == pytest.approx(2e-7)
        assert "αc" in dialog.feedback.text()
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("page", ["same"], indirect=True)
def test_a_ratio_that_stays_says_so_and_whether_the_angles_cross_the_critical_angle(page) -> None:
    from src.gimap.features.analyze.application.series_depth import film_from_critical_angle

    _axis(page, "depth:alpha")
    _ratio(page)
    assert page._series_ratio.trend.verdict == "no change"
    hint = page.series_trace_hint.text()
    assert hint.startswith("A / B does not change with αi beyond its errors") and "Set the film" in hint
    page.set_series_film(film_from_critical_angle(0.15))
    assert "These angles cross αc" in page.series_trace_hint.text()
    page.set_series_film(film_from_critical_angle(0.05))
    assert "All these angles lie above αc" in page.series_trace_hint.text()
    _axis(page, "depth:depth")  # (Λ within a decade: a linear axis)
    assert not page.series_trace_plot.log_x_check.isChecked()
    page.set_series_film(film_from_critical_angle(0.15))  # (from a few nanometres to microns: a log axis)
    assert page.series_trace_plot.log_x_check.isChecked()
    _axis(page, "frame")
    assert not page.series_trace_plot.log_x_check.isChecked()


def test_the_incidence_angle_list_follows_a_switch_of_the_language(page) -> None:
    from src.gimap.app.presentation.i18n import apply_language

    combo = page.series_angle_combo
    assert combo.itemText(combo.count() - 1) == f"All angles · {len(ANGLES)} frames"
    apply_language("zh", [page])
    try:
        page._series_language(page.view_model.state.analysis)
        assert combo.itemText(combo.count() - 1) == f"所有入射角 · {len(ANGLES)} 帧"
    finally:
        apply_language("en", [page])
        page._series_language(page.view_model.state.analysis)
    assert combo.itemText(combo.count() - 1) == f"All angles · {len(ANGLES)} frames"


def test_a_scan_of_the_incidence_angle_says_so_above_the_map_with_a_link_to_plot_against_it(page) -> None:
    label = page.series_scan_label
    page.series_axis_combo.setCurrentIndex(page.series_axis_combo.findData("frame"))
    page._series_axis_chosen()
    assert not label.isHidden()
    assert label.text().startswith(f"These frames are at {len(ANGLES)} incidence angles (0.08–0.3°).")
    assert '<a href="alpha">Plot against αi</a>' in label.text()
    page.series_plot_against_angle()
    assert page.series_axis_combo.currentData() == "depth:alpha" and label.isHidden()


def test_the_spread_of_the_corrections_between_two_q_comes_from_the_radial_factor() -> None:
    import numpy as np

    from src.gimap.features.analyze.domain.correction_spread import CorrectionSpread, spread_between

    spread = CorrectionSpread(("solid_angle",), 0.6, (0.2, 3.0), radial=((0.2, 1.0, 3.0), (1.0, 1.1, 1.6)))
    assert spread.between(1.0, 3.0) == np.float64(1.6 / 1.1 - 1.0)
    assert spread.between(0.1, 1.0) is None  # outside the curve
    assert spread_between(spread.profile(), 0.6, 1.0) == spread.between(0.6, 1.0)
    assert spread_between(None, 0.6, 1.0) is None


def test_a_ratio_over_decades_is_drawn_on_a_log_axis_with_its_bars_there() -> None:
    from src.gimap.features.analyze.presentation.bindings.series_depth import ratio_bars

    y, top, bottom = ratio_bars(np.array([100.0, 1.0, 0.5]), np.array([10.0, 0.1, 0.6]), log=True)
    assert y == pytest.approx([2.0, 0.0, math.log10(0.5)])
    assert top == pytest.approx([math.log10(1.1), math.log10(1.1), math.log10(1.1 / 0.5)])
    assert bottom == pytest.approx([-math.log10(0.9), -math.log10(0.9), 0.0])  # (a bar reaching zero stops)
    y, top, bottom = ratio_bars(np.array([2.0]), np.array([0.5]), log=False)
    assert (y[0], top[0], bottom[0]) == (2.0, 0.5, 0.5)

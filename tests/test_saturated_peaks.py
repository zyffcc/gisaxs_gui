"""Saturated pixels under a peak: Fit Peaks in a Window names them per peak, its batch fit per frame, and the peak
trace of a Series map names the frames. Frames are synthetic: a ring whose top is cut at a 16-bit counter's full
scale."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
from tests.test_normalisation import _save_edf
from tests.test_series_map import _wait

FULL = 2 ** 16 - 1


def _ring(peak: float, seed: int) -> np.ndarray:
    rows, columns = np.indices(SHAPE)
    radius = np.hypot((columns + 0.5 - CENTER[0]) * PIXEL, (rows + 0.5 - CENTER[1]) * PIXEL)
    q = 4 * math.pi * np.sin(np.arctan2(radius, DISTANCE_M) / 2) / WAVELENGTH
    image = 30.0 + 300.0 * np.exp(-q / 0.25) + peak * np.exp(-4 * np.log(2) * (q - 1.1) ** 2 / 0.04 ** 2)
    return np.minimum(np.random.default_rng(seed).poisson(image), FULL).astype(np.int32)


def _page(paths):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    _app()
    profile = InstrumentProfile("synthetic", DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1],
                                                              WAVELENGTH, 0.2), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1600, 1000)
    page.show()
    page.set_mode_choice("giwaxs")
    page.add_paths([str(path) for path in paths])
    page.tasks.wait(60)
    _app().processEvents()
    return page


def test_a_fitted_peak_says_how_many_saturated_pixels_lie_under_it(tmp_path: Path) -> None:
    from src.gimap.features.analyze.application.peak_pixels import saturated_bins
    from src.gimap.features.analyze.application.peak_window import WindowSetup, fit_peaks_in_window, window_curves
    from src.gimap.features.analyze.application.peak_window_batch import curve_named
    from src.gimap.features.analyze.application.peak_window_table import with_saturation

    path = _save_edf(tmp_path / "cut.edf", _ring(2e5, 1), {"count_time": "1"})
    page = _page([path])
    try:
        analysis = page.view_model.state.analysis
        bins = saturated_bins(analysis, "radial")
        total = sum(count for _x, count in bins)
        assert total > 20 and all(1.0 < x < 1.2 for x, _count in bins)
        curve = curve_named(window_curves(analysis), "radial")
        result = with_saturation(fit_peaks_in_window(curve, WindowSetup((0.9, 1.35), seeds=(1.1,), curve="radial")),
                                 bins, curve.q)
        row = result.rows[0]
        assert row.saturated == total
        assert f"{total} saturated pixels lie under it: its height and area are too small" in row.note
    finally:
        page.dispose()


def test_a_frame_below_full_scale_has_no_saturated_pixels(tmp_path: Path) -> None:
    from src.gimap.features.analyze.application.peak_pixels import saturated_bins

    path = _save_edf(tmp_path / "fine.edf", _ring(2e3, 2), {"count_time": "1"})
    page = _page([path])
    try:
        assert saturated_bins(page.view_model.state.analysis, "radial") == ()
    finally:
        page.dispose()


def test_the_series_trace_names_the_frames_with_saturated_pixels_in_its_window(tmp_path: Path) -> None:
    from src.gimap.features.analyze.domain.series_map import saturated_rows

    peaks = (2e3, 2e5, 3e5, 2e3)
    paths = [_save_edf(tmp_path / f"run_{index:03d}.edf", _ring(peak, index), {"count_time": "1"})
             for index, peak in enumerate(peaks)]
    page = _page(paths)
    try:
        page.show_right("series")
        _app().processEvents()
        page.series_build_button.click()
        _wait(page, lambda: page._series_map is not None and page._series_map.rows == 4 and not page.batch_running())
        series = page._series_map
        assert saturated_rows(series, 1.0, 1.2) == [1, 2]
        assert saturated_rows(series, 1.4, 1.6) == []
        page._series_q, page._series_q_chosen = (1.0, 1.2), True
        page.series_trace_combo.setCurrentIndex(page.series_trace_combo.findData("area"))
        page._series_redraw_trace()
        assert page.series_trace_hint.text() == ("2 frames (2–3) have saturated pixels in this window: their peak "
                                                 "height, area and mean intensity are too small, their width too "
                                                 "large.")
        assert page.series_trace_hint.isVisibleTo(page)
    finally:
        page.dispose()


def test_frame_runs_are_written_as_ranges() -> None:
    from src.gimap.features.analyze.presentation.series_texts import frame_runs

    assert frame_runs([20, 12, 13, 14, 30, 31]) == "12–14, 20, 30–31"
    assert frame_runs([7]) == "7"


def test_a_map_drawn_on_absolute_qy_finds_saturated_pixels_on_either_side() -> None:
    from src.gimap.features.analyze.domain.series_map import RowFacts, SeriesMap, saturated_rows

    facts = (RowFacts(1, saturated=((-0.02, 4),)), RowFacts(2), RowFacts(3, saturated=((0.05, 2),)))
    folded = SeriesMap(np.linspace(0.0, 0.1, 11), np.ones((3, 11)), ("a", "b", "c"), "|qy| (Å⁻¹)", "horizontal",
                       facts=facts)
    assert saturated_rows(folded, 0.01, 0.03) == [0]
    signed = SeriesMap(np.linspace(-0.1, 0.1, 21), np.ones((3, 21)), ("a", "b", "c"), "qy (Å⁻¹)", "horizontal",
                       facts=facts)
    assert saturated_rows(signed, 0.01, 0.03) == [] and saturated_rows(signed, -0.03, 0.06) == [0, 2]


def test_a_fitted_peak_reaches_its_width_on_the_detector() -> None:
    import dataclasses

    from src.gimap.features.analyze.application.peak_window import PeakRow
    from src.gimap.features.analyze.application.peak_window_table import with_saturation

    row = PeakRow(1, 1.0, 0.001, 6.28, 0.01, 0.01, 0.001, 1.0, 0.1, 1.0, 1.0, None, None, False, "", "",
                  broadening=0.04)
    fit = dataclasses.make_dataclass("Fit", [("rows", tuple)], frozen=True)((row,))
    marked = with_saturation(fit, ((1.015, 3),), np.linspace(0.9, 1.1, 201))
    assert marked.rows[0].saturated == 3  # (0.015 from the centre: inside half the detector width, not its own)

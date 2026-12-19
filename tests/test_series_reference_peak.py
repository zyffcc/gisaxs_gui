"""The reference peak of In-situ corrections and the ways to it: fitted (not its highest bin), the exact distance step,
Batch Export's check of the frame on screen with its peaks to click, the greyed fit choices said with what they need,
Series ▸ Fit Peak… and the map's title of corrected frames. Synthetic curves only."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.domain.series import aligned_distance, fit_reference_peak

Q = np.arange(0.70, 2.30, 0.005)
PEAKS = (0.913, 1.010, 2.0025)  # (the standard half-way between two points of the grid)


def _curve(peaks=PEAKS, scale: float = 400.0, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A falling background with Gaussian rings (σ = 0.012 Å⁻¹, 5 bins) and Poisson noise; σ = √I."""
    expected = 50.0 * np.exp(-0.6 * Q) + sum(scale * np.exp(-0.5 * ((Q - q) / 0.012) ** 2) for q in peaks)
    counts = np.random.default_rng(seed).poisson(expected).astype(float)
    return Q, counts, np.sqrt(np.maximum(counts, 1.0))


def test_the_reference_peak_is_fitted_between_bins_and_refused_where_there_is_none() -> None:
    q, intensity, sigma = _curve()
    fit = fit_reference_peak(q, intensity, 2.004, 0.035, sigma)
    assert fit.center == pytest.approx(2.0025, abs=3 * fit.center_err)  # (its highest point: 2.000 or 2.005)
    assert fit.center_err < 1e-3 and fit.height == pytest.approx(400.0, rel=0.15)
    with pytest.raises(ValueError):
        fit_reference_peak(q, intensity, 1.6, 0.035, sigma)  # background only


@pytest.mark.parametrize("observed, target", [(2.03, 2.004), (0.98, 1.0), (4.5, 4.4)])
def test_the_aligned_distance_keeps_the_ring_radius_on_a_flat_detector(observed: float, target: float) -> None:
    wavelength, distance = 1.0, 0.3

    def two_theta(q: float) -> float:
        return 2.0 * math.asin(q * wavelength / (4.0 * math.pi))

    moved = aligned_distance(distance, observed, target, wavelength)
    assert moved * math.tan(two_theta(target)) == pytest.approx(distance * math.tan(two_theta(observed)), rel=1e-12)
    assert aligned_distance(distance, observed, target) == pytest.approx(distance * observed / target)  # (no λ)


def test_the_frame_on_screen_is_checked_for_the_reference_and_its_own_peaks_are_offered(monkeypatch) -> None:
    from src.gimap.features.analyze.application import series as application
    from src.gimap.features.analyze.domain import GIWAXS

    monkeypatch.setattr(application, "_radial_q", lambda _analysis: _curve())
    frame = SimpleNamespace(kind=GIWAXS)
    found, peaks = application.reference_on_frame(frame, 2.004, 0.035)
    assert found == pytest.approx(2.0025, abs=1.2e-3)
    assert [round(value, 2) for value in peaks] == [0.91, 1.01, 2.0]
    found, again = application.reference_on_frame(frame, 2.132, 0.035, peaks=peaks)
    assert found is None and again == peaks  # (the peaks of an earlier call: not searched again)
    assert application.reference_on_frame(SimpleNamespace(kind="gisaxs"), 2.004, 0.035) == (None, ())
    assert application.reference_on_frame(None, 2.004, 0.035) == (None, ())


def _dialog(**values):
    from src.gimap.features.analyze.application import BatchChoices, SeriesCorrection
    from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog

    return BatchExportDialog(frames=12, files=12, stem="run", settings_text="GIWAXS", choices=BatchChoices(),
                             destination=Path("."), subfolder=True, series=SeriesCorrection(),
                             curve_options=[("radial", "I(q)")], **values)


def test_batch_export_says_whether_the_frame_has_the_reference_and_a_peak_clicked_becomes_it() -> None:
    from tests.test_analyze_workspace import _app

    app = _app()
    asked = []

    def check(target: float, half: float):
        asked.append((round(target, 4), round(half, 4)))
        return (2.0041, ()) if abs(target - 2.004) <= half else (None, (0.9128, 1.0102, 2.0041))

    dialog = _dialog(reference_check=check)
    try:
        dialog.series_toggle.setChecked(True)
        app.processEvents()
        note = dialog.reference_note
        assert not note.isHidden() and note.property("gimapRole") == "warning"
        assert "No peak within" in note.text() and 'href="2.0041"' in note.text()
        note.linkActivated.emit("2.0041")
        assert dialog.reference_q_spin.value() == pytest.approx(2.0041)
        assert note.text().startswith("The frame on screen has a peak there: 2.0041")
        assert note.property("gimapRole") == "muted"
        assert asked[-1] == (2.0041, round(dialog.half_width_spin.value(), 4))
    finally:
        dialog.deleteLater()
        app.processEvents()
    plain = _dialog()
    try:
        assert plain.reference_note.isHidden()  # (no frame to check: nothing said)
    finally:
        plain.deleteLater()


def test_greyed_fit_choices_are_listed_with_what_they_need() -> None:
    """A disabled button shows no tooltip: what each greyed choice needs stands under the choices."""
    from tests.test_analyze_workspace import _app

    app = _app()
    dialog = _dialog()
    try:
        dialog.show()
        app.processEvents()
        listed = dialog.fit_unavailable_label.text().splitlines()
        assert not dialog.fit_unavailable_label.isHidden()
        assert any(line.startswith(dialog.fit_window_radio.text() + ": ") and "Fit Peak" in line for line in listed)
        assert any(line.startswith(dialog.fit_peaks_radio.text() + ": ") for line in listed)
        assert not any(line.startswith(dialog.fit_none_radio.text()) for line in listed)
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_fit_peak_opens_peaks_in_a_window_with_the_window_of_the_trace(tmp_path: Path, monkeypatch) -> None:
    from tests.test_series_map_display import _build, _close, _giwaxs_page

    page, _paths = _giwaxs_page(tmp_path, 4)
    try:
        _build(page, 4)
        combo = page.series_trace_combo
        combo.setCurrentIndex(combo.findData("intensity"))
        assert page.series_fit_peak_button.isHidden()
        combo.setCurrentIndex(combo.findData("strain"))
        assert not page.series_fit_peak_button.isHidden()
        opened = []
        monkeypatch.setattr(page, "window_batch_dialog", lambda setup, frames: opened.append((setup, frames)))
        page.series_fit_peak_button.click()
        setup, _frames = opened[-1]
        low, high = page._series_q
        assert setup.window == (pytest.approx(low), pytest.approx(high)) and low <= setup.seeds[0] <= high
        assert setup.curve == (page._series_key or "radial")
        # Cancelled: a window set up before (Fit Peaks in a Window…) stays.
        monkeypatch.undo()
        earlier = SimpleNamespace(window=(0.5, 0.6))
        page.view_model.peak_window_setup = earlier
        monkeypatch.setattr(page, "batch_export_dialog", lambda **_values: None)
        page.series_fit_peak_button.click()
        assert page.view_model.peak_window_setup is earlier
    finally:
        _close(page)


def test_a_map_of_corrected_frames_says_so_under_its_title(tmp_path: Path) -> None:
    from src.gimap.features.analyze.application import SeriesCorrection
    from tests.test_series_map_display import _build, _close, _giwaxs_page

    page, _paths = _giwaxs_page(tmp_path, 3)
    try:
        _build(page, 3)
        assert "reference peak" not in page.series_title_label.text()  # (Build Map: frames as reduced, no correction)
        page._series_run = SimpleNamespace(series=SeriesCorrection(reference_q=2.004, align_distance=True,
                                                                   normalize=True), first_metadata=None)
        page._series_describe()
        title = page.series_title_label.text()
        assert "detector distance aligned in every frame to the reference peak at 2.0040 Å⁻¹" in title
        assert "intensity normalised to the reference peak's height" in title
        page._series_run = SimpleNamespace(series=SeriesCorrection(), first_metadata=None)  # (both off)
        page._series_describe()
        assert "reference peak" not in page.series_title_label.text()
    finally:
        _close(page)

"""A calibrant's ring widths as the instrument's resolution: the automatic analysis of powder rings offers them (Use
as Instrument Resolution), and Fit Peaks in a Window removes them from the peaks of frames of the same set-up only,
saying where the value came from, following the window, keeping a value typed over it, and writing the calibrant into
the record."""

from __future__ import annotations

import math

import pytest

from src.gimap.shared.instrument_resolution import INTERPOLATED, NEAREST, InstrumentResolution
from tests.test_assistant_calibration import DISTANCE_M, PIXEL, WAVELENGTH
from tests.test_peak_window_dialog import _app, _fit, _ring_window, page  # noqa: F401  (the page fixture)


def _resolution(low: float = 1.0, high: float = 2.0, distance: float = DISTANCE_M) -> InstrumentResolution:
    return InstrumentResolution.from_peaks("LaB6_0001.tif", distance, WAVELENGTH, (PIXEL, PIXEL),
                                           [(high, 0.014, 2e-4), (low, 0.010, 1e-4)], path="/data/LaB6_0001.tif")


def test_the_resolution_is_interpolated_between_rings_and_held_beyond_them() -> None:
    resolution = _resolution()
    assert [point[0] for point in resolution.points] == [1.0, 2.0]  # sorted by q
    between = resolution.at(1.25)
    assert between.how == INTERPOLATED and between.rings == (1.0, 2.0)
    assert between.fwhm == pytest.approx(0.011) and between.fwhm_err == pytest.approx(math.hypot(0.75e-4, 0.5e-4))
    beyond = resolution.at(2.6)
    assert beyond.how == NEAREST and beyond.fwhm == 0.014 and beyond.rings == (2.0,)
    assert resolution.at(1.0).how == INTERPOLATED and resolution.at(0.4).fwhm == 0.010
    one = InstrumentResolution.from_peaks("x.tif", DISTANCE_M, WAVELENGTH, (PIXEL, PIXEL), [(1.0, 0.01, 1e-4)])
    assert one.at(1.0).how == INTERPOLATED and one.at(1.8).how == NEAREST  # one ring: only on it is it measured
    twice = InstrumentResolution.from_peaks("x.tif", DISTANCE_M, WAVELENGTH, (PIXEL, PIXEL),
                                            [(1.0, 0.01, 1e-4), (1.5, 0.012, 1e-4), (1.5, 0.014, 1e-4), (2.0, 0.02, 1e-4)])
    assert twice.at(1.5).fwhm in (0.012, 0.013, 0.014)  # two peaks at one q: no division by zero
    record = resolution.record(1.25)
    assert record["calibrant_file"] == "LaB6_0001.tif" and record["instrument_fwhm_A^-1"] == pytest.approx(0.011)
    assert record["calibrant_geometry"]["distance_m"] == DISTANCE_M and record["how"] == INTERPOLATED
    assert "removed" not in record  # how it was removed (quadrature, or a convolution with a footprint) is the fit's
    assert InstrumentResolution.from_peaks("x.tif", DISTANCE_M, WAVELENGTH, (PIXEL, PIXEL), [(1.0, 0.0, 0.0)]) is None
    assert InstrumentResolution.from_peaks("x.tif", 0.0, WAVELENGTH, (PIXEL, PIXEL), [(1.0, 0.01, 0.0)]) is None


def test_the_resolution_holds_only_for_the_same_distance_wavelength_and_pixel_size() -> None:
    resolution = _resolution()
    assert resolution.differences(DISTANCE_M * 1.005, WAVELENGTH * 1.0005, (PIXEL, PIXEL)) == []
    assert resolution.differences(DISTANCE_M * 1.02, WAVELENGTH, (PIXEL, PIXEL)) == ["distance"]
    assert resolution.differences(DISTANCE_M, WAVELENGTH * 1.01, (PIXEL * 2, PIXEL * 2)) == ["wavelength", "pixel size"]
    assert resolution.differences(DISTANCE_M, WAVELENGTH, ()) == ["pixel size"]


def test_the_set_up_values_that_differ_are_listed_as_a_sentence() -> None:
    from src.gimap.features.analyze.presentation.peak_window_resolution import _listed

    assert _listed(["distance"]) == "distance"
    assert _listed(["distance", "pixel size"]) == "distance and pixel size"
    assert _listed(["distance", "wavelength", "pixel size"]) == "distance, wavelength and pixel size"


def test_fit_peaks_in_a_window_takes_the_instrument_fwhm_from_a_calibrant_of_the_same_set_up(page) -> None:  # noqa: F811
    from src.gimap.features.analyze.application.peak_window_table import table_comments

    page.fit_peaks_button.click()
    dialog = page._peak_window_dialog
    low, high = _ring_window(dialog)
    dialog.low_spin.setValue(low)
    dialog.high_spin.setValue(high)
    centre = 0.5 * (low + high)
    dialog.instrument_spin.setValue(0.03)  # typed before the calibrant was given: asked for, the calibrant replaces it
    page.use_instrument_resolution(_resolution(centre - 0.5, centre + 0.5))
    _app().processEvents()
    assert dialog.instrument_spin.value() == pytest.approx(0.012, abs=1e-5)
    assert dialog.resolution_row.isVisibleTo(dialog) and "interpolated at q" in dialog.resolution_label.text()
    assert "LaB6_0001.tif" in dialog.resolution_label.text()
    setup = dialog._setup_now()
    assert setup.instrument_from["calibrant_file"] == "LaB6_0001.tif"
    assert setup.record()["instrument_fwhm_from"]["how"] == INTERPOLATED

    _fit(page, dialog)
    assert dialog._result is not None and dialog._result.ok
    assert any("from the rings of the calibrant LaB6_0001.tif" in line for line in table_comments(dialog._result))

    dialog.low_spin.setValue(low + 0.2)  # the window moves: the value follows it
    dialog.high_spin.setValue(high + 0.2)
    assert dialog.instrument_spin.value() == pytest.approx(0.0128, abs=1e-5)

    dialog.instrument_spin.setValue(0.02)  # typed over: the person's value stays, and is no calibrant's
    dialog.low_spin.setValue(low)
    dialog.high_spin.setValue(high)
    assert dialog.instrument_spin.value() == pytest.approx(0.02) and not dialog.resolution_row.isVisibleTo(dialog)
    assert dialog._setup_now().instrument_from is None

    dialog.instrument_spin.setValue(0.0)
    page.use_instrument_resolution(_resolution(centre - 0.5, centre + 0.5, distance=DISTANCE_M * 1.2))
    _app().processEvents()
    assert dialog.instrument_spin.value() == 0.0  # another set-up: not used, and said
    assert "another distance" in dialog.resolution_label.text() and dialog.resolution_row.isVisibleTo(dialog)

    page.use_instrument_resolution(_resolution(centre - 0.5, centre + 0.5))
    assert dialog.instrument_spin.value() == pytest.approx(0.012, abs=1e-5)
    dialog.instrument_spin.setValue(0.025)  # typed over, then closed: a calibrant given meanwhile replaces it
    dialog.low_spin.setValue(low)
    dialog.close()
    _app().processEvents()
    page.use_instrument_resolution(_resolution(centre - 0.5, centre + 0.5))
    page.fit_peaks_button.click()
    dialog = page._peak_window_dialog
    assert dialog.instrument_spin.value() == pytest.approx(0.012, abs=1e-5)
    dialog.close()  # opened again: the value it took from the calibrant is followed again, and said
    _app().processEvents()
    page.fit_peaks_button.click()
    dialog = page._peak_window_dialog
    assert dialog.instrument_spin.value() == pytest.approx(0.012, abs=1e-5)
    assert "LaB6_0001.tif" in dialog.resolution_label.text() and dialog._setup_now().instrument_from is not None
    dialog.resolution_clear.click()  # Clear: forgotten, and the value it gave with it
    assert page.instrument_resolution is None and dialog.instrument_spin.value() == 0.0
    assert not dialog.resolution_row.isVisibleTo(dialog)


def test_a_powder_run_offers_its_ring_widths_as_the_instrument_resolution(qt_application) -> None:
    from PyQt5.QtWidgets import QPushButton

    from src.gimap.features.assistant.application.powder_procedure import powder_resolution
    from src.gimap.features.assistant.presentation.guided_results import GuidedResultsPanel

    report = {"ok": True, "procedure": "transmission", "frame": "/data/LaB6_0001.tif", "needs_attention": [],
              "rings": [], "decisions": [], "transmission": None, "peak_search": {"status": "ok"},
              "peaks": [{"q": 1.51, "d_A": 4.16, "fwhm": 0.012, "snr": 40.0, "flags": [], "caveat": ""}],
              "powder": {"rings": 5, "fwhm_range": [0.012, 0.012], "fitted": 1, "widths": [[1.51, 0.012, 1e-4]]},
              "geometry": {"source": "setup.poni", "distance_mm": 200.0, "wavelength_A": 1.0,
                           "pixel_size_um": [172.0, 172.0]}}
    resolution = powder_resolution({**report, "inputs": {"frame": [{"file": "LaB6_0001.tif", "path": "/data/LaB6_0001.tif",
                                                                    "sha256": "ab" * 32}]}})
    assert resolution.record()["calibrant_sha256"] == "ab" * 32
    resolution = powder_resolution(report)
    assert resolution.source == "LaB6_0001.tif" and resolution.distance_m == pytest.approx(0.2)
    assert resolution.pixel_m == pytest.approx((172e-6, 172e-6)) and resolution.points == ((1.51, 0.012, 1e-4),)
    assert powder_resolution({**report, "powder": {"rings": 5}}) is None
    panel = GuidedResultsPanel(lambda: None)
    asked = []
    panel.resolutionRequested.connect(lambda: asked.append(True))
    try:
        panel.show_report(report)
        button = panel.findChild(QPushButton, "guidedUseResolution")
        assert button is not None and "LaB₆" in button.toolTip()
        button.click()
        assert asked == [True]
        panel.show_report({**report, "powder": {"rings": 5, "fwhm_range": [0.012, 0.012], "fitted": 1}})
        assert panel.findChild(QPushButton, "guidedUseResolution") is None
    finally:
        panel._dispose()


def test_rings_wider_than_the_instrument_s_are_not_offered_as_its_resolution(qt_application) -> None:
    """Silver behenate's rings are widened by its few stacked layers, a mesophase's by its domains: the button is
    greyed out, with the reason in view. Rings whose shape the fit does not describe are left out; with none left,
    the reason is said too. A report from before shape misfits were left out keeps all its widths."""
    from PyQt5.QtWidgets import QLabel, QPushButton

    from src.gimap.features.assistant.application.powder_procedure import (
        NOT_RESOLUTION_AGBH, NOT_RESOLUTION_MESOPHASE, NOT_RESOLUTION_SHAPES, powder_resolution, resolution_refusal)
    from src.gimap.features.assistant.presentation.guided_results import GuidedResultsPanel

    powder = {"rings": 3, "fwhm_range": [0.012, 0.014], "fitted": 2,
              "widths": [[1.51, 0.012, 1e-4], [1.75, 0.014, 1e-4]], "resolution_widths": [[1.51, 0.012, 1e-4]]}
    report = {"ok": True, "procedure": "transmission", "frame": "/data/LaB6_0001.tif", "needs_attention": [],
              "rings": [], "decisions": [], "transmission": None, "peak_search": {"status": "ok"},
              "peaks": [{"q": 1.51, "d_A": 4.16, "fwhm": 0.012, "snr": 40.0, "flags": [], "caveat": ""}],
              "powder": powder, "geometry": {"source": "setup.poni", "distance_mm": 200.0, "wavelength_A": 1.0,
                                             "pixel_size_um": [172.0, 172.0]}}
    assert resolution_refusal(report) == "" and powder_resolution(report).points == ((1.51, 0.012, 1e-4),)
    old = {**report, "powder": {key: value for key, value in powder.items() if key != "resolution_widths"}}
    assert len(powder_resolution(old).points) == 2
    cases = ({**report, "frame": "/data/AgBe_0001.tif"}, NOT_RESOLUTION_AGBH), (
        {**report, "powder": {**powder, "structure": {"record": {}, "template": "lamellae", "values": {}}}},
        NOT_RESOLUTION_MESOPHASE), (
        {**report, "powder": {**powder, "resolution_widths": []}}, NOT_RESOLUTION_SHAPES)
    panel = GuidedResultsPanel(lambda: None)
    try:
        for refused, reason in cases:
            assert resolution_refusal(refused) == reason and powder_resolution(refused) is None
            panel.show_report(refused)
            button = panel.findChild(QPushButton, "guidedUseResolution")
            assert button is not None and not button.isEnabled()
            assert panel.findChild(QLabel, "guidedResolutionRefused").text() == reason
        panel.show_report(report)
        assert panel.findChild(QPushButton, "guidedUseResolution").isEnabled()
        assert panel.findChild(QLabel, "guidedResolutionRefused") is None
    finally:
        panel._dispose()


def test_a_resolution_is_kept_between_sessions_with_the_date_it_was_given() -> None:
    resolution = InstrumentResolution.from_peaks("LaB6_0001.tif", DISTANCE_M, WAVELENGTH, (PIXEL, PIXEL),
                                                 [(1.0, 0.010, float("nan")), (2.0, 0.014, 2e-4)], sha256="ab12")
    stored = resolution.stored("2026-12-01")
    assert stored["points"][0][2] is None and stored["given"] == "2026-12-01"  # no NaN in the settings file
    read, given = InstrumentResolution.from_stored(stored)
    assert given == "2026-12-01" and read.same(resolution) and read.sha256 == "ab12"
    assert read.at(1.5).fwhm == pytest.approx(0.012)
    assert InstrumentResolution.from_stored({"source": "x"}) is None and InstrumentResolution.from_stored(3) is None


def test_fit_peaks_offers_a_calibrant_of_an_earlier_session_and_never_takes_it_unasked(page) -> None:  # noqa: F811
    from src.gimap.features.analyze.presentation.bindings.session_memory import MAX_RESOLUTIONS

    page.fit_peaks_button.click()
    dialog = page._peak_window_dialog
    low, high = _ring_window(dialog)
    dialog.low_spin.setValue(low)
    dialog.high_spin.setValue(high)
    centre = 0.5 * (low + high)
    page.use_instrument_resolution(_resolution(centre - 0.5, centre + 0.5))  # given: kept, with today's date
    kept = page.saved_resolutions()
    assert len(kept) == 1 and kept[0][1] and kept[0][0].source == "LaB6_0001.tif"
    page.instrument_resolution = None  # as in a new session: nothing given in it
    dialog.resolution_changed()
    assert dialog.instrument_spin.value() == 0.0  # offered, not taken
    text = dialog.resolution_label.text()
    assert dialog.resolution_row.isVisibleTo(dialog) and dialog.resolution_use.isVisibleTo(dialog)
    assert not dialog.resolution_clear.isVisibleTo(dialog)
    assert text.startswith("The rings of LaB6_0001.tif, given as the instrument's resolution on ")
    assert "Use them only if the beam size and the slits are as they were then." in text
    dialog.instrument_spin.setValue(0.02)  # a value of the person's: nothing is offered over it
    dialog.low_spin.setValue(low + 0.01)
    assert not dialog.resolution_row.isVisibleTo(dialog)
    dialog.instrument_spin.setValue(0.0)
    dialog.low_spin.setValue(low)
    dialog.resolution_use.click()  # accepted: taken, said as any calibrant is
    assert page.instrument_resolution is not None
    assert dialog.instrument_spin.value() == pytest.approx(0.012, abs=1e-5)
    assert "interpolated at q" in dialog.resolution_label.text() and dialog.resolution_clear.isVisibleTo(dialog)
    assert page.saved_resolutions()[0][1] == kept[0][1]  # taken again: the date it was first given stays
    for index in range(MAX_RESOLUTIONS + 2):  # other set-ups: the newest few are kept
        page.remember_resolution(_resolution(centre - 0.5, centre + 0.5, distance=DISTANCE_M * (1.1 + 0.1 * index)))
    assert len(page.saved_resolutions()) == MAX_RESOLUTIONS
    assert page.saved_resolution_for(page.view_model.state.analysis.geometry) is None  # (pushed out)
    page.use_instrument_resolution(_resolution(centre - 0.5, centre + 0.5))
    dialog.resolution_clear.click()  # Clear: forgotten here and for later sessions
    assert page.saved_resolution_for(page.view_model.state.analysis.geometry) is None
    assert all(item.source == "LaB6_0001.tif" for item, _ in page.saved_resolutions())  # (the other set-ups stay)

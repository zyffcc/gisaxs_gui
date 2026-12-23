"""Geometry Calibration in the pixels of Analyze, where half a pixel is easiest to lose.

The first and the last pixel of the frame, a beam centre outside the detector, a value typed on an edge, the
profile as the next start of the program reads it from the user folder, a switch of language and theme, and
what a calibration file may state about its beam centres. Every result here is made up (no calibration run):
the fit keeps pixel-centre indices (the centre of the first pixel is 0.0), the window shows and takes
canonical pixels (the centre of the first pixel is 0.5), and the saved profile is the same point.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QApplication, QMessageBox

from src.gimap.app import AppContext
from src.gimap.app.presentation import i18n
from src.gimap.app.presentation.components import visible_toasts
from src.gimap.app.presentation.theme import apply_theme
from src.gimap.features.calibration.domain import (
    CalibrationCandidate,
    CalibrationResult,
    DetectorImage,
    MatchedRing,
)
from src.gimap.features.calibration.infrastructure.adapters import JsonCalibrationStorageAdapter
from src.gimap.features.calibration.presentation.dialog import GeometryCalibrationDialog
from src.gimap.integrations.state import (
    InMemoryInstrumentProfileRepository,
    InMemorySessionRepository,
    InMemorySettingsRepository,
    InMemoryUserPreferencesRepository,
    JsonInstrumentProfileRepository,
)

ROWS, COLUMNS = 1043, 981
UNKNOWN = "This calibration file states a beam-centre convention this version does not know."


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _settle(app, seconds: float = 0.15) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _until(app, condition, seconds: float = 10.0) -> None:
    """Process events until ``condition()`` holds or ``seconds`` pass (a debounced redraw on a busy runner)."""
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _context(profiles=None) -> AppContext:
    return AppContext(
        settings=InMemorySettingsRepository({}),
        session=InMemorySessionRepository(),
        preferences=InMemoryUserPreferencesRepository(),
        instrument_profiles=profiles if profiles is not None else InMemoryInstrumentProfileRepository(),
    )


def _candidate(x: float, y: float, distance: float = 1500.0) -> CalibrationCandidate:
    return CalibrationCandidate(
        "agbh", x, y, distance, matched_ring_count=2, rms_residual_px=0.8, confidence="High",
        matched_rings=[MatchedRing(0, 0.1076, 150.2, 150.0, 0.2)], detected_peak_radii_px=[150.2, 300.3],
    )


def _result(source: Path, x: float, y: float) -> CalibrationResult:
    selected = _candidate(x, y)
    return CalibrationResult(
        str(source), 10, 20, "abc", 12.0, 12.398419843320026 / 12.0, "Pilatus 1M", 172e-6, 172e-6,
        selected, [selected], "2026-10-13T08:00:00+00:00", metadata={"image_shape": [ROWS, COLUMNS]},
    )


def _former_payload(result: CalibrationResult) -> dict:
    """The record as the first release wrote it: no word about the convention of its centres."""
    payload = asdict(result)
    payload["format"] = "gimap-geometry-calibration"
    payload["format_version"] = 1
    return payload


def _show(dialog, result: CalibrationResult) -> None:
    """Put a result into the window as a finished calibration does."""
    dialog.result = result
    dialog._remember_fitted_geometry()
    dialog._populate_candidates()
    dialog.manual_group.setChecked(False)
    dialog._show_candidate(result.selected_candidate)
    _settle(_app())


def _dispose(dialog) -> None:
    dialog.close()
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _apply(dialog):
    for toast in visible_toasts(dialog.right):
        toast.close()
    dialog.apply_result()
    _settle(_app(), 0.1)
    return dialog.view_model.last_profile


@pytest.fixture
def window(tmp_path, monkeypatch):
    """The window with a frame of ones (981 × 1043 px) and nothing calibrated yet."""
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: pytest.fail("no warning expected"))
    app = _app()
    dialog = GeometryCalibrationDialog(app_context=_context())
    dialog.resize(1180, 760)
    dialog.show()
    data = np.ones((ROWS, COLUMNS), dtype=np.float32)
    dialog._image_loaded(DetectorImage(data, np.zeros(data.shape, dtype=bool), tmp_path / "frame.cbf"))
    _settle(app, 0.2)
    yield dialog
    _dispose(dialog)


# -- where the fit puts the centre ------------------------------------------------------------------


@pytest.mark.parametrize(
    "fitted",
    [
        (0.0, 0.0),  # the centre of the first pixel
        (-0.5, -0.5),  # the corner of the frame
        (COLUMNS - 1.0, ROWS - 1.0),  # the centre of the last pixel
        (-250.3, 400.0),  # left of the detector (a GIWAXS frame with the direct beam off the module)
        (412.0, -37.25),  # above it
        (99999.25, -99999.25),  # as far as the fields go
    ],
)
def test_a_fitted_centre_anywhere_is_shown_and_saved_as_the_same_point(window, tmp_path, fitted) -> None:
    dialog = window
    shown = (fitted[0] + 0.5, fitted[1] + 0.5)
    _show(dialog, _result(tmp_path / "frame.cbf", *fitted))

    assert dialog.result_center_x.text() == f"{shown[0]:.7g} px"
    assert dialog.result_center_y.text() == f"{shown[1]:.7g} px"
    assert dialog.candidate_table.item(0, 2).text() == f"{shown[0]:.7g}, {shown[1]:.7g}"
    vertical, horizontal = dialog.axes.lines
    assert (vertical.get_xdata()[0], horizontal.get_ydata()[0]) == shown
    assert tuple(dialog.axes.images[0].get_extent()) == (0.0, float(COLUMNS), float(ROWS), 0.0)

    # Manual mode on, nothing edited, Apply: the fit is the fit to the last digit, the profile the same point.
    dialog.manual_group.setChecked(True)
    _settle(_app())
    assert (dialog.manual_x.value(), dialog.manual_y.value()) == pytest.approx(shown, abs=5e-4)
    profile = _apply(dialog)
    selected = dialog.result.selected_candidate
    assert (selected.center_x_px, selected.center_y_px) == fitted and selected.warnings == []
    assert (profile.geometry.beam_center_x_px, profile.geometry.beam_center_y_px) == shown
    (toast,) = visible_toasts(dialog.right)
    assert f"centre ({shown[0]:.7g}, {shown[1]:.7g}) px" in toast.text()
    # The settings another tool reads keep the fit's own numbers, as in every earlier version.
    settings = dialog.app_context.settings
    assert (settings.get("detector", "beam_center_x"), settings.get("detector", "beam_center_y")) == fitted


@pytest.mark.parametrize(
    "typed",
    [
        (0.0, 0.0),  # the top-left corner of the frame
        (0.5, 0.5),  # the centre of the first pixel
        (float(COLUMNS), float(ROWS)),  # the bottom-right corner
        (COLUMNS - 0.5, ROWS - 0.5),  # the centre of the last pixel
        (-12.345, 2000.001),  # outside the frame, left and below
    ],
)
def test_a_centre_typed_on_an_edge_is_saved_exported_and_read_back_as_typed(window, tmp_path, typed) -> None:
    dialog = window
    result = _result(tmp_path / "frame.cbf", 400.0, 500.0)
    _show(dialog, result)
    dialog.manual_group.setChecked(True)
    dialog.manual_x.setValue(typed[0])
    dialog.manual_y.setValue(typed[1])
    def drawn():
        vertical, horizontal = dialog.axes.lines
        return vertical.get_xdata()[0], horizontal.get_ydata()[0]

    _until(_app(), lambda: drawn() == pytest.approx(typed, abs=1e-9))  # the overlay follows the fields (debounced)
    vertical, horizontal = dialog.axes.lines
    assert (vertical.get_xdata()[0], horizontal.get_ydata()[0]) == pytest.approx(typed, abs=1e-9)
    geometry = _apply(dialog).geometry
    assert (geometry.beam_center_x_px, geometry.beam_center_y_px) == pytest.approx(typed, abs=1e-9)
    stored = dialog.result.selected_candidate  # the fit's pixels: half a pixel lower
    assert (stored.center_x_px, stored.center_y_px) == pytest.approx((typed[0] - 0.5, typed[1] - 0.5), abs=1e-9)

    target = tmp_path / "typed.gimap-calibration.json"
    JsonCalibrationStorageAdapter().save(dialog.result, target)
    other = GeometryCalibrationDialog(app_context=_context())
    try:
        other.import_result_from(str(target))
        assert (other.result_center_x.text(), other.result_center_y.text()) == (
            f"{typed[0]:.7g} px", f"{typed[1]:.7g} px"
        )
        assert (other.manual_x.value(), other.manual_y.value()) == pytest.approx(typed, abs=5e-4)
    finally:
        _dispose(other)

    # 'Finish manual': the fitted solution again, also for Apply.
    dialog.manual_group.setChecked(False)
    dialog._commit_manual_values()
    assert (stored.center_x_px, stored.center_y_px) == (400.0, 500.0)


# -- the user folder ---------------------------------------------------------------------------------


def test_the_next_start_reads_the_centre_the_window_showed(tmp_path, monkeypatch) -> None:
    """Apply writes the profile file; another start reads it, and applying the same file again asks nothing."""
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **_k: (asked.append(args[2]), QMessageBox.Yes)[1])
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: pytest.fail("no warning expected"))
    store = tmp_path / "home" / "instrument_profiles.json"
    store.parent.mkdir()
    fitted = (182.47412173380593, 264.3439878683439)  # many digits: nothing may be rounded on the way
    shown = (fitted[0] + 0.5, fitted[1] + 0.5)
    exported = tmp_path / "first.gimap-calibration.json"

    first = GeometryCalibrationDialog(app_context=_context(JsonInstrumentProfileRepository(store)))
    try:
        _show(first, _result(tmp_path / "missing.edf", *fitted))
        name = _apply(first).name
        JsonCalibrationStorageAdapter().save(first.result, exported)
        window_text = (first.result_center_x.text(), first.result_center_y.text())
    finally:
        _dispose(first)
    assert asked == []  # a new profile: nothing to overwrite
    (written,) = json.loads(store.read_text(encoding="utf-8"))["profiles"]
    assert (written["geometry"]["beam_center_x_px"], written["geometry"]["beam_center_y_px"]) == shown
    assert window_text == (f"{shown[0]:.7g} px", f"{shown[1]:.7g} px")

    # The next start: a repository of its own on the same file.
    again = JsonInstrumentProfileRepository(store)
    geometry = again.find(name).geometry
    assert (geometry.beam_center_x_px, geometry.beam_center_y_px) == shown
    second = GeometryCalibrationDialog(app_context=_context(again))
    try:
        second.import_result_from(str(exported))
        assert (second.result_center_x.text(), second.result_center_y.text()) == window_text
        _apply(second)
    finally:
        _dispose(second)
    assert asked == []  # the same geometry: no "moves the beam centre … significantly"
    (rewritten,) = json.loads(store.read_text(encoding="utf-8"))["profiles"]
    assert rewritten["geometry"] == written["geometry"]


# -- language and theme -----------------------------------------------------------------------------


def test_language_and_theme_change_no_number(window, tmp_path) -> None:
    dialog = window
    app = _app()
    _show(dialog, _result(tmp_path / "frame.cbf", 400.0, 500.0))

    def numbers():
        vertical, horizontal = dialog.axes.lines
        return (
            dialog.result_center_x.text(), dialog.result_center_y.text(), dialog.candidate_table.item(0, 2).text(),
            dialog.manual_x.value(), dialog.manual_y.value(), tuple(dialog.axes.images[0].get_extent()),
            vertical.get_xdata()[0], horizontal.get_ydata()[0],
        )

    before = numbers()
    assert before[:3] == ("400.5 px", "500.5 px", "400.5, 500.5")
    try:
        for language, theme in (("zh", "dark"), ("en", "dark"), ("zh", "light"), ("en", "light")):
            i18n.apply_language(language, [dialog])
            apply_theme(theme, 9)
            _settle(app, 0.2)
            assert numbers() == before, (language, theme)
            _apply(dialog)
            (toast,) = visible_toasts(dialog.right)
            assert "(400.5, 500.5) px" in toast.text(), (language, theme)
    finally:
        i18n.apply_language("en")
        apply_theme("light", 9)


# -- reduced previews of large detectors ----------------------------------------------------------------


@pytest.mark.parametrize("shape", [(2162, 2068), (2001, 2003), (3001, 3002)])  # every 2nd, 2nd and 3rd pixel
def test_a_reduced_preview_keeps_every_drawn_pixel_under_the_overlays(shape) -> None:
    app = _app()
    rows, columns = shape
    stride = int(np.ceil(np.sqrt(rows * columns / 1_400_000)))
    assert stride > 1
    data = np.ones(shape, dtype=np.float32)
    kept = [(0, 0), (stride * 100, stride * 150), ((rows - 1) // stride * stride, (columns - 1) // stride * stride)]
    for row, column in kept:
        data[row, column] = 5000.0
    dialog = GeometryCalibrationDialog(app_context=_context())
    dialog.resize(1180, 760)
    dialog.show()
    try:
        dialog._image_loaded(DetectorImage(data, np.zeros(shape, dtype=bool), Path("large_detector.cbf")))
        _settle(app, 0.2)
        dialog.fit_preview_to_image()
        dialog.canvas.draw()
        assert dialog.axes.get_xlim() == (0.0, float(columns)) and dialog.axes.get_ylim() == (float(rows), 0.0)
        image = dialog.axes.images[0]
        to_screen = dialog.axes.transData.transform
        for row, column in kept:  # the value drawn over the centre of a kept pixel is that pixel's
            x, y = to_screen((column + 0.5, row + 0.5))
            assert float(image.get_cursor_data(SimpleNamespace(x=x, y=y))) == pytest.approx(np.log1p(5000.0), rel=1e-6)
        # A centre marked on a kept pixel lies on its block, whatever the size of the frame.
        row, column = kept[1]
        _show(dialog, _result(Path("large_detector.cbf"), float(column), float(row)))
        vertical, horizontal = dialog.axes.lines
        assert (vertical.get_xdata()[0], horizontal.get_ydata()[0]) == (column + 0.5, row + 0.5)
    finally:
        _dispose(dialog)


# -- what a file may state ------------------------------------------------------------------------------


@pytest.mark.parametrize("stated", ["", {}, {"name": None}, {"name": ["index"]}, "INDEX", " index", 1, True, []])
def test_a_convention_that_is_not_spelled_as_known_is_refused(tmp_path, stated) -> None:
    payload = _former_payload(_result(tmp_path / "missing.edf", 182.25, 264.75))
    payload["metadata"]["center_convention"] = stated
    path = tmp_path / "stated.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        JsonCalibrationStorageAdapter().load(path)
    assert str(refused.value) == UNKNOWN


@pytest.mark.parametrize("change", ["metadata_null", "no_metadata", "no_candidates"])
def test_an_older_file_with_less_in_it_reads_as_indices_and_is_written_with_the_convention(tmp_path, change) -> None:
    payload = _former_payload(_result(tmp_path / "missing.edf", 182.25, 264.75))
    if change == "metadata_null":
        payload["metadata"] = None
    elif change == "no_metadata":
        del payload["metadata"]
    else:
        del payload["candidates"]
    path = tmp_path / "older.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    storage = JsonCalibrationStorageAdapter()
    loaded = storage.load(path)
    assert (loaded.selected_candidate.center_x_px, loaded.selected_candidate.center_y_px) == (182.25, 264.75)
    storage.save(loaded, tmp_path / "again.json")
    written = json.loads((tmp_path / "again.json").read_text(encoding="utf-8"))
    assert written["metadata"]["center_convention"]["name"] == "index"
    assert written["selected_candidate"]["center_x_px"] == 182.25


@pytest.mark.parametrize("recorded, expected", [(False, (300.4, 300.4)), (True, (450.6, 225.3))])
def test_detected_rings_follow_the_recorded_profile_metric(window, tmp_path, recorded, expected):
    result = _result(tmp_path / "frame.cbf", 400., 400.)
    result.pixel_size_x_m, result.pixel_size_y_m = 75e-6, 150e-6
    if recorded:
        result.metadata["radial_profile_unit"] = "mean_pixel_pitch"
    _show(window, result)
    detected = next(patch for patch in window.axes.patches if patch.get_linestyle() == ":")
    assert detected.center == (400.5, 400.5)
    assert (detected.width, detected.height) == pytest.approx(expected)



def test_manual_distance_updates_preview_and_saved_evidence_without_rounding_the_centre(window, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog
    from src.gimap.features.calibration.application.headless import describe_calibration
    from src.gimap.features.calibration.domain.instrument_profile import calibration_poni_text, calibration_source
    from src.gimap.features.calibration.domain.models import CalibrationResult

    result = _result(tmp_path / "frame.cbf", 122.456789, 234.987654)
    fitted = result.selected_candidate
    fitted.point_rms_px, fitted.initial_point_rms_px = 0.21, 1.0
    original = fitted.center_x_px, fitted.center_y_px
    _show(window, result)
    window._set_running(False)
    window.manual_refine_button.click()
    window.manual_distance.setValue(1502.123)
    assert window.result_labels["Distance"].text() == "1502.123 mm"
    assert window.job_status.state_label.text() == "UNVERIFIED"
    assert "Predicted rings" in window.overlay_legend.text() and "Matched" not in window.overlay_legend.text()
    window.manual_distance.setValue(1500.)
    assert window.result_labels["Confidence"].text() == "High"
    assert window.result_labels["RMS residual"].text() == "0.21 px"
    assert (fitted.center_x_px, fitted.center_y_px) == original
    window.manual_distance.setValue(1502.)
    assert window.result_labels["Distance"].text() == "1502 mm"
    assert window.result_labels["Confidence"].text() == "Unverified"
    assert window.result_labels["RMS residual"].text() == "—"
    assert window.result_labels["Matched rings"].text() == "—"
    assert window.result_group.title() == "Manual · 1502 mm"
    assert window.candidate_table.item(0, 0).text() == "Manual"
    assert window.candidate_table.item(0, 1).text() == "1502 mm"
    assert window.candidate_table.item(0, 4).text() == "—"
    assert "Manual" in window.stage_label.text() and "High" not in window.stage_label.text()
    from src.gimap.app.presentation.i18n import apply_language
    try:
        apply_language("zh", [window])
        assert window.candidate_table.item(0, 0).text() == "手动"
        assert window.result_labels["Confidence"].text() == "未验证"
        assert "1502 mm" in window.result_group.title()
    finally:
        apply_language("en", [window])
    assert window.manual_distance.value() == 1502.
    assert window.progress.value() == 0
    path = tmp_path / "manual.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    window.export_result()
    assert "1502 mm" in window.stage_label.text() and "Unverified" in window.stage_label.text()
    payload = json.loads(path.read_text(encoding="utf-8"))
    c = payload["selected_candidate"]
    assert c["distance_mm"] == 1502. and (c["center_x_px"], c["center_y_px"]) == original
    assert c["confidence"] == "Unverified" and c["rms_residual_px"] is None
    assert c["matched_ring_count"] == 0 and not c["matched_rings"]
    prior = payload["metadata"]["manual_geometry"]["prior_fit"]
    assert prior["distance_mm"] == 1500 and prior["confidence"] == "High"
    assert prior["matched_ring_count"] == 2 and prior["point_rms_px"] == .21
    reopened = CalibrationResult.from_dict(payload)
    assert reopened.to_dict()["metadata"]["manual_geometry"]["prior_fit"] == prior
    assert describe_calibration(reopened)["rms_residual_px"] is None
    assert "unverified" in calibration_poni_text(reopened)
    assert "unverified" in calibration_source(reopened)
    window.reset_manual_button.click()
    assert window.result_labels["Confidence"].text() == "High"
    assert window.result_labels["RMS residual"].text() == "0.21 px"
    assert "manual_geometry" not in result.to_dict()["metadata"]
    assert result.selected_candidate.distance_mm == 1500
    window.import_result_from(str(path))
    assert "Manual" in window.stage_label.text()
    window.manual_refine_button.click()
    window.manual_distance.setValue(1500.)
    assert window.result_labels["Distance"].text() == "1500 mm"
    assert window.prior_distance.isHidden()
    assert window.result_labels["Confidence"].text() == "Unverified"
    assert window.result_labels["RMS residual"].text() == "—"


def test_reopening_legacy_manual_records_does_not_restore_stale_metrics(tmp_path):
    from src.gimap.features.calibration.domain.models import CalibrationResult, MANUAL_REFINEMENT_WARNING

    payload = _result(tmp_path / "frame.cbf", 100, 100).to_dict()
    payload["selected_candidate"]["warnings"] = [MANUAL_REFINEMENT_WARNING]
    restored = CalibrationResult.from_dict(payload)
    changed = restored.selected_candidate
    assert changed.confidence == "Unverified" and changed.rms_residual_px is None
    assert not changed.matched_rings
    assert "prior_fit" not in restored.to_dict()["metadata"]["manual_geometry"]


def test_enter_confirms_a_manual_distance_without_starting_another_fit(window, tmp_path):
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication, QLineEdit
    from PyQt5.QtTest import QTest

    _show(window, _result(tmp_path / "frame.cbf", 122.456789, 234.987654))
    window._set_running(False)
    window.manual_refine_button.click()
    started = []
    window.calibrate_button.clicked.disconnect()
    window.calibrate_button.clicked.connect(lambda: started.append(True))
    window.activateWindow()
    assert not window.calibrate_button.isDefault()
    window.calibrate_button.setEnabled(True)
    field = window.manual_distance
    field.setFocus()
    _settle(_app())
    field.selectAll()
    QTest.keyClicks(field, "1503.125")
    QTest.keyClick(field, Qt.Key_Return)
    assert not started
    assert window.result_labels["Distance"].text() == "1503.125 mm"
    assert window.candidate_table.item(0, 1).text() == "1503.125 mm"
    QTest.mouseDClick(field.lineEdit(), Qt.LeftButton)
    assert field.lineEdit().selectedText() == "1503.125"
    for spin in (window.manual_x, window.manual_y):
        spin.setFocus()
        QTest.keyClick(spin, Qt.Key_Enter)
    assert not started
    # The inputs of a run too: Return confirms the typed estimate and starts nothing.
    field = window.estimated_distance_spin
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "1600")
    QTest.keyClick(field, Qt.Key_Return)
    for spin in (window.energy_spin, window.wavelength_spin, window.pixel_x_spin):
        spin.setFocus()
        QTest.keyClick(spin, Qt.Key_Return)
        QTest.keyClick(spin.findChild(QLineEdit), Qt.Key_Return)  # sent to the field's own line edit
    assert not started and field.value() == 1600.0
    # Nothing with the focus (a value typed, then the field left): Return goes to the window and starts nothing.
    window.setFocus()
    QApplication.focusWidget() and QApplication.focusWidget().clearFocus()
    QTest.keyClick(window, Qt.Key_Return)
    QTest.keyClick(window, Qt.Key_Enter)
    assert not started
    window.calibrate_button.setFocus()  # a button with the focus is still pressed with Return
    QTest.keyClick(window, Qt.Key_Return)
    assert started == [True]


def test_revised_import_updates_the_selected_row_and_keeps_original_evidence(window, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog
    from src.gimap.features.calibration.domain.manual_refinement import commit_manual_refinement

    original = _result(tmp_path / "frame.cbf", 122.456789, 234.987654)
    original.candidates.insert(0, _candidate(10., 20., 900.))
    commit_manual_refinement(original, enabled=True, center_x_px=122.456789, center_y_px=234.987654, distance_mm=1502.)
    record = tmp_path / "first.json"
    JsonCalibrationStorageAdapter().save(original, record)
    window.import_result_from(str(record))
    assert window.candidate_table.currentRow() == 1
    assert "1500 mm (superseded)" in window.prior_distance.text()
    assert window.prior_distance.isVisible()
    window.manual_refine_button.click()
    window.manual_distance.setValue(1503.125)
    path = tmp_path / "second.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    window.export_result()
    assert window.candidate_table.item(1, 1).text() == "1503.125 mm"
    assert "Read back" in window.stage_label.text() and "Unverified" in window.stage_label.text()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["selected_candidate"] == payload["candidates"][1]
    assert payload["selected_candidate"]["distance_mm"] == 1503.125
    assert payload["metadata"]["manual_geometry"] == original.to_dict()["metadata"]["manual_geometry"]
    assert payload["candidates"][0]["distance_mm"] == 900.
    window.reset_manual_button.click()
    assert window.result_labels["Distance"].text() == "1502 mm"
    assert window.result_labels["Confidence"].text() == "Unverified"
    window.import_result_from(str(path))
    assert window.candidate_table.currentRow() == 1
    assert window.result_labels["Distance"].text() == "1503.125 mm"
    assert window.result_labels["Confidence"].text() == "Unverified"


def test_manual_readback_rejects_a_different_distance_and_skips_poni(tmp_path):
    from src.gimap.features.calibration.application.use_cases import ExportCalibration
    from src.gimap.features.calibration.domain.manual_refinement import commit_manual_refinement

    result = _result(tmp_path / "frame.cbf", 122.456789, 234.987654)
    commit_manual_refinement(result, enabled=True, center_x_px=122.456789, center_y_px=234.987654, distance_mm=1502.)

    class Changed(JsonCalibrationStorageAdapter):
        def load(self, path):
            assert path.suffix == ".json"
            saved = super().load(path)
            saved.selected_candidate.distance_mm += 1
            return saved

    export = ExportCalibration(Changed())
    with pytest.raises(ValueError, match="saved calibration differs"):
        export(result, tmp_path / "edited.json")
    assert not (tmp_path / "edited.json").exists()  # a record that does not say what was selected is not left
    export(result, tmp_path / "edited.poni")
    assert "unverified" in (tmp_path / "edited.poni").read_text(encoding="utf-8")


def test_manual_readback_accepts_unset_statistics(tmp_path):
    """NaN (an unset statistic) reads back as NaN: the same record, not a difference."""
    from src.gimap.features.calibration.application.use_cases import ExportCalibration
    from src.gimap.features.calibration.domain.manual_refinement import commit_manual_refinement

    result = _result(tmp_path / "frame.cbf", 122.456789, 234.987654)
    commit_manual_refinement(result, enabled=True, center_x_px=122.456789, center_y_px=234.987654, distance_mm=1502.)
    result.selected_candidate.center_x_sigma_px = float("nan")
    ExportCalibration(JsonCalibrationStorageAdapter())(result, tmp_path / "nan.json")
    assert (tmp_path / "nan.json").exists()


def test_old_record_with_detached_manual_selection_shows_both_geometries(window, tmp_path):
    from src.gimap.features.calibration.domain.manual_refinement import commit_manual_refinement

    result = _result(tmp_path / "frame.cbf", 100, 200)
    commit_manual_refinement(result, enabled=True, center_x_px=100, center_y_px=200, distance_mm=1502.)
    payload = result.to_dict()
    payload["selected_candidate"]["distance_mm"] = 1503.
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    window.import_result_from(str(path))
    assert window.candidate_table.currentRow() == 0
    assert window.result_labels["Distance"].text() == "1503 mm"
    assert [window.candidate_table.item(i, 1).text() for i in range(2)] == ["1503 mm", "1502 mm"]

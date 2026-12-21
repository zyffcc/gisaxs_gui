"""A first calibration with the public AgBh frame and its documented test wavelength."""

from pathlib import Path

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation import i18n
from src.gimap.features.calibration.presentation.dialog import GeometryCalibrationDialog
from src.gimap.shared.detector_io.metadata import extract_cbf_metadata, extract_edf_metadata
from src.gimap.shared.geometry.poni import read_poni
from tests.test_calibration_presentation import _context
from tests.test_release2_calibration_window import _dispose, _wait

AGBH = Path(__file__).parent / "data/external/saxs_agbh_pyfai/Pilatus1M.edf"


def enter(spin, value):
    QTest.mouseClick(spin.lineEdit(), Qt.LeftButton)
    QTest.keyClick(spin, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClicks(spin, value)
    QTest.keyClick(spin, Qt.Key_Tab)


def test_wavelength_to_checked_calibration_and_direct_poni(qt_application, tmp_path, monkeypatch):
    dialog = GeometryCalibrationDialog(app_context=_context())
    dialog.resize(900, 560)
    dialog.show()
    try:
        assert not dialog.export_poni_button.isEnabled()
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(AGBH), ""))
        QTest.mouseClick(dialog.open_button, Qt.LeftButton)
        _wait(qt_application, lambda: dialog.image is not None and dialog.open_button.isEnabled(), 30)
        assert "from frame size" in dialog.pixel_label.text()
        assert dialog.detector_label.text().startswith("Pilatus 1M by its frame size.")  # the model to confirm
        assert dialog.run_detector_name() == "Pilatus 1M"  # the saved profile is named after it, as the line says
        assert not dialog.calibrate_button.isEnabled()
        viewport = dialog.calibrationControlsScroll.viewport()
        assert viewport.rect().contains(dialog.energy_spin.mapTo(viewport, dialog.energy_spin.rect().center()))

        enter(dialog.wavelength_spin, "0.01")
        assert dialog.energy_spin.value() == 0 and not dialog.calibrate_button.isEnabled()
        assert "exceeds 200 keV" in dialog.energy_source_label.text()
        enter(dialog.wavelength_spin, "1.0")
        assert dialog.energy_spin.value() == pytest.approx(12.39842)
        assert dialog.stage_label.text() == "Image loaded. Click Auto Calibration."
        QTest.mouseClick(dialog.calibrate_button, Qt.LeftButton)
        assert not dialog.wavelength_spin.isEnabled()
        _wait(qt_application, lambda: dialog.export_poni_button.isEnabled(), 90)
        candidate = dialog.result.selected_candidate
        assert candidate.matched_ring_count == 5
        assert not candidate.warnings
        assert "Check the ring overlay before Apply." in dialog.stage_label.text()
        assert candidate.confidence in dialog.stage_label.text()
        _wait(qt_application, lambda: dialog.stage_label.height() >= dialog.stage_label.heightForWidth(
            dialog.stage_label.width()), 3)
        assert dialog.result.metadata["pixel_size_source"] == "frame shape"
        assert dialog.result.metadata["energy_source"] == "entered by user"
        i18n.apply_language("zh", [dialog])
        assert "匹配环数：5" in dialog.stage_label.text()
        assert "根据图像尺寸推定" in dialog.pixel_label.text()
        i18n.apply_language("en", [dialog])

        def save(_parent, _title, filename, formats):
            assert filename.endswith("Pilatus1M.gimap-calibration.poni")
            assert formats == "pyFAI geometry (*.poni)"
            return str(tmp_path / "geometry"), formats

        monkeypatch.setattr(QFileDialog, "getSaveFileName", save)
        QTest.mouseClick(dialog.export_poni_button, Qt.LeftButton)
        poni = read_poni((tmp_path / "geometry.poni").read_text(encoding="utf-8"))
        assert poni.tilt.beam_distance_m == pytest.approx(candidate.distance_mm / 1000)
        assert poni.wavelength_angstrom == pytest.approx(dialog.result.wavelength_angstrom)
    finally:
        i18n.apply_language("en", [dialog])
        _dispose(dialog)


@pytest.mark.parametrize(("reader", "stated"), [
    (extract_edf_metadata, {"PSize_1": "0.0001", "PSize_2": "0.00012"}),
    (extract_cbf_metadata, {"_array_data.header_contents": "# Pixel_size 0.0001 m x 0.00012 m"}),
])
def test_inferred_and_stated_pixel_sizes_have_distinct_sources(reader, stated):
    assert reader({}, (1043, 981))["pixel_size_source"] == "frame shape"
    metadata = reader(stated, (1043, 981))
    assert metadata.get("pixel_size_source") != "frame shape"
    assert (metadata["pixel_size_x_m"], metadata["pixel_size_y_m"]) == pytest.approx((0.0001, 0.00012))


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("field,value", [("energy_spin", "12.4"), ("wavelength_spin", "1.000")])
@pytest.mark.parametrize("calibration", [True, False])
def test_one_click_replaces_required_without_select_all(qt_application, language, field, value, calibration):
    from src.gimap.features.analyze.presentation.geometry_dialog import GeometryDialog, geometry_defaults

    dialog = (GeometryCalibrationDialog(app_context=_context()) if calibration
              else GeometryDialog("sample", geometry_defaults({}, (120, 160))))
    try:
        dialog.show()
        i18n.apply_language(language, [dialog])
        qt_application.processEvents()
        spin = getattr(dialog, field)
        assert spin.value() == 0 and spin.specialValueText()
        edit = spin.lineEdit()
        QTest.mouseClick(edit, Qt.LeftButton)
        QTest.keyClicks(edit, value)
        QTest.keyClick(edit, Qt.Key_Tab)
        assert spin.value() == pytest.approx(float(value))
        assert dialog.energy_spin.value() * dialog.wavelength_spin.value() == pytest.approx(12.39842, rel=1e-5)
        QTest.mouseClick(edit, Qt.LeftButton)
        assert not edit.hasSelectedText()  # a number is editable digit by digit
    finally:
        i18n.apply_language("en", [dialog])
        if calibration:
            _dispose(dialog)
        else:
            dialog.close()


def test_pixel_dimensions_required_again_for_each_unidentified_frame(qt_application, monkeypatch):
    import numpy as np
    from src.gimap.features.calibration.domain import DetectorImage

    dialog = GeometryCalibrationDialog(app_context=_context())
    try:
        dialog.show()
        data = np.ones((120, 162), np.float32)

        def frame(name, **kwargs):
            return DetectorImage(data, np.zeros_like(data, bool), Path(name), energy_kev=12., **kwargs)

        dialog._image_loaded(frame("standard_a.tif"))
        assert not dialog.calibrate_button.isEnabled() and dialog.pixel_x_spin.value() == 0
        assert "pixel" in dialog.stage_label.text().lower()
        assert dialog.job_status.state_label.property("gimapJobState") == "idle"
        assert dialog.progress.value() == 0
        dialog.start_calibration()
        assert dialog._cal_thread is None
        assert dialog.pixel_x_spin.parent() is dialog.calibration_input_group
        enter(dialog.pixel_x_spin, "75")
        assert not dialog.calibrate_button.isEnabled()
        enter(dialog.pixel_y_spin, "80")
        assert dialog.calibrate_button.isEnabled()
        assert dialog.run_pixel_source() == "entered by user"
        assert dialog.range_combo.property("gimapSafeWheelInput")
        dialog._image_loaded(frame("standard_b.tif"))
        assert dialog.pixel_x_spin.value() == dialog.pixel_y_spin.value() == 0
        assert not dialog.calibrate_button.isEnabled()
        dialog.detector_combo.setCurrentIndex(dialog.detector_combo.findData("Pilatus 2M"))
        assert dialog.calibrate_button.isEnabled() and "Pilatus 2M" in dialog.run_pixel_source()
        dialog.detector_combo.setCurrentIndex(0)
        assert not dialog.calibrate_button.isEnabled()
        dialog._image_loaded(frame("standard_c.tif", pixel_size_x_m=75e-6, pixel_size_y_m=80e-6))
        assert dialog.run_pixel_source() == "file header" and dialog.calibrate_button.isEnabled()
        assert (dialog.pixel_x_spin.value(), dialog.pixel_y_spin.value()) == (75., 80.)
        invalid = "1" + dialog.pixel_x_spin.locale().groupSeparator() + "5"
        enter(dialog.pixel_x_spin, invalid)
        assert not dialog.calibrate_button.isEnabled() and dialog.pixel_x_spin.value() == 0
    finally:
        _dispose(dialog)


@pytest.mark.parametrize("field,value", [("pixel_x_spin", 75.), ("pixel_y_spin", 0.),
                                         ("energy_spin", 11.), ("wavelength_spin", 1.1)])
def test_pixel_edit_expires_previous_fit_and_both_exports(qt_application, tmp_path, field, value):
    import numpy as np
    from src.gimap.features.calibration.domain import DetectorImage
    from tests.test_release_tools_calibration import _result, _show

    dialog = GeometryCalibrationDialog(app_context=_context())
    try:
        dialog.show()
        data = np.ones((120, 162), np.float32)
        path = tmp_path / "powder.tif"
        dialog._image_loaded(DetectorImage(data, np.zeros_like(data, bool), path, energy_kev=12.,
                                           pixel_size_x_m=172e-6, pixel_size_y_m=172e-6))
        _show(dialog, _result(path))
        dialog._set_running(False)
        assert dialog.export_button.isEnabled()
        getattr(dialog, field).setValue(value)
        assert dialog.result is None and not dialog.apply_button.isEnabled()
        assert not dialog.export_poni_button.isEnabled() and not dialog.export_button.isEnabled()
        assert dialog.candidate_table.rowCount() == 0
        if field == "pixel_x_spin":
            assert dialog.pixel_y_spin.value() == 172
    finally:
        _dispose(dialog)


def test_an_energy_from_analyze_fills_a_frame_without_one_and_is_said_to_be_checked(qt_application):
    """Calibrate… in Analyze passes the wavelength of the geometry in use: a standard whose file states no energy
    starts from it, in the warning style and recorded as its source, never silently."""
    from src.gimap.features.calibration.presentation.bindings.energy_source import FROM_ANALYZE, SOURCE_TEXT

    dialog = GeometryCalibrationDialog(app_context=_context())
    try:
        dialog.offer_energy(12.39842 / 0.6888)
        dialog.load_image(str(AGBH))
        _wait(qt_application, lambda: dialog.image is not None and dialog.open_button.isEnabled(), 30)
        assert dialog.wavelength_spin.value() == pytest.approx(0.6888, abs=1e-4)
        assert dialog.energy_source_label.text() == SOURCE_TEXT[FROM_ANALYZE]
        assert dialog.energy_source_label.property("gimapRole") == "warning"
        assert dialog.run_energy_source() == FROM_ANALYZE == "geometry in Analyze"
    finally:
        dialog.close()
        dialog.dispose_when_idle()

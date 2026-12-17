"""SEM calibration must survive export and belong to the bytes displayed."""

import hashlib
import json

import numpy as np
from PIL import Image
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
import pytest

from src.gimap.features.sem.bootstrap import create_sem_window


@pytest.fixture
def sample(qt_application, tmp_path):
    path = tmp_path / "field.png"
    pixels = np.zeros((200, 300), dtype=np.uint8)
    pixels[20:40, 35:65] = 180
    pixels[174:180, 110:270] = 255
    Image.fromarray(pixels).save(path)
    window = create_sem_window()
    window.resize(880, 640)
    window.show()
    try:
        window.open_image(path)
        assert window._runner.wait(5)
        qt_application.processEvents()
        yield window, path
    finally:
        window.close()
        qt_application.processEvents()


def test_reloading_replaced_bytes_at_the_same_path_clears_the_calibration(sample):
    window, path = sample
    window.nm_per_pixel_spin.setValue(.65)
    window.run_button.click()
    assert window._runner.wait(5) and window.export_button.isEnabled()
    pixels = np.asarray(Image.open(path)).copy()
    pixels[19, 50] = 198
    Image.fromarray(pixels).save(path)
    window.open_image(path)
    assert window._runner.wait(5)
    assert window.nm_per_pixel_spin.value() == 0
    assert not window.run_button.isEnabled() and not window.export_button.isEnabled()


def test_typed_bar_inputs_survive_instead_of_just_the_ratio(sample):
    window, _ = sample
    window.calibration_mode_combo.setCurrentIndex(1)
    window.scale_bar_nm_spin.setValue(120)
    window.scale_bar_pixels_spin.setValue(160)
    window.run_button.click()
    assert window._runner.wait(5)
    settings = window.view_model.state.measurements.settings
    assert settings["nm_per_pixel"] == .75
    assert settings["calibration_source"] == "scale_bar_typed"
    assert (settings["scale_bar_nm"], settings["scale_bar_pixels"]) == (120, 160)
    assert settings["scale_bar_endpoints_px"] is None


def test_horizontal_bar_endpoints_are_reviewed_and_recorded(sample, tmp_path, qt_application):
    window, path = sample
    window.measure_bar_button.click()
    qt_application.processEvents()
    dialog = window.bar_dialog
    assert dialog.isVisible() and not dialog.apply_button.isEnabled()
    for x, y in ((270, 176), (110, 178)):
        point = dialog.preview.mapFromScene(x, y)
        QTest.mouseClick(dialog.preview.viewport(), Qt.LeftButton, pos=point)
    assert abs(dialog.start.value() - 270) <= 1 and abs(dialog.end.value() - 110) <= 1
    assert not dialog.apply_button.isEnabled()
    dialog.length.setValue(120)
    dialog.start.setValue(270)
    dialog.end.setValue(270)
    assert not dialog.apply_button.isEnabled()
    dialog.end.setValue(110)
    assert "160" in dialog.review.text() and "0.75" in dialog.review.text()
    assert not window.run_button.isEnabled()
    dialog.apply_button.click()
    qt_application.processEvents()
    assert window._nm_per_pixel() == .75
    assert window.run_button.isEnabled()
    window.roi_check.setChecked(True)
    window.roi_y1_spin.setValue(150)
    window.run_button.click()
    assert window._runner.wait(5)
    assert len(window.view_model.state.measurements.radius_nm) == 1
    window._export_to(tmp_path / "out")
    assert window._runner.wait(12)
    root = tmp_path / "out"
    record = json.loads((root / "sem_analysis.json").read_text(encoding="utf-8"))
    assert record["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    settings = record["measurement_settings"]
    assert settings["calibration_source"] == "scale_bar_horizontal"
    left, y0, right, y1 = settings["scale_bar_endpoints_px"]
    assert (left, right) == (110, 270) and y0 == y1 and abs(y0 - 176) <= 1
    assert settings["scale_bar_nm"] == 120 and settings["scale_bar_pixels"] == 160
    assert settings["roi_xyxy"] == [0, 0, 300, 150]
    csv = (root / "sem_particles.csv").read_text(encoding="utf-8").splitlines()
    assert json.loads(csv[0][2:])["settings"] == settings
    window.measure_bar_button.click()
    window.bar_dialog.reject()
    assert window.export_button.isEnabled()
    window.scale_bar_pixels_spin.setValue(161)
    assert not window.export_button.isEnabled()
    assert window._extraction_settings().scale_bar_endpoints_px is None


def test_bar_zoom_survives_scrollbars_and_preserves_pixel_coordinates(sample, qt_application):
    from PyQt5.QtCore import QPoint, QPointF
    from PyQt5.QtGui import QWheelEvent
    window, _ = sample
    window.measure_bar_button.click()
    qt_application.processEvents()
    dialog = window.bar_dialog
    view = dialog.preview
    original = view.transform().m11()
    center = view.viewport().rect().center()
    for _ in range(2):
        event = QWheelEvent(QPointF(center), QPointF(view.viewport().mapToGlobal(center)), QPoint(),
                            QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        qt_application.sendEvent(view.viewport(), event)
        qt_application.processEvents()
    assert view.transform().m11() > 2 * original
    view.centerOn(145, 172)
    for x in (120, 162):
        QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(x, 176))
    assert dialog.end.value() - dialog.start.value() == 42
    dialog.again.click()
    assert not dialog.apply_button.isEnabled() and not dialog.start.isEnabled()
    dialog.fit_button.click()
    qt_application.processEvents()
    assert view.transform().m11() == pytest.approx(original, rel=.05)


@pytest.mark.parametrize("exit_by", ["escape", "apply", "close"])
def test_after_reviewing_a_scale_bar_return_to_sem(qt_application, tmp_path, exit_by):
    from PyQt5.QtWidgets import QWidget
    from src.gimap.app.presentation.menu_bar import ToolWindows

    if qt_application.platformName() != "offscreen":
        pytest.skip("Focus changes are tested on an isolated Qt display")
    path = tmp_path / "reading.png"
    pixels = np.zeros((128, 180), np.uint8)
    pixels[106:110, 30:150] = 224
    Image.fromarray(pixels).save(path)
    owner = QWidget()
    owner.show()
    tools = ToolWindows(owner)
    window = tools.show("sem", create_sem_window)
    try:
        window.open_image(path, independent=True)
        assert window._runner.wait(5)
        QTest.qWait(60)
        assert qt_application.activeWindow() is window
        window.measure_bar_button.click()
        QTest.qWait(60)
        dialog = window.bar_dialog
        assert qt_application.activeModalWidget() is dialog
        if exit_by == "apply":
            dialog.length.setValue(60)
            for x in (30, 150):
                QTest.mouseClick(dialog.preview.viewport(), Qt.LeftButton, pos=dialog.preview.mapFromScene(x, 108))
            dialog.apply_button.click()
        elif exit_by == "close":
            dialog.close()
        else:
            QTest.keyClick(dialog, Qt.Key_Escape)
        QTest.qWait(60)
        assert window.run_button.isEnabled() == (exit_by == "apply")
        assert qt_application.activeWindow() is window
    finally:
        window.close()
        owner.close()
        qt_application.processEvents()

"""Start typing on a new SEM image without selecting any instructional text."""

import numpy as np
import pytest
from PIL import Image
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtTest import QTest

from src.gimap.app.presentation.i18n import apply_language, current_language
from src.gimap.features.sem.bootstrap import create_sem_window


@pytest.mark.parametrize("language", ["en", "zh"])
def test_first_click_accepts_scale_and_removing_it_invalidates_results(qt_application, tmp_path, language):
    original_language = current_language()
    path = tmp_path / "disks.png"
    pixels = np.zeros((40, 40), dtype=np.uint8)
    pixels[5:15, 5:15] = 220
    Image.fromarray(pixels).save(path)
    window = create_sem_window()
    try:
        window.resize(880, 640)
        window.show()
        apply_language(language, [window])
        window._open_source(path, "image")
        assert window._runner.wait(5)
        qt_application.processEvents()
        scale = window.nm_per_pixel_spin
        editor = scale.lineEdit()
        assert editor.placeholderText() == ("请输入标尺" if language == "zh" else "Enter calibration")
        for x in (8, 40, editor.width() - 6, None):
            window.calibration_mode_combo.setFocus()
            scale.setValue(0)
            assert not window.run_button.isEnabled()
            if x is None:
                QTest.keyClick(window.calibration_mode_combo, Qt.Key_Tab)
                assert scale.hasFocus()
            else:
                QTest.mouseClick(editor, Qt.LeftButton, pos=QPoint(x, editor.height() // 2))
            QTest.keyClicks(scale, "1.5")
            assert scale.value() == 1.5 and window.run_button.isEnabled()
            assert window._status[2]["scale"] == "1.5"
            QTest.keyClick(scale, Qt.Key_Return)
            assert scale.value() == 1.5
        window.run_button.click()
        assert window._runner.wait(5)
        assert window.export_button.isEnabled()
        table = window.particles_table
        assert table.item(0, 1).text() == ("保留" if language == "zh" else "Kept")
        window.result_tabs.setCurrentWidget(table)
        qt_application.processEvents()
        for column in (2, 3):
            title = table.horizontalHeaderItem(column).text()
            assert table.columnWidth(column) >= table.fontMetrics().horizontalAdvance(title)
            assert table.columnWidth(column) >= table.fontMetrics().horizontalAdvance(table.item(0, column).text())
        assert table.columnViewportPosition(3) + table.columnWidth(3) <= table.viewport().width()
        QTest.mouseDClick(editor, Qt.LeftButton, pos=QPoint(6, editor.height() // 2))
        assert editor.selectedText() == editor.text()
        QTest.keyClick(scale, Qt.Key_Backspace)
        assert scale.value() == 0 and not window.export_button.isEnabled()
        QTest.keyClick(scale, Qt.Key_Tab)
        assert scale.value() == 0 and not window.run_button.isEnabled()
        scale.setFocus()
        assert window.view_model.state.measurements is None
        assert "scale" not in window._status[2]
        QTest.keyClicks(scale, "0.")
        assert not window.run_button.isEnabled()
        QTest.keyClicks(scale, "75")
        assert window.run_button.isEnabled()
        window.run_button.click()
        assert window._runner.wait(5)
        expected = np.sqrt(100 / np.pi) * .75
        np.testing.assert_allclose(window.view_model.state.measurements.radius_nm, [expected])
    finally:
        window.hide()
        window.close()
        qt_application.processEvents()
        apply_language(original_language)


def test_sem_drop_and_rejected_calibration_clear_old_measurements(qt_application, tmp_path):
    from PyQt5.QtCore import QMimeData, QUrl
    from PyQt5.QtGui import QDragEnterEvent, QDropEvent

    def drop(*paths):
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        args = (QPoint(10, 10), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
        for cls in (QDragEnterEvent, QDropEvent):
            event = cls(*args)
            qt_application.sendEvent(window, event)
            if not event.isAccepted():
                return False
        return True

    if qt_application.platformName() != "offscreen":
        pytest.skip("Only use Qt's isolated clipboard")
    window = create_sem_window()
    try:
        pixels = np.zeros((40, 40), dtype=np.uint8)
        pixels[5:15, 5:15] = 220
        pixels[32, 32] = 220
        first, second = tmp_path / "a.png", tmp_path / "b.TIFF"
        for path in (first, second):
            Image.fromarray(pixels).save(path)
        window.show()
        assert window.acceptDrops()
        assert drop(first)
        assert window._runner.wait(5)
        from PyQt5.QtCore import QLocale
        window.setLocale(QLocale.c())
        for index, spin in enumerate((window.nm_per_pixel_spin, window.scale_bar_nm_spin,
                                      window.scale_bar_pixels_spin)):
            window.calibration_mode_combo.setCurrentIndex(int(index > 0))
            window.scale_bar_nm_spin.setValue(150)
            window.scale_bar_pixels_spin.setValue(100)
            window.nm_per_pixel_spin.setValue(1.5)
            good = spin.value()
            window.run_button.click()
            assert window._runner.wait(5)
            assert window.export_button.isEnabled()
            assert not drop(first, second)
            assert not drop(tmp_path / "notes.pdf")
            for bad in ("-2", "1 nm", "1,5", "1.2e-6", "2000000000", "0.1234567", "-", "-27"):
                spin.setValue(good)
                spin.setFocus()
                spin.selectAll()
                if bad == "-27":
                    QTest.keyClicks(spin, bad)
                else:
                    qt_application.clipboard().setText(bad)
                    spin.lineEdit().paste()
                assert not window.run_button.isEnabled(), (bad, spin.value())
                assert not window.export_button.isEnabled()
                assert window.view_model.state.measurements is None
                assert window._status[0] == "failed"
                QTest.keyClick(spin, Qt.Key_Tab)
                assert spin.value() == 0
                assert not window.run_button.isEnabled()
                spin.setFocus()
                spin.selectAll()
                qt_application.clipboard().setText(str(good))
                spin.lineEdit().paste()
                assert window._nm_per_pixel() == 1.5
                assert window.run_button.isEnabled()
        assert drop(second)
        assert window._runner.wait(5)
        assert not window.run_button.isEnabled()
        assert all(w.value() == 0 for w in (window.nm_per_pixel_spin, window.scale_bar_nm_spin,
                                            window.scale_bar_pixels_spin))
    finally:
        window.close()
        qt_application.processEvents()


@pytest.mark.parametrize("locale_name, valid, ambiguous", [
    ("de_DE", "1,5", "1.5"), ("en_US", "1.5", "1,5"),
])
def test_sem_decimal_separator_never_turns_one_point_five_into_fifteen(
    qt_application, locale_name, valid, ambiguous,
):
    from PyQt5.QtCore import QLocale
    from src.gimap.app.presentation.components.pixel_scale_input import PixelScaleInput

    field = PixelScaleInput(None)
    try:
        field.setLocale(QLocale(locale_name))
        field.show()
        QTest.keyClicks(field, valid)
        QTest.keyClick(field, Qt.Key_Return)
        assert field.value() == 1.5
        field.selectAll()
        QTest.keyClicks(field, ambiguous)
        assert field.value() == 0
        QTest.keyClick(field, Qt.Key_Return)
        assert field.value() == 0
        assert not field.text()
    finally:
        field.close()

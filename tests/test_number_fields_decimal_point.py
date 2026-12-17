"""Number fields take and show a decimal point under every system region (``numeric_inputs.use_decimal_point``).

Under a German or French region Qt's default would show 1,5 in a spin box and take "0.5" in a validated field as
unfinished, while the code reads the field with ``float()`` and the exported files and manuals write 0.5.
"""

from __future__ import annotations

import inspect

import pytest
from PyQt5.QtCore import QLocale
from PyQt5.QtGui import QDoubleValidator, QValidator
from PyQt5.QtWidgets import QDoubleSpinBox, QLineEdit

from src.gimap.app.presentation.components.numeric_inputs import use_decimal_point


@pytest.fixture
def german_region(qt_application):
    del qt_application
    before = QLocale()
    QLocale.setDefault(QLocale(QLocale.German, QLocale.Germany))
    yield
    QLocale.setDefault(before)


def test_a_number_field_takes_a_decimal_point_under_a_comma_region(german_region):
    del german_region
    before = QLineEdit()
    unchanged = QDoubleValidator(0.0, 1.0, 12, before)
    assert unchanged.validate("0.5", 0)[0] != QValidator.Acceptable  # what the fix is for
    use_decimal_point()
    field = QLineEdit()
    validator = QDoubleValidator(0.0, 1.0, 12, field)  # as the substrate and normalisation fields make it
    assert validator.validate("0.5", 0)[0] == QValidator.Acceptable
    assert validator.validate("0,5", 0)[0] != QValidator.Acceptable
    spin = QDoubleSpinBox()
    spin.setDecimals(3)
    spin.setRange(0.0, 1e6)
    spin.setValue(1234.5)
    assert spin.text() == "1234.500"  # no group separator either


def test_the_program_and_its_headless_runs_set_the_decimal_point_before_any_window():
    from src.gimap.app import headless_assistant, launcher

    source = inspect.getsource(launcher.launch)
    assert source.index("prepare_number_fields()") < source.index("StartupSplash(")
    assert "prepare_number_fields()" in inspect.getsource(headless_assistant._application)


def test_typing_into_a_field_that_shows_its_placeholder_replaces_the_word(qt_application):
    """A click into a field showing "required" puts the cursor into the word; without the application's filter
    (``prepare_number_fields``) the typed digits went into it and were rejected, so the field seemed dead."""
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QDoubleSpinBox, QVBoxLayout, QWidget

    window = QWidget()
    layout = QVBoxLayout(window)
    spin = QDoubleSpinBox()
    spin.setRange(0, 100)
    spin.setDecimals(4)
    spin.setSpecialValueText("required")
    shown = QDoubleSpinBox()  # a placeholder, but a number on show: ordinary editing
    shown.setRange(0, 100)
    shown.setSpecialValueText("auto")
    shown.setValue(5.0)
    layout.addWidget(spin)
    layout.addWidget(shown)
    window.show()
    QApplication.setActiveWindow(window)  # a click gives the focus only in the active window, as on a desktop
    try:
        edit = spin.lineEdit()
        QTest.mouseClick(edit, Qt.LeftButton, Qt.NoModifier, QPoint(edit.width() - 5, edit.height() // 2))
        QTest.keyClicks(spin, "6.979")
        assert spin.value() == pytest.approx(6.979)
        shown.setFocus()
        shown.lineEdit().setCursorPosition(0)
        QTest.keyClicks(shown, "1")
        assert shown.value() == pytest.approx(15.0)
    finally:
        window.close()

"""A wrapping hint in the field column of a QFormLayout keeps all its lines: the row below starts under its last line
at any width, also after its text or width changes (``components.FormHint``)."""

from __future__ import annotations

import time

from PyQt5.QtWidgets import QApplication, QFormLayout, QSpinBox, QWidget

from src.gimap.app.presentation.components import FormHint

TEXT = "Enter both sizes from the detector record. Do not guess; a wrong pixel size moves every distance and q."


def _settle(app) -> None:
    end = time.monotonic() + 0.2
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def test_the_row_below_a_wrapped_hint_starts_under_its_last_line(qt_application) -> None:
    app = QApplication.instance()
    window = QWidget()
    form = QFormLayout(window)
    form.setRowWrapPolicy(QFormLayout.WrapLongRows)
    form.addRow("Pixel X (µm):", QSpinBox())
    hint = FormHint()
    hint.setText(TEXT)
    form.addRow("Pixel size:", hint)
    below = QSpinBox()
    form.addRow("Detector:", below)
    try:
        for width in (260, 420, 900, 300):
            window.resize(width, 600)
            window.show()
            _settle(app)
            assert hint.height() >= hint.lines_height(hint.width()) > 0
            assert below.geometry().top() >= hint.geometry().top() + hint.lines_height(hint.width())
        lines = hint.lines_height(hint.width())
        hint.setText("Pixel size from the file.")
        _settle(app)
        assert hint.minimumHeight() == hint.lines_height(hint.width()) < lines  # a shorter text frees its lines
        hint.setText("")
        assert hint.minimumHeight() == 0
    finally:
        window.close()
        window.deleteLater()

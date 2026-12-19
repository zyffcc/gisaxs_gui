"""A number field that nothing has filled yet ("Required": the energy or wavelength of a calibration, a pixel size)
is drawn in the danger colour, text and frame, so that it does not read as a value; the dialogs give such fields the
``error`` role."""

from __future__ import annotations

from PyQt5.QtWidgets import QDoubleSpinBox

from src.gimap.app.presentation.theme import set_role, theme_color


def _colours(widget) -> set:
    image = widget.grab().toImage()
    return {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}


def test_a_required_field_is_drawn_in_the_danger_colour() -> None:
    spin = QDoubleSpinBox()
    spin.setSpecialValueText("Required")
    spin.setMinimum(0.0)
    spin.setValue(0.0)
    spin.resize(160, 28)
    danger = theme_color("danger").name()
    assert danger not in _colours(spin)
    set_role(spin, "error")
    assert danger in _colours(spin)
    set_role(spin, None)
    assert danger not in _colours(spin)
    spin.deleteLater()

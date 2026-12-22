"""Enter Geometry starts from the distance and the beam centre a file header states, and says so; values nobody gave
are named placeholders."""

from __future__ import annotations

import pytest

from src.gimap.features.analyze.presentation.geometry_dialog import GeometryDialog, geometry_defaults

SHAPE = (400, 300)


def _dialog(metadata):
    return GeometryDialog("sample", geometry_defaults(metadata, SHAPE))


def test_the_header_distance_and_centre_are_the_starting_values_and_are_said_to_come_from_it(qt_application) -> None:
    metadata = {"header_distance_m": 0.25, "header_beam_center": (120.5, 310.25), "header_wavelength_angstrom": 1.0}
    defaults = geometry_defaults(metadata, SHAPE)
    assert (defaults["distance_mm"], defaults["center_x"], defaults["center_y"]) == (250.0, 120.5, 310.25)
    dialog = GeometryDialog("sample", defaults)
    try:
        text = dialog.geometry_source_label.text()
        assert text.startswith("Distance and beam centre from the file header") and not dialog.geometry_source_label.isHidden()
        assert dialog.geometry_source_label.property("gimapRole") in (None, "")
        # The saved profile's source says where each came from (the record of a batch repeats it).
        assert dialog.source_text() == "distance: file header · beam centre: file header · wavelength: file header"
        dialog.distance_spin.setValue(300.0)
        assert dialog.geometry_sources() == {"distance": "entered", "centre": "header"}
        assert dialog.geometry_source_label.text().startswith("Beam centre from the file header")
        assert dialog.source_text() == "distance: entered by hand · beam centre: file header · wavelength: file header"
        dialog.center_x_spin.setValue(121.0)
        assert dialog.geometry_source_label.isHidden()
        assert dialog.source_text() == "entered by hand · wavelength: file header"
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("metadata, starts", [
    ({}, "The file states no distance and no beam centre"),
    ({"header_distance_m": 0.25}, "The file states no beam centre"),
    ({"header_beam_center": (120.5, 310.25)}, "The file states no distance"),
    ({"header_beam_center": (5000.0, -9000.0)}, "The file states no distance and no beam centre"),  # a placeholder
])
def test_values_nobody_gave_are_named_placeholders_in_the_warning_style(qt_application, metadata, starts) -> None:
    dialog = _dialog(metadata)
    try:
        assert dialog.geometry_source_label.text().startswith(starts)
        assert dialog.geometry_source_label.property("gimapRole") == "warning"
        assert "placeholder, not measured" in dialog.source_text()  # (saved as it is: the profile says so)
        if "header_beam_center" not in metadata or starts.endswith("no beam centre"):
            assert (dialog.center_x_spin.value(), dialog.center_y_spin.value()) == (150.0, 200.0)
    finally:
        dialog.deleteLater()


def test_a_geometry_in_use_says_nothing_of_the_header(qt_application) -> None:
    defaults = geometry_defaults({"header_distance_m": 0.25}, SHAPE)
    defaults.update(geometry_sources={})
    dialog = GeometryDialog("profile", defaults)
    try:
        assert dialog.geometry_source_label.isHidden() and dialog.geometry_sources() == {}
    finally:
        dialog.deleteLater()


def test_a_wrapped_note_gets_the_height_of_its_text_in_another_language(qt_application) -> None:
    """In Chinese the placeholder note wrapped to two lines and was cut off over the Profile αi row: each note is as
    high as its text needs at its width."""
    from PyQt5.QtCore import QPoint

    from src.gimap.app.presentation.i18n import apply_language

    dialog = _dialog({})
    try:
        apply_language("zh", [dialog])
        dialog.show()
        qt_application.processEvents()
        for label in (dialog.wavelength_source_label, dialog.geometry_source_label):
            assert label.isVisible() and label.height() >= label.heightForWidth(label.width())
        note = dialog.geometry_source_label
        assert note.mapTo(dialog, QPoint(0, note.height())).y() <= dialog.incidence_spin.mapTo(dialog, QPoint(0, 0)).y()
    finally:
        apply_language("en", [dialog])
        dialog.close()

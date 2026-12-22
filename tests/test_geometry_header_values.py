"""A distance or beam centre saved from the file header, or as a placeholder (Enter Geometry), is said while the frame
has it: in the Geometry card, and a placeholder also as a point to check; the Methods paragraph says the same, and
says a value typed by hand (PM 14.12). Invented geometry."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from src.gimap.features.analyze.presentation.geometry_summary import (
    FROM_HEADER, PLACEHOLDER_LINE, geometry_summary, unchecked_fields)
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from src.gimap.shared.geometry.calibration_origin import geometry_field_sources

GEOMETRY = DetectorGeometry(75e-6, 75e-6, 4.0, 514.0, 900.0, 1.0, 0.4)


def _analysis(source: str, geometry: DetectorGeometry = GEOMETRY, calibration=None):
    profile = InstrumentProfile("eiger", GEOMETRY, source=source, geometry_calibration=calibration)
    return SimpleNamespace(shape=(1065, 1030), detector_name="EIGER", geometry=geometry, kind="gisaxs",
                           resolution=SimpleNamespace(profile=profile, how="chosen"), incidence_measurement=None,
                           sample_roll_measurement=None, flat_detector=None)


def test_the_sources_a_saved_profile_names_are_read_before_its_wavelength_part():
    assert geometry_field_sources("distance: file header · beam centre: placeholder, not measured · wavelength: "
                                  "file header") == {"distance": "header", "centre": "placeholder"}
    # a profile name in the wavelength part cannot pass for a field; every field typed: the dialog names none
    assert geometry_field_sources("entered by hand · wavelength: profile Si · distance: file header") == {
        "distance": "typed", "centre": "typed"}
    assert geometry_field_sources("distance: file header · beam centre: entered by hand · wavelength: file header") == {
        "distance": "header", "centre": "typed"}
    assert geometry_field_sources(".poni loaded: calib.poni") == {}
    # a .poni read into the dialog: its fields name the file, and no field is typed (also in an older save, which
    # named the .poni only as the wavelength's source)
    assert geometry_field_sources("distance: calib.poni · beam centre: calib.poni · wavelength: calib.poni") == {}
    assert geometry_field_sources("entered by hand · wavelength: calib.poni") == {}
    assert geometry_field_sources("entered by hand · wavelength: entered by hand · known peak") == {
        "distance": "typed", "centre": "typed"}


def test_the_geometry_card_says_header_values_and_placeholders_while_the_frame_has_them():
    analysis = _analysis("distance: file header · beam centre: file header · wavelength: file header")
    assert unchecked_fields(analysis) == {"header": ("distance", "centre")}
    assert geometry_summary(analysis).endswith("\n" + FROM_HEADER[("distance", "centre")])
    analysis = _analysis("distance: placeholder, not measured · beam centre: file header · wavelength: entered by hand")
    assert unchecked_fields(analysis) == {"header": ("centre",), "placeholder": ("distance",)}
    text = geometry_summary(analysis)
    assert PLACEHOLDER_LINE[("distance",)] in text and FROM_HEADER[("centre",)] in text
    moved = _analysis("distance: placeholder, not measured · beam centre: file header · wavelength: entered by hand",
                      replace(GEOMETRY, distance_m=2.5, beam_center_x_px=520.0))  # both changed since: not said
    assert unchecked_fields(moved) == {} and "placeholder" not in geometry_summary(moved)
    calibrated = _analysis("distance: file header · beam centre: file header · wavelength: file header",
                           calibration={"status": "fitted"})
    assert unchecked_fields(calibrated) == {}
    manual = _analysis("distance: file header · beam centre: file header · wavelength: file header",
                       calibration={"status": "manual"})  # not a fitted calibration: the header values stay said
    assert unchecked_fields(manual) == {"header": ("distance", "centre")}
    assert unchecked_fields(_analysis("entered by hand · wavelength: file header")) == {}


def test_a_poni_read_into_the_geometry_dialog_is_named_in_the_saved_source_and_an_edit_after_is_typed(qt_application):
    """Load .poni… in the open Enter Geometry dialog: the saved profile's source names the file for the distance and the
    centre (not a hand entry, which Methods would say); a centre typed after it is entered by hand."""
    from src.gimap.features.analyze.presentation.geometry_dialog import SOURCE_PONI, GeometryDialog, geometry_defaults

    dialog = GeometryDialog("sample", geometry_defaults({}, (1065, 1030)))
    try:
        dialog.set_geometry(replace(GEOMETRY, distance_m=3.5), source=SOURCE_PONI, name="calib.poni")
        assert dialog.source_text().startswith(
            "distance: calib.poni · beam centre: calib.poni · wavelength: calib.poni")
        assert geometry_field_sources(dialog.source_text()) == {}
        dialog.center_x_spin.setValue(520.0)
        assert geometry_field_sources(dialog.source_text()) == {"centre": "typed"}
    finally:
        dialog.deleteLater()

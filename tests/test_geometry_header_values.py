"""A distance or beam centre saved from the file header, or as a placeholder (Enter Geometry), is said while the frame
has it: in the Geometry card, and a placeholder also as a point to check; the Methods paragraph says the same
(PM 14.12). Invented geometry."""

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
    # a profile name in the wavelength part cannot pass for a field
    assert geometry_field_sources("entered by hand · wavelength: profile Si · distance: file header") == {}
    assert geometry_field_sources(".poni loaded: calib.poni") == {}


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

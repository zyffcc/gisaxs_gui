"""The distance a calibration fitted is shown with its 1σ in Analyze's Geometry step while the frame's geometry is
still the calibrated one, and a ``.poni`` Analyze writes for a tilted detector says that its Distance is pyFAI's,
not the distance D the window shows (invented values)."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

from src.gimap.features.analyze.application.geometry_files import write_poni_file
from src.gimap.features.analyze.presentation.bindings.workspace import calibrated_distance
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.poni import read_poni

GEOMETRY = DetectorGeometry(pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=1.2345678,
                            beam_center_x_px=210.5, beam_center_y_px=301.25, wavelength_angstrom=0.95,
                            rot1_rad=math.radians(-0.4), rot2_rad=math.radians(0.6))
CALIBRATION = {"status": "fitted", "distance_mm": 1234.5678, "distance_sigma_mm": 0.29, "wavelength_A": 0.95}


def _analysis(geometry, calibration=CALIBRATION):
    profile = SimpleNamespace(geometry=GEOMETRY, geometry_calibration=calibration)
    return SimpleNamespace(geometry=geometry, resolution=SimpleNamespace(profile=profile))


def test_the_calibrated_distance_carries_its_one_sigma_only_while_it_is_in_use():
    assert calibrated_distance(_analysis(GEOMETRY), GEOMETRY) == "1234.57 ± 0.29"
    moved = replace(GEOMETRY, beam_center_x_px=212.0)  # a centre moved by hand is not the calibration's
    assert calibrated_distance(_analysis(moved), moved) == "1234.6"
    other = replace(GEOMETRY, distance_m=1.5)  # nor another distance
    assert calibrated_distance(_analysis(other), other) == "1500.0"
    assert calibrated_distance(_analysis(GEOMETRY, None), GEOMETRY) == "1234.6"  # no calibration: as before
    unmeasured = dict(CALIBRATION, distance_sigma_mm=None)
    assert calibrated_distance(_analysis(GEOMETRY, unmeasured), GEOMETRY) == "1234.6"
    assert calibrated_distance(SimpleNamespace(geometry=GEOMETRY, resolution=None), GEOMETRY) == "1234.6"


def test_a_tilted_poni_from_analyze_says_which_distance_it_holds(tmp_path):
    written = write_poni_file(GEOMETRY, tmp_path / "tilted.poni", shape=(1043, 981))
    text = written.read_text(encoding="utf-8")
    assert "# Distance is pyFAI's: from the sample to the point of normal incidence on the detector " in text
    assert "GIMaP's distance D, along the direct beam, is 1234.57 mm" in text
    back = read_poni(text, frame_shape=(1043, 981)).geometry()
    assert math.isclose(back.distance_m, GEOMETRY.distance_m, rel_tol=1e-12)  # the comment changes no value
    flat = write_poni_file(replace(GEOMETRY, rot1_rad=0.0, rot2_rad=0.0), tmp_path / "flat.poni", shape=(1043, 981))
    assert "point of normal incidence" not in flat.read_text(encoding="utf-8")  # untilted, Distance is D

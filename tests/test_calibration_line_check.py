"""Where the lines of the standard land with the calibrated geometry (``domain/line_check``, Physics and Methods 3).

The calibration integrates its image with each candidate geometry and measures every line of the standard: measured
minus expected q, the error of q the geometry gives. The window shows the largest |Δq/q| beside the matched rings and
each line in the tooltip; the profile keeps the summary for the Methods text. The images are invented.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from src.gimap.features.calibration.domain import CalibrationCandidate, CalibrationResult, check_lines
from src.gimap.features.calibration.domain.instrument_profile import calibration_record, profile_from_calibration
from src.gimap.features.calibration.domain.line_check import BIN_WIDTH, line_bin, tilt_effect
from src.gimap.features.calibration.domain.standards import STANDARDS
from src.gimap.shared.geometry import InstrumentProfile

AGBH_Q = STANDARDS["agbh"].q_values_inv_angstrom[:7]
CHECK = {"lines_checked": 3, "mean_abs_dq": 5e-5, "max_abs_dq": 8e-5, "mean_relative": 2.6e-4, "max_relative": 7.5e-4,
         "bin_width": 0.0007, "lines": [{"q": AGBH_Q[0], "dq": -8.07e-5}, {"q": AGBH_Q[1], "dq": -1.7e-5},
                                        {"q": AGBH_Q[2], "dq": 6.5e-6}]}


def _rings(distance_mm: float, sigma_px: float, *, shape=(800, 800), pixel=172e-6, wavelength=1.0):
    rows, columns = np.indices(shape, dtype=float)
    radius = np.hypot(columns + 0.5 - 400.0, rows + 0.5 - 400.0) * pixel
    q = 4.0 * math.pi / wavelength * np.sin(0.5 * np.arctan2(radius, distance_mm * 1e-3))
    step = line_bin(AGBH_Q, distance_mm, pixel, wavelength)
    image = 50.0 + sum(4e3 * np.exp(-0.5 * ((q - line) / (sigma_px * step)) ** 2) for line in AGBH_Q)
    return np.random.default_rng(5).poisson(image).astype(float)


def test_a_calibrant_far_from_the_detector_is_checked_in_bins_of_one_pixel() -> None:
    """At 1.5 m a ring 0.7 px wide (1σ) is narrower than the 0.0015 Å⁻¹ bins kept for wide-angle standards: those bins
    cannot place it. The bin is then one pixel in q at the lowest line; a wide-angle standard keeps 0.0015 Å⁻¹."""
    assert line_bin((1.5115, 2.1376), 200.0, 172e-6, 1.0) == BIN_WIDTH
    step = line_bin(AGBH_Q, 1500.0, 172e-6, 1.0)
    assert step == pytest.approx(4 * math.pi * 0.5 * 172e-6 / 1.5, rel=0.01)
    image = _rings(1500.0, 0.7)
    common = dict(center_x_px=400.0, center_y_px=400.0, distance_mm=1500.0, pixel_size_x_m=172e-6,
                  pixel_size_y_m=172e-6, wavelength_angstrom=1.0, q_lines=AGBH_Q)
    check = check_lines(image, np.ones(image.shape, bool), **common)
    assert check["bin_width"] == pytest.approx(step) and check["lines_checked"] >= 3
    assert check["max_relative"] < 2e-4 and check["max_relative"] >= check["mean_relative"]
    assert check_lines(image, np.ones(image.shape, bool), bin_width=BIN_WIDTH, **common)["lines_checked"] == 0


def test_the_effect_of_a_tilt_on_q_grows_with_the_angle_and_is_none_without_one() -> None:
    """Tilted against untilted at the same direct-beam centre and distance: about r·τ/D at the far edge."""
    common = dict(center_x_px=100.0, center_y_px=500.0, distance_mm=1500.0, pixel_size_x_m=172e-6,
                  pixel_size_y_m=172e-6, wavelength_angstrom=1.0)
    assert tilt_effect((1000, 1000), rotations_deg=(0.0, 0.0, 30.0), **common) is None  # rot3 alone moves no ring
    small = tilt_effect((1000, 1000), rotations_deg=(0.5, 0.0, 0.0), q_from=0.1, **common)
    large = tilt_effect((1000, 1000), rotations_deg=(1.0, 0.0, 0.0), q_from=0.1, **common)
    edge = 900 * 172e-6 / 1.5  # r / D at the far column
    assert small == pytest.approx(math.radians(0.5) * edge, rel=0.25) and large == pytest.approx(2 * small, rel=0.05)
    assert tilt_effect((1000, 1000), rotations_deg=(0.5, 0.0, 0.0), q_from=10.0, **common) is None  # no pixel there


def _result(candidate) -> CalibrationResult:
    return CalibrationResult("/beamtime/AgBh_0001.cbf", 10, 20, "abc", 12.0, 12.398419843320026 / 12.0, "Pilatus 1M",
                             172e-6, 172e-6, candidate, [candidate], datetime.now(timezone.utc).isoformat())


def test_the_profile_keeps_the_calibration_in_numbers_and_the_candidate_record_stays_as_it_was() -> None:
    candidate = CalibrationCandidate("agbh", 123.5, 234.5, 1456.7, matched_ring_count=3, confidence="High",
                                     point_rms_px=0.14, distance_sigma_mm=0.39, center_x_sigma_px=0.05,
                                     center_y_sigma_px=0.08, uncertainty_method="ring jackknife", line_check=CHECK)
    result = _result(candidate)
    record = calibration_record(result)
    assert record["status"] == "fitted" and record["distance_sigma_mm"] == 0.39 and record["image"] == "AgBh_0001.cbf"
    lines = sorted(line["q"] for line in CHECK["lines"])  # and the q range they span: beyond it the check says nothing
    assert record["line_check"] == {"lines": 3, "mean_relative": 2.6e-4, "max_relative": 7.5e-4,
                                    "q_min_A^-1": lines[0], "q_max_A^-1": lines[-1]}
    assert record["wavelength_A"] == pytest.approx(12.398419843320026 / 12.0)
    assert "line_check" not in candidate.to_dict()  # a saved candidate reads as before
    profile = profile_from_calibration(result)
    again = InstrumentProfile.from_dict(profile.to_dict())
    assert again.geometry_calibration == profile.geometry_calibration == record
    assert "geometry_calibration" not in profile.updated(profile.geometry, source="typed").to_dict()  # not it now
    candidate.clear_fit_statistics()  # a manual edit
    candidate.warnings.append("Manually adjusted geometry")
    manual = calibration_record(_result(candidate))
    assert manual["distance_sigma_mm"] is None and manual["line_check"] is None and candidate.line_check is None


def test_the_window_shows_the_largest_offset_beside_the_matched_rings_and_each_line_in_its_tooltip(qt_application,
                                                                                                    tmp_path) -> None:
    from tests.test_release_tools_calibration import _context, _dispose, _show

    from src.gimap.features.calibration.presentation.dialog import GeometryCalibrationDialog

    candidate = CalibrationCandidate("agbh", 123.5, 234.5, 1456.7, matched_ring_count=3, rms_residual_px=1.25,
                                     confidence="High", line_check=CHECK)
    dialog = GeometryCalibrationDialog(app_context=_context())
    try:
        _show(dialog, _result(candidate))
        assert dialog.result_labels["Matched rings"].text() == "3 · |Δq/q| ≤ 0.075 %"
        tip = dialog.result_labels["Matched rings"].toolTip()
        assert "line 1 (q = 0.10763 Å⁻¹): -0.075 %" in tip and "line 3 (q = 0.32288 Å⁻¹): +0.002 %" in tip
        assert "largest 0.075 %" in tip
        candidate.tilt_refined, candidate.rot1_deg, candidate.rot2_deg, candidate.tilt_effect = True, -0.2, 0.6, 1.2e-3
        candidate.rot1_sigma_deg, candidate.rot2_sigma_deg = 0.15, 0.18
        candidate.uncertainty_method = "ring jackknife"
        _show(dialog, _result(candidate))
        assert dialog.result_labels["Detector rotation"].text() == "-0.20 ± 0.15°, 0.60 ± 0.18° · Δq/q ≤ 0.12 %"
        tilt_tip = dialog.result_labels["Detector rotation"].toolTip()
        assert "differs by up to 0.12 % from an untilted detector" in tilt_tip
        assert "rot1 lies 1.3σ from zero, rot2 3.3σ; an angle within 2σ of zero is consistent with no tilt." in tilt_tip
        candidate.rot1_deg = -0.31  # just beyond 2σ (as on the public frame): still said, in σ
        _show(dialog, _result(candidate))
        assert "rot1 lies 2.1σ from zero, rot2 3.3σ;" in dialog.result_labels["Detector rotation"].toolTip()
        candidate.rot1_sigma_deg = 0.0  # no 1σ to divide by: nothing said in σ
        _show(dialog, _result(candidate))
        assert "σ from zero" not in dialog.result_labels["Detector rotation"].toolTip()
        plain = CalibrationCandidate("agbh", 123.5, 234.5, 1456.7, matched_ring_count=3, rms_residual_px=1.25,
                                     confidence="High")  # read from a file: the count alone
        _show(dialog, _result(plain))
        assert dialog.result_labels["Matched rings"].text() == "3"
        assert dialog.result_labels["Matched rings"].toolTip() == ""
    finally:
        _dispose(dialog)

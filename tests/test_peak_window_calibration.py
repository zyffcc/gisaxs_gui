"""Fit Peaks in a Window says how far the calibration lets a peak position be trusted: the largest |Δq/q| of the
standard's lines with the geometry (its line check), with where that holds (the lines' q range, a full ring) — and
nothing when the frame's geometry is no longer the calibrated one. Invented geometry and peaks."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from src.gimap.features.analyze.application.peak_window import WindowCurve, WindowSetup, fit_peaks_in_window
from src.gimap.features.analyze.application.peak_window_table import table_comments
from src.gimap.features.analyze.application.peak_window_calibration import calibration_of
from src.gimap.features.analyze.domain.peak_window import NOT_SIGNIFICANT
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile

GEOMETRY = DetectorGeometry(pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=1.5, beam_center_x_px=180.0,
                            beam_center_y_px=264.0, wavelength_angstrom=1.0)
CHECK = {"lines": 5, "mean_relative": 0.00027, "max_relative": 0.00077, "q_min_A^-1": 0.1075, "q_max_A^-1": 0.5376}


def _analysis(geometry=GEOMETRY, check=CHECK):
    calibration = {"status": "fitted", "distance_mm": 1500.0, "wavelength_A": 1.0, "line_check": check}
    profile = InstrumentProfile(name="calibrated", geometry=GEOMETRY, geometry_calibration=calibration)
    return SimpleNamespace(geometry=geometry, resolution=SimpleNamespace(profile=profile))


def _curve(calibration, key="radial", **extra):
    q = np.linspace(0.05, 0.17, 600)
    clean = 2e4 * np.exp(-0.5 * ((q - 0.1075) / 0.0015) ** 2) + 500.0
    return WindowCurve(key, "Full ring", q, clean, np.sqrt(clean), "agbh.edf", calibration=calibration, **extra)


def test_the_calibration_line_check_bounds_every_q_and_says_where():
    found = calibration_of(_analysis())
    assert found == {"lines": 5, "max_relative": 0.00077, "q_min_A^-1": 0.1075, "q_max_A^-1": 0.5376,
                     "distance_mm": 1500.0}
    result = fit_peaks_in_window(_curve(found), WindowSetup((0.092, 0.122), (0.1075,), curve="radial"))
    lines = table_comments(result)
    said = ("calibration: this geometry places the 5 lines of its standard (q = 0.107–0.538 Å⁻¹) within 0.077 % of "
            "their q, so no q or d here is known better than that, and another peak shape, fit window or sample "
            "position adds to it; a shift between frames with this geometry is not limited by it")
    assert said in lines and not any("beyond the standard" in line or "not a full ring" in line for line in lines)
    # |Δq/q| ≤ ΔD/D: 1 mm at 1500 mm is 0.067 %, often more than the line check
    assert ("a sample 1 mm nearer to or farther from the detector than the standard was moves every q and d by up to "
            "0.067 % (distance 1500 mm)") in lines
    assert result.record()["calibration_line_check"]["max_relative"] == 0.00077
    # a half ring of a grazing-incidence frame: the beam centre's error does not cancel there
    arc = fit_peaks_in_window(_curve(found, grazing=True), WindowSetup((0.092, 0.122), (0.1075,), curve="radial"))
    assert any(line.startswith("this curve is not a full ring") for line in table_comments(arc))
    # a peak beyond the standard's highest line
    beyond = fit_peaks_in_window(_curve(dict(found, **{"q_max_A^-1": 0.09})),
                                 WindowSetup((0.092, 0.122), (0.1075,), curve="radial"))
    assert "peaks above 0.09 Å⁻¹ lie beyond the standard's lines, where the calibration's error can be larger" in \
        table_comments(beyond)


def test_no_calibration_line_when_the_geometry_was_changed_or_has_no_check():
    moved = replace(GEOMETRY, beam_center_x_px=181.0)  # a centre moved by hand after the calibration
    assert calibration_of(_analysis(geometry=moved)) == {}
    assert calibration_of(_analysis(check=None)) == {}
    plain = {"lines": 5, "mean_relative": 0.00027, "max_relative": 0.00077}  # saved before the q range was kept
    found = calibration_of(_analysis(check=plain))
    result = fit_peaks_in_window(_curve(found), WindowSetup((0.092, 0.122), (0.1075,), curve="radial"))
    assert ("calibration: this geometry places the 5 lines of its standard within 0.077 % of their q, so no q or d "
            "here is known better than that, and another peak shape, fit window or sample position adds to it; a "
            "shift between frames with this geometry is not limited by it"
            ) in table_comments(result)
    none = fit_peaks_in_window(_curve({}), WindowSetup((0.092, 0.122), (0.1075,), curve="radial"))
    assert not any(line.startswith("calibration:") for line in table_comments(none))
    assert "calibration_line_check" not in none.record()


def test_beyond_the_lines_counts_significant_peaks_by_their_size_on_a_signed_axis() -> None:
    from src.gimap.features.analyze.application.peak_window_calibration import BEYOND_LINES, calibration_lines

    check = {"lines": 5, "max_relative": 0.00077, "q_min_A^-1": 0.1075, "q_max_A^-1": 0.5376}
    assert (BEYOND_LINES, {"high": "0.538"}) in calibration_lines(check, [-1.2, 0.3], True)  # q∥ < 0 on a box cut
    assert all(template != BEYOND_LINES for template, _ in calibration_lines(check, [0.3, float("nan")], True))
    found = calibration_of(_analysis())
    result = fit_peaks_in_window(_curve(found), WindowSetup((0.092, 0.122), (0.1075,), curve="radial"))
    faint = replace(result, rows=[replace(row, q=0.9, note=NOT_SIGNIFICANT) for row in result.rows])
    assert not any("beyond the standard" in line for line in table_comments(faint))

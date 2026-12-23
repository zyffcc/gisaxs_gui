"""An automatic horizontal band below the film's critical angle keeps its exit angle and rows in the Cuts editor.

With refraction every row below α_c has the same q′_z = K_i, so a band there cannot be found again from its q′_z:
its position in degrees and pixels comes from its own rows.
"""

from __future__ import annotations

import math

import numpy as np

from src.gimap.features.analyze.application import gisaxs_cut_tools as tools
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry

GEOMETRY = DetectorGeometry(172e-6, 172e-6, 3.0, 300.0, 900.0, 1.0332, incidence_deg=0.2)


def _row_of_exit(geometry, alpha_f_deg):
    """The detector row whose exit angle is ``alpha_f_deg`` (untilted detector, beam-centre column)."""
    angle = math.radians(geometry.incidence_deg + alpha_f_deg)
    return geometry.beam_center_y_px - geometry.distance_m * math.tan(angle) / geometry.pixel_size_y_m


def test_band_below_the_critical_angle_keeps_exit_angle_and_rows():
    refracted = GEOMETRY.with_critical_angle(0.12)
    top, bottom = _row_of_exit(GEOMETRY, 0.11), _row_of_exit(GEOMETRY, 0.08)  # a band wholly below α_c
    q_range = tools.band_range_to_unit(refracted, tools.UNIT_Q, "qz", (top, bottom))
    assert abs(q_range[1] - q_range[0]) < 1e-9  # one q′_z (K_i) for the whole band
    from_q = tools.range_to_unit(refracted, tools.UNIT_ANGLE, "qz", q_range)
    assert not np.all(np.isfinite(from_q))  # which no exit angle inverts

    angles = tools.band_range_to_unit(refracted, tools.UNIT_ANGLE, "qz", (top, bottom))
    assert np.allclose(angles, (0.08, 0.11), atol=2e-3)
    assert tools.band_range_to_unit(refracted, tools.UNIT_PIXEL, "qz", (top, bottom)) == tuple(sorted((top, bottom)))
    text = tools.range_text(tools.UNIT_ANGLE, "qz", *angles)
    assert "nan" not in text and "0.095" in text


def test_band_without_refraction_reads_as_before():
    top, bottom = _row_of_exit(GEOMETRY, 0.11), _row_of_exit(GEOMETRY, 0.08)
    q_range = tools.band_range_to_unit(GEOMETRY, tools.UNIT_Q, "qz", (top, bottom))
    for unit in (tools.UNIT_ANGLE, tools.UNIT_PIXEL):
        assert np.allclose(tools.band_range_to_unit(GEOMETRY, unit, "qz", (top, bottom)),
                           tools.range_to_unit(GEOMETRY, unit, "qz", q_range), atol=1e-6)

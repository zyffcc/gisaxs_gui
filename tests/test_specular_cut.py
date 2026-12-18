"""The specular reflection inside the horizontal GISAXS cut: found where the reflected beam lies in the cut's rows,
is not masked and stands out of I(qy); not found beside the cut, under a mask or when nothing stands out. Frames are
synthetic."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.domain.gisaxs import horizontal_cut
from src.gimap.features.analyze.domain.specular_cut import SPECULAR_IN_CUT, specular_in_cut, specular_point
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry

SHAPE = (300, 300)
GEOMETRY = DetectorGeometry(172e-6, 172e-6, 3.0, 150.5, 250.5, 1.0, 0.3)
"""The reflected beam 2αi above the direct beam: row 250.5 − 3 m · tan 0.6° / 172 µm ≈ 67.9."""


def _frame(spot: float = 1e5, sigma: float = 2.0) -> np.ndarray:
    rows, columns = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    x, y = specular_point(GEOMETRY)
    background = 50.0 + 200.0 / (1.0 + ((columns + 0.5 - 150.5) / 40.0) ** 2)  # diffuse scattering, broad in qy
    peak = spot * np.exp(-((columns + 0.5 - x) ** 2 + (rows + 0.5 - y) ** 2) / (2.0 * sigma ** 2))
    return (background + peak).astype(np.float32)


def _found(frame, valid, row: float):
    cut = horizontal_cut(frame, valid, GEOMETRY, center_row=row, half_height_px=2.5, counts=False)
    return specular_in_cut(frame, valid, GEOMETRY, cut.region["rows"], cut)


def test_the_reflected_beam_lies_at_alpha_f_equal_to_alpha_i() -> None:
    x, y = specular_point(GEOMETRY)
    assert x == pytest.approx(150.5, abs=1e-6)
    assert y == pytest.approx(250.5 - 3.0 * math.tan(math.radians(0.6)) / 172e-6, abs=1e-3)
    assert specular_point(DetectorGeometry(172e-6, 172e-6, 3.0, 150.5, 250.5, 1.0, 0.0)) is None


def test_a_cut_through_the_unmasked_spot_says_so_with_the_spot_size() -> None:
    frame, valid = _frame(), np.ones(SHAPE, dtype=bool)
    x, y = specular_point(GEOMETRY)
    found = _found(frame, valid, y)
    assert found is not None and found.ratio > 100
    assert found.alpha_i_deg == pytest.approx(0.3)
    assert 3.0 <= found.half_width_px <= 8.0 and 3.0 <= found.half_height_px <= 8.0
    assert abs(found.x_px - x) < 1e-6 and abs(found.y_px - y) < 1e-6
    assert SPECULAR_IN_CUT.format(**found.message()[1]).startswith(
        "The horizontal cut crosses the specular reflection (αf = αi = 0.3°)")
    # A band whose edge lies two rows from the spot still holds its tail.
    assert _found(frame, valid, y + 4.0) is not None


def test_no_note_beside_the_cut_under_a_mask_or_without_a_spot() -> None:
    frame, valid = _frame(), np.ones(SHAPE, dtype=bool)
    x, y = specular_point(GEOMETRY)
    assert _found(frame, valid, y + 30.0) is None  # the cut lies higher in αf
    masked = valid.copy()
    masked[int(y) - 6:int(y) + 7, int(x) - 6:int(x) + 7] = False  # a beamstop over the spot
    assert _found(frame, masked, y) is None
    assert _found(_frame(spot=0.0), valid, y) is None  # only the diffuse scattering at qy = 0


def test_half_a_spot_beside_a_beamstop_is_still_said() -> None:
    frame, valid = _frame(), np.ones(SHAPE, dtype=bool)
    x, y = specular_point(GEOMETRY)
    half = valid.copy()
    half[:, :int(x)] = False  # a beamstop arm over the left half
    found = _found(frame, half, y)
    assert found is not None
    assert found.half_width_px <= 8.0  # (measured on the unmasked side: the arm is not walked across)
    rod = valid.copy()
    rod[:int(y) - 1, int(x)] = False  # a rod beam stop down the spot's column, above it
    rod[int(y) - 1, int(x)] = False
    found = _found(frame, rod, y)
    assert found is not None and found.half_height_px <= 8.0


def test_a_steep_diffuse_cut_or_one_at_zero_beside_is_no_reflection() -> None:
    """Diffuse scattering that falls as (1 + (qy/q0)²)⁻² with q0 eight pixels' worth drops some fifty-fold from qy = 0 to
    the side bands, with no spot: the slope of the side bands, carried in, bounds it. A cut whose side bands are at or
    below zero (a background taken off) says nothing either."""
    rows, columns = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    x, y = specular_point(GEOMETRY)
    steep = (1e5 / (1.0 + ((columns + 0.5 - x) / 8.0) ** 2) ** 2).astype(np.float32)
    valid = np.ones(SHAPE, dtype=bool)
    assert _found(steep, valid, y) is None
    flat = np.zeros(SHAPE, dtype=np.float32)
    flat[:, int(x) - 2:int(x) + 3] = 3.0  # a little left at qy = 0, nothing beside it
    assert _found(flat, valid, y) is None
    hot = _frame(spot=0.0)
    hot[int(y), int(x)] = 1e6  # one hot pixel is no spot
    assert _found(hot, valid, y) is None


def test_a_map_names_the_frames_whose_cut_holds_the_reflection() -> None:
    from types import SimpleNamespace

    from src.gimap.app.presentation.i18n.zh_series_map import SERIES_MAP_ZH
    from src.gimap.features.analyze.application.series_drift import SPECULAR, SPECULAR_ONE, specular_rows

    facts = [SimpleNamespace(number=n, specular=(0.18 + 0.01 * (n - 12), 210.0) if 12 <= n <= 14 else None)
             for n in range(1, 21)]
    found = specular_rows(SimpleNamespace(curve="horizontal", facts=facts))
    assert found.frames == (12, 13, 14)
    template, values = found.notice()
    assert template.format(**values).startswith(
        "The specular reflection lies in the horizontal cut in 3 frames (12–14, αi 0.18–0.2°)")
    assert found.line() == ("in the horizontal cut in frames 12–14 (alpha_i 0.18-0.2 deg): the peak at qy = 0 there "
                            "includes the reflected beam")
    assert specular_rows(SimpleNamespace(curve="vertical", facts=facts)) is None
    assert SPECULAR in SERIES_MAP_ZH
    one = specular_rows(SimpleNamespace(curve="horizontal", facts=[
        SimpleNamespace(number=n, specular=(0.2, 210.0) if n == 4 else None) for n in range(1, 9)]))
    template, values = one.notice()
    assert template == SPECULAR_ONE and SPECULAR_ONE in SERIES_MAP_ZH
    assert template.format(**values).startswith("The specular reflection lies in the horizontal cut in frame 4 (αi 0.2°)")
    assert one.line().startswith("in the horizontal cut in frame 4 (alpha_i 0.2 deg)")
    assert one.record() == {"frames": [4], "alpha_i_deg_range": [0.2, 0.2]}


def test_an_odd_frame_whose_cut_holds_the_reflection_says_so() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.presentation.bindings.series_stages import SeriesStagesMixin

    odd = SimpleNamespace(row=2, narrow=False, q=0.0, z=9.0, dim=None)
    stages = SimpleNamespace(stage_representatives=lambda: [0], ranges=lambda: [(0, 4)], stage_changes=lambda: [],
                             half_row=None, count=1, ninety_row=None, q=np.linspace(-0.05, 0.05, 50), odd=[odd])
    facts = [SimpleNamespace(specular=(0.2, 210.0) if row == 2 else None) for row in range(5)]
    series = SimpleNamespace(x_label="qy (Å⁻¹)", labels=[f"frame {n}" for n in range(1, 6)], facts=facts,
                             curve="horizontal")
    text = SeriesStagesMixin._stages_text(None, series, stages)
    assert "; the specular reflection lies in this frame's cut (αi = 0.2°)" in text
    # A map of the vertical cut: the reflected beam is not in it.
    series.curve, series.x_label = "vertical", "qz (Å⁻¹)"
    assert "specular" not in SeriesStagesMixin._stages_text(None, series, stages)


@pytest.mark.skipif(not (Path(__file__).parent / "data/external/gisaxs_galaxi/galaxi_data.tif").is_file(),
                    reason="public GALAXI frame not present")
def test_a_cut_through_the_public_frames_reflection_is_said_and_masked() -> None:
    from tests.test_analyze_workspace import _context, _done, _page

    page = _page(_context())
    try:
        page.show()
        page.add_paths([str(Path(__file__).parent / "data/external/gisaxs_galaxi/galaxi_data.tif")])
        _done(page)
        page._use_incidence(0.463)
        _done(page)
        _done(page)
        assert page.cuts_specular_label.isHidden()  # (the Yoneda cut lies below the reflection)
        page._horizontal_band_moved(554.5, 559.5)  # a band through it
        _done(page)
        _done(page)
        found = page.view_model.state.analysis.reduction.markers["specular_in_cut"]
        assert found["alpha_i_deg"] == pytest.approx(0.463) and found["peak_over_side"] > 100
        assert not page.cuts_specular_label.isHidden()
        assert page.cuts_specular_label.text().endswith('<a href="mask">Mask it</a>')
        assert page.status_text().startswith("The horizontal cut crosses the specular reflection (αf = αi = 0.463°)")
        page._mask_specular()
        _done(page)
        _done(page)
        shape = page.view_model.state.corrections.mask_shapes[-1]
        assert shape.kind == "ellipse"
        (left, top), (right, bottom) = shape.points
        assert left < found["x_px"] < right and top < found["y_px"] < bottom
        assert page.view_model.state.analysis.reduction.markers["specular_in_cut"] is None
        assert page.cuts_specular_label.isHidden()
        from src.gimap.app.presentation.components.toast import visible_toasts

        assert any(toast.text().startswith("The specular reflection is masked: an ellipse of")
                   for toast in visible_toasts(page.window()))
    finally:
        page.dispose()
        page.close()


def test_the_specular_texts_have_chinese() -> None:
    from src.gimap.app.presentation.i18n.zh_analyze_runtime import ANALYZE_RUNTIME_ZH
    from src.gimap.features.analyze.presentation.bindings import series_stages, specular_cut, workspace

    for text in (SPECULAR_IN_CUT, specular_cut.MASK_LINE, specular_cut.MASK_TIP, specular_cut.MASKED,
                 workspace.SPECULAR_STEP, series_stages.ODD_SPECULAR):
        assert text in ANALYZE_RUNTIME_ZH, text

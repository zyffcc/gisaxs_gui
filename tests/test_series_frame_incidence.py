"""αi measured in each frame of a grazing-incidence series (Physics and Methods 11.17).

αi is entered once for a series. A frame taken at another angle (an alignment frame left in the folder, a stage that
slipped) is converted with the wrong αi. Each row of a map keeps αi measured in its frame from the specular spot and
the shadow edge, never applied; the line after Build Map names the frames that differ and says what to do, and the
exports record the estimates.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from src.gimap.app.presentation.i18n import ZH, apply_language
from src.gimap.features.analyze.application.series_frame_incidence import (
    FRAME_OFF, FRAMES_OFF, SERIES_OFF, frame_estimate, incidence_offsets,
)
from src.gimap.features.analyze.application.series_map import (
    RowLabel, build_series_map, row_facts, series_header, series_record,
)
from src.gimap.features.analyze.domain.series_map import RowFacts
from src.gimap.shared.detector_io import forget_layout


@pytest.fixture(autouse=True)
def _english():
    forget_layout()
    apply_language("en")
    yield
    apply_language("en")
    forget_layout()


def _series(estimates, nominal=0.4):
    return SimpleNamespace(facts=tuple(RowFacts(number=index + 1, incidence_deg=nominal, incidence_estimate=estimate)
                                       for index, estimate in enumerate(estimates)))


def test_one_frame_at_another_angle_is_named_with_what_to_do() -> None:
    offsets = incidence_offsets(_series([None, (0.401, 0.004, "horizon"), None, (0.5004, 0.0065, "specular"),
                                         (0.399, 0.005, "horizon")]))
    template, values = offsets.notice()
    assert template == FRAME_OFF and offsets.measured == 3 and not offsets.whole
    assert template.format(**values) == (
        "Frame 4 gives αi = 0.5004 ± 0.0065° (from the specular spot), not the 0.4° set in Geometry: if the logbook "
        "agrees, leave it out of the map (Remove frame; Choose Frames… for a file of several frames) and analyse it on "
        "its own at that αi")
    assert offsets.line() == ("frame 4 0.5004 +- 0.0065 deg (the specular spot); entered 0.4 deg; 3 frames measured; "
                              "not applied")
    assert offsets.record()["frames"] == [{"frame": 4, "deg": 0.5004, "error_deg": 0.0065, "from": "specular"}]
    two = incidence_offsets(_series([(0.40, 0.004, "horizon"), (0.48, 0.005, "specular"), (0.40, 0.004, "horizon"),
                                     (0.40, 0.004, "horizon"), (0.52, 0.005, "horizon")]))
    template, values = two.notice()
    assert template == FRAMES_OFF and template.format(**values).startswith(
        "Frames 2, 5 give αi = 0.48–0.52° (from the specular spot and the shadow edge), not the 0.4° set in Geometry")


def test_a_series_all_at_another_angle_asks_for_the_angle_once() -> None:
    offsets = incidence_offsets(_series([(0.501, 0.004, "specular"), (0.499, 0.006, "horizon"),
                                         (0.503, 0.004, "specular"), (0.62, 0.004, "specular")]))
    template, values = offsets.notice()
    assert template == SERIES_OFF and offsets.whole and offsets.median == pytest.approx(0.502)
    assert template.format(**values) == (
        "The frames give αi = 0.50° (median of 4 frames, from the specular spot and the shadow edge), not the 0.4° "
        "set in Geometry: if the logbook agrees, enter 0.50° there and build the map again")
    assert offsets.record()["series_differs"] and offsets.record()["applied"] is False


def test_jitter_errors_and_maps_of_several_angles_say_nothing() -> None:
    # A goniometer's jitter below 0.03°, also when the spot's error is far smaller …
    assert incidence_offsets(_series([(0.40, 0.002, "specular"), (0.42, 0.002, "specular"),
                                      (0.39, 0.002, "specular")])) is None
    # … a difference within five of its errors (a faint shadow edge) …
    assert incidence_offsets(_series([(0.40, 0.004, "horizon"), (0.45, 0.015, "horizon"),
                                      (0.40, 0.004, "horizon")])) is None
    # … no frame measured, and rows at several angles (an αi scan), which differ by design.
    assert incidence_offsets(_series([None, None, None])) is None
    facts = (RowFacts(number=1, incidence_deg=0.2, incidence_estimate=(0.2, 0.004, "specular")),
             RowFacts(number=2, incidence_deg=0.4, incidence_estimate=(0.5, 0.004, "specular")))
    assert incidence_offsets(SimpleNamespace(facts=facts)) is None


def _analysis(data, valid, g, *, entered=0.4, header=None, kind="gisaxs", applied=None, lorentz=False):
    return SimpleNamespace(kind=kind, resolution=SimpleNamespace(profile=None), geometry=g, data=data, valid=valid,
                           request=SimpleNamespace(incidence_deg=entered),
                           metadata={} if header is None else {"incidence_deg": header},
                           incidence_measurement=None if applied is None else {"applied_deg": applied},
                           corrections=SimpleNamespace(lorentz=lorentz, mirror_fill=False, film_thickness_nm=None,
                                                       attenuation_length_um=None))


def test_a_frame_is_measured_only_when_its_angle_was_entered() -> None:
    from tests.test_frame_incidence_measurement import _frame

    data, valid, g = _frame(horizon=.52, spot=.52, orientation=3)
    g = g.with_sample_roll(2.2)
    deg, error, feature = frame_estimate(_analysis(data, valid, g))
    assert abs(deg - .52) <= error and feature in ("specular", "horizon")
    assert frame_estimate(_analysis(data, valid, g, entered=None, header=0.52)) is None  # (the frame's own angle)
    assert frame_estimate(_analysis(data, valid, g, applied=0.52)) is None  # (already measured in this frame)
    assert frame_estimate(_analysis(data, valid, g, kind="giwaxs", lorentz=True)) is None  # (pixels changed)
    assert frame_estimate(_analysis(data, valid, g, kind="saxs")) is None


def test_a_diffuse_band_across_the_axis_is_no_specular_spot() -> None:
    """A Yoneda band brightest at qy = 0 crosses the specular axis as a peak; the side strips rise with it, so it is
    not taken for the reflected beam (a specular beam stop often hides the real one)."""
    from src.gimap.features.analyze.domain.frame_incidence import measure_incidence
    from tests.test_series_cut import BANDS, GISAXS_GEOMETRY, _gisaxs_frame

    for index, band in enumerate(BANDS):
        frame = _gisaxs_frame(band, seed=index).astype(float)
        result = measure_incidence(frame, GISAXS_GEOMETRY, valid=np.ones(frame.shape, bool), technique="gisaxs",
                                   critical_angle_deg=0.)
        assert result.specular is None
    spotted = _gisaxs_frame(204, seed=9).astype(float) + _spot(0.5)
    found = measure_incidence(spotted, GISAXS_GEOMETRY, valid=np.ones(spotted.shape, bool), technique="gisaxs",
                              critical_angle_deg=0.).specular
    assert abs(found.deg - 0.5) <= max(found.error_deg, 0.01)
    from tests.test_frame_incidence_measurement import _frame

    data, valid, g = _frame(spot=.3, band=(.3, .3), roll=0.)  # a reflected beam on the band itself (αi = αc) …
    on_band = measure_incidence(data, g, valid=valid, technique="gisaxs", critical_angle_deg=0.).specular
    assert abs(on_band.deg - .3) <= on_band.error_deg
    data, valid, g = _frame(band=(.3, .3), roll=0.)  # … and the band alone, uniform across the detector
    assert measure_incidence(data, g, valid=valid, technique="gisaxs", critical_angle_deg=0.).specular is None


def _spot(alpha_deg: float, counts: float = 3000.0) -> np.ndarray:
    """The reflected beam of the synthetic GISAXS frames (``tests.test_series_cut``), 2αi above the direct beam."""
    from tests.test_series_cut import GISAXS_GEOMETRY as g, GISAXS_SHAPE

    row = g.beam_center_y_px - math.tan(math.radians(2 * alpha_deg)) * g.distance_m / g.pixel_size_y_m
    rows, columns = np.indices(GISAXS_SHAPE)
    return counts * np.exp(-0.5 * (((rows + 0.5 - row) / 1.2) ** 2 + ((columns + 0.5 - g.beam_center_x_px) / 1.2) ** 2))


def test_the_rows_keep_their_estimate_and_the_exports_record_it(tmp_path: Path) -> None:
    from src.gimap.features.analyze.presentation.bindings.project import _row_from, _row_record

    rows = []
    for index, estimate in enumerate([(0.401, 0.004, "horizon"), (0.5004, 0.0065, "specular")]):
        label = RowLabel(f"film_{index:02d}.tif", source=f"film_{index:02d}.tif", incidence_deg=0.4,
                         incidence_estimate=estimate)
        rows.append((np.linspace(0.01, 0.1, 5), np.ones(5), "qy (Å⁻¹)", label, (tmp_path / f"film_{index:02d}.tif", 0)))
    restored = _row_from(json.loads(json.dumps(_row_record(rows[1], False))))  # (a project opened again)
    assert row_facts([restored])[0].incidence_estimate == (0.5004, 0.0065, "specular")
    series = build_series_map(rows, "horizontal")
    assert series_record(series)["rows"][1]["incidence_measured"] == {"deg": 0.5004, "error_deg": 0.0065,
                                                                      "from": "specular"}
    assert series_record(series)["incidence_measured_in_frames"]["frames"][0]["frame"] == 2
    assert any(line.startswith("incidence measured in the frames: frame 2 0.5004 +- 0.0065 deg")
               for line in series_header(series))


def test_build_map_names_the_frame_taken_at_another_angle(tmp_path: Path) -> None:
    from tests.test_assistant_calibration import save_tiff
    from tests.test_series_cut import BANDS, _build, _close, _context, _done, _gisaxs_frame, _gisaxs_profiles, _page

    paths = [save_tiff(tmp_path / f"film_{index:02d}.tif",
                       (_gisaxs_frame(band, seed=index) + (_spot(0.5) if index == 3 else 0)).astype(np.float32))
             for index, band in enumerate(BANDS)]
    page = _page(_context(_gisaxs_profiles()))
    try:
        page.set_mode_choice("gisaxs")
        page.add_paths([str(path) for path in paths])
        _done(page)
        _build(page, 5)
        said = re.search(r"Frame 4 gives αi = ([0-9.]+) ± ([0-9.]+)° \(from the specular spot\), not the 0.4° set in Geometry",
                         page.status_text())
        assert said and abs(float(said[1]) - 0.5) <= 2 * float(said[2]) and page.status_level() == "warning"
        assert [fact.incidence_estimate is not None for fact in page._series_map.facts] == [False] * 3 + [True, False]
        apply_language("zh")
        page.refresh_language()
        assert f"第 4 帧测得 αi = {said[1]} ± {said[2]}°（来自镜面反射斑），不是“几何”中设的 0.4°" in page.status_text()
    finally:
        apply_language("en")
        _close(page)


def test_a_batch_export_with_its_live_map_says_it_too(tmp_path: Path) -> None:
    from src.gimap.features.analyze.application import BatchChoices
    from tests.test_assistant_calibration import save_tiff
    from tests.test_series_cut import BANDS, _close, _context, _done, _gisaxs_frame, _gisaxs_profiles, _page
    from tests.test_series_map import _wait

    paths = [save_tiff(tmp_path / f"film_{index:02d}.tif",
                       (_gisaxs_frame(band, seed=index) + (_spot(0.5) if index == 1 else 0)).astype(np.float32))
             for index, band in enumerate(BANDS)]
    page = _page(_context(_gisaxs_profiles()))
    try:
        page.set_mode_choice("gisaxs")
        page.add_paths([str(path) for path in paths])
        _done(page)
        page.run_batch(tmp_path / "out", BatchChoices(tables=True, speed="gentle"), stem="film")
        _wait(page, lambda: not page.batch_running() and page._series_map is not None)
        _done(page)
        assert "Exported 5/5" in page.status_text() and "Frame 2 gives αi = " in page.status_text()
        assert page.status_level() == "warning"
    finally:
        _close(page)


def test_the_texts_have_their_chinese() -> None:
    for text in (FRAME_OFF, FRAMES_OFF, SERIES_OFF, "the specular spot", "the shadow edge",
                 "the specular spot and the shadow edge"):
        assert ZH.get(text) and ZH[text] != text


def test_frames_that_slipped_together_are_named_though_each_alone_is_within_its_bound() -> None:
    from src.gimap.features.analyze.application.series_frame_incidence import FRAMES_OFF_ONE

    slipped = [(0.3499, 0.0063, "specular")] * 8 + [(0.3795, 0.0062, "specular")] * 4  # 0.0295° < max(5σ, 0.03°)
    offsets = incidence_offsets(_series(slipped, nominal=0.35))
    template, values = offsets.notice()
    assert template == FRAMES_OFF_ONE and [frame for frame, *_rest in offsets.frames] == [9, 10, 11, 12]
    assert template.format(**values).startswith(
        "Frames 9–12 give αi = 0.3795 ± 0.0031° together (from the specular spot), not the 0.35° set in Geometry")
    # jitter, one frame up and the next down, and two frames alone make no run
    jitter = [(0.35 + offset, 0.004, "specular") for offset in (0.01, -0.012, 0.011, -0.009, 0.012, -0.01)]
    assert incidence_offsets(_series(jitter, nominal=0.35)) is None
    assert incidence_offsets(_series([(0.35, 0.006, "specular")] * 6 + [(0.375, 0.006, "specular")] * 2,
                                     nominal=0.35)) is None


def test_a_whole_series_off_a_little_a_slow_wander_and_frames_far_apart_make_no_run() -> None:
    from src.gimap.features.analyze.application.series_frame_incidence import _runs

    # every frame 0.02° off (each 3.3σ): the median judges the series, below 0.03° nothing is said
    assert incidence_offsets(_series([(0.37, 0.006, "specular")] * 10, nominal=0.35)) is None
    # three frames 0.016° up (each 2.7σ) in a series wandering around 0.355°: the run's mean is below 0.02°
    wander = [(0.355, 0.006, "specular")] * 6 + [(0.366, 0.006, "specular")] * 3 + [(0.355, 0.006, "specular")] * 6
    assert incidence_offsets(_series(wander, nominal=0.35)) is None
    # frames 10, 20 and 30 off with no estimate between them are not a run of consecutive frames
    far = [(SimpleNamespace(number=number), (0.38 if number in (10, 20, 30) else 0.35, 0.006))
           for number in (1, 2, 3, 10, 20, 30, 31, 32)]
    assert _runs(far, 0.35) == []
    near = [(SimpleNamespace(number=number), (0.38 if number in (10, 12, 13) else 0.35, 0.006))
            for number in (1, 2, 3, 10, 12, 13, 20, 21)]
    assert [fact.number for fact, _estimate in _runs(near, 0.35)] == [10, 12, 13]

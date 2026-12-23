"""A frame whose file name names a calibration standard, fitted as powder rings: its rings check the geometry in use.
The rings sit on the standard's lines with the geometry made on the image; a geometry from another set-up (here a
distance 3 % short) is a point to check that names the distance the rings ask for, and the ordered structure the
Results tab shows points there."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from src.gimap.features.assistant.application import PipelineOptions
from src.gimap.features.assistant.application.calibrant_check import common_offset, matching_distance
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.poni import format_poni

SHAPE, CENTRE, DISTANCE_M, WAVELENGTH_A, PIXEL_M = (800, 800), (400.3, 380.7), 1.0, 1.0, 172e-6
AGBH_D = 58.38


def _q(distance=DISTANCE_M):
    rows, columns = np.indices(SHAPE)
    radius = np.hypot(columns + 0.5 - CENTRE[0], rows + 0.5 - CENTRE[1]) * PIXEL_M
    return 4 * math.pi * np.sin(np.arctan(radius / distance) / 2) / WAVELENGTH_A


def _frame(tmp_path, distance_m: float):
    q = _q()
    expected = 20.0 + 5.0 / (1.0 + (q / 0.03) ** 2)
    for order, height in zip((1, 2, 3, 4), (900, 500, 300, 200)):
        expected += height * np.exp(-4 * math.log(2) * ((q - 2 * math.pi * order / AGBH_D) / 0.002) ** 2)
    path = tmp_path / "agbh_0001.tif"
    Image.fromarray(np.random.default_rng(3).poisson(expected).astype(np.int32)).save(path)
    poni = tmp_path / "setup.poni"
    poni.write_text(format_poni(DetectorGeometry(PIXEL_M, PIXEL_M, distance_m, *CENTRE, WAVELENGTH_A), shape=SHAPE),
                    encoding="utf-8")
    return path, poni


def test_the_common_offset_pairs_rings_with_lines_at_one_factor() -> None:
    lines = [0.1 * order for order in range(1, 11)]
    rings = [0.1 * order * 1.03 for order in (1, 2, 3, 5)] + [0.4567]  # one stray peak
    pairs = common_offset(rings, lines)
    assert [line for _q, line in pairs] == pytest.approx([0.1, 0.2, 0.3, 0.5])
    assert matching_distance(1000.0, None, pairs) == pytest.approx(1030.0)
    assert common_offset([0.25, 0.71], lines) == [] or len(common_offset([0.25, 0.71], lines)) < 3


@pytest.mark.parametrize("distance_m, ok", [(DISTANCE_M, True), (0.97 * DISTANCE_M, False)])
def test_a_standards_rings_check_the_geometry_in_use(tmp_path, monkeypatch, qt_application, distance_m, ok) -> None:
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.features.assistant.presentation.guided_glance import powder_rows

    monkeypatch.setenv("GIMAP_HOME", str(tmp_path / "home"))
    frame, poni = _frame(tmp_path, distance_m)
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        report = session.run_pipeline(PipelineOptions(calibration=str(poni)))
    finally:
        session.close()
    assert report["procedure"] == "transmission" and report["powder"]
    check = report["powder"]["calibrant"]
    assert check["standard"] == "Silver behenate (AgBH)" and check["count"] >= 3 and check["ok"] is ok
    decisions = {item["what"]: item["decision"] for item in report["decisions"]}
    attention = [item for item in report["needs_attention"] if item["item"] == "calibrant check"]
    row = next(row for row in powder_rows(report) if row.name == "Calibration standard")
    if ok:
        assert abs(check["offset"]) < 0.002 and not attention
        assert decisions["calibrant check"].startswith(
            f"{check['count']} fitted rings of Silver behenate (AgBH) within ")
        assert row.mark == "ok"
        assert row.value.startswith(f"Silver behenate (AgBH) (named in the file name): {check['count']} rings on")
    else:
        assert check["offset"] == pytest.approx(0.03, abs=0.004) and "calibrant check" not in decisions
        assert check["matching_distance_mm"] == pytest.approx(1000.0, rel=0.004)
        (item,) = attention
        assert item["option"] == "calibration" and "the geometry was not made on this image" in item["why"]
        assert "970.0 mm, would be about " in item["why"] and "Calibrate" in item["hint"]
        assert row.mark == "check"
        assert row.value.endswith(" % from its lines with this geometry; the Results step asks for a calibration made "
                                  "on this image")


def _peaks_row(calibrant_ok, flags, caveat=None):
    from src.gimap.features.assistant.presentation.guided_glance import powder_rows

    peaks = [{"q": 0.1 * (index + 1), "flags": list(flag)} for index, flag in enumerate(flags)]
    if caveat:
        peaks[0]["caveat"] = caveat
    report = {"procedure": "transmission", "peaks": peaks,
              "powder": {"calibrant": {"standard": "Silver behenate (AgBH)", "count": 5, "offset": -2.6e-4,
                                       "ok": calibrant_ok}}}
    from src.gimap.app.presentation.i18n import tr

    return next(row for row in powder_rows(report) if row.name == tr("Peaks"))


def test_shape_misfits_on_a_standard_on_its_lines_are_no_point_to_check(qt_application) -> None:
    """The strong rings of a standard whose rings lie on its lines: shape misfits only make the Peaks row a hint;
    another flag, or a standard off its lines, keeps it a point to check."""
    row = _peaks_row(True, [("poor_fit",), ("poor_fit",), ()])
    assert row.mark == "partial"
    assert row.value == "3 found · 2 with a shape misfit, usual on the strong rings of a calibrant"
    assert "√χ²_r" in row.tip
    assert _peaks_row(True, [("poor_fit",), ("at_edge",)]).mark == "check"
    assert _peaks_row(True, [("poor_fit", "overlap")]).mark == "check"
    assert _peaks_row(False, [("poor_fit",)]).mark == "check"
    assert _peaks_row(True, [(), ()]).mark == "ok"
    assert _peaks_row(True, [("poor_fit",)], caveat="weak: below 3σ of the background").mark == "check"


def test_shape_misfits_on_a_standard_read_in_chinese(qt_application) -> None:
    from src.gimap.app.presentation.i18n import apply_language

    apply_language("zh")
    try:
        row = _peaks_row(True, [("poor_fit",), ()])
        assert row.name == "峰" and row.value == "找到 2 个 · 1 个峰形不符，这在标样的强环上很常见"
        assert row.tip.startswith("计数很多时，环的轻微不对称就会显示为峰形不符")
    finally:
        apply_language("en")

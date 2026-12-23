"""A Yoneda band that moves during a GISAXS series (Physics and Methods 11.17).

Every row of a Series map keeps where its frame's Yoneda band lay. When the band of later frames lies outside the
horizontal cut held for the series, or moves two detector rows or more from the first frames to the last, the line
after Build Map says so with what to do, and the exports record it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from src.gimap.app.presentation.i18n import ZH, apply_language
from src.gimap.features.analyze.application.series_drift import (
    CHANGED, MISSES, MISSES_ONE, YonedaDrift, yoneda_drift,
)
from src.gimap.features.analyze.application.series_map import RowLabel, row_facts, series_header
from src.gimap.features.analyze.domain.series_map import RowFacts
from src.gimap.shared.detector_io import forget_layout


@pytest.fixture(autouse=True)
def _english():
    forget_layout()
    apply_language("en")
    yield
    apply_language("en")
    forget_layout()


def _map(rows, *, held=None, curve="horizontal", angles=None, per_row=0.01):
    """A map whose rows had their Yoneda band at ``rows`` (detector rows; ``per_row`` ° of exit angle a row, up +)."""
    facts = tuple(RowFacts(number=index + 1, yoneda=None if row is None else (row, 0.3 - per_row * (row - 204.5)),
                           held_rows=held, incidence_deg=None if angles is None else angles[index])
                  for index, row in enumerate(rows))
    return SimpleNamespace(facts=facts, curve=curve)


def test_a_band_that_stays_put_says_nothing() -> None:
    assert yoneda_drift(_map([204.5, 204.7, 204.4, 204.6, 204.5, 204.5], held=(202.0, 207.0))) is None
    assert yoneda_drift(_map([204.5, 204.5, 210.5, 210.5, 210.5])) is None  # (fewer than six rows with a band)
    assert yoneda_drift(_map([None] * 8)) is None  # (no band: GIWAXS, or none found)


def test_a_band_that_moves_is_said_with_how_far() -> None:
    drift = yoneda_drift(_map([204.5, 204.5, 205.0, 205.5, 206.0, 206.5, 207.0, 207.5, 208.0, 208.5]))
    assert drift.held is None and drift.outside == () and not drift.misses
    assert drift.rows == pytest.approx(3.5) and drift.deg == pytest.approx(-0.035)
    assert drift.first == (1, 2, 3) and drift.most == (8, 9, 10)
    assert drift.notice() == (CHANGED["down"], {"rows": "3.5", "deg": "0.035", "frames": "8–10"})
    assert drift.line() == ("moved down the detector by 3.5 detector rows (-0.035 deg in exit angle) at frames 8–10 "
                            "from frames 1–3")
    rising = yoneda_drift(_map([208.5, 208.5, 208.0, 207.5, 207.0, 206.5, 206.0, 205.5, 205.0, 204.5]))
    assert rising.notice()[0] == CHANGED["up"] and rising.line().startswith("moved up the detector by 3.5 detector")
    assert CHANGED["up"].startswith("The Yoneda band moved up the detector, away from the horizon, by as much as")
    step = yoneda_drift(_map([204.5] * 8 + [201.5] * 4))  # one step after frame 8: named from the step on
    assert step.rows == pytest.approx(-3.0) and step.most == (9, 10, 11)
    # A stage that tilted while hot and came back: the band moved, though the last frames are where the first were.
    back = yoneda_drift(_map([204.5] * 5 + [208.5] * 5 + [204.5] * 5))
    assert back.rows == pytest.approx(4.0) and back.most == (6, 7, 8)  # (the first window wholly there)
    # Three rows of a small-pixel detector far away are 0.005° of exit angle: jitter, not a move.
    assert yoneda_drift(_map([204.5] * 6 + [207.5] * 6, per_row=0.0017)) is None
    # A long run compares its first 15 frames, not a fifth of it.
    assert yoneda_drift(_map([204.5] * 20 + [208.5] * 980)).first == tuple(range(1, 16))
    # A map of frames at several incidence angles: the band moves with αi, which is no drift.
    assert yoneda_drift(_map([204.5, 210.5] * 4, angles=[0.2, 0.4] * 4)) is None


def test_a_held_cut_that_misses_the_band_names_the_frames() -> None:
    rows = [204.5, 204.6, 205.0, 205.8, 206.5, 207.4, 208.1, 208.9]
    drift = yoneda_drift(_map(rows, held=(202.0, 207.0)))
    assert drift.outside == (6, 7, 8) and drift.held_pixel_rows() == (202, 206)
    template, values = drift.notice()
    assert template == MISSES
    assert template.format(**values) == (
        "The Yoneda band lies outside the horizontal cut held at rows 202–206 in 3 frames (6–8): tick “Find the "
        "cut again in every frame” to follow the band, or keep the cut to compare one exit angle in every frame")
    assert drift.line().endswith("; outside the held cut (rows 202-206) in frames 6–8")
    # One frame outside is a frame, not a drift; a vertical cut holds no rows of the band.
    assert yoneda_drift(_map([204.5] * 7 + [208.5], held=(202.0, 207.0))) is None
    assert yoneda_drift(_map(rows, held=(202.0, 207.0), curve="vertical")).held is None


def test_one_band_far_from_the_held_cut_is_named_also_in_a_short_series() -> None:
    # A frame taken at another αi, or whose film differs: its band lies nine rows from a cut five rows wide.
    drift = yoneda_drift(_map([204.5, 205.5, 203.5, 195.5, 204.0], held=(202.0, 207.0)))
    assert drift.outside == (4,) and drift.first == () and not drift.moved
    template, values = drift.notice()
    assert template == MISSES_ONE and template.format(**values).startswith(
        "The Yoneda band lies outside the horizontal cut held at rows 202–206 in frame 4: tick")
    assert drift.line() == "outside the held cut (rows 202-206) in frames 4"
    # In a long series too, though one frame is no share of its rows and moves no median.
    long = yoneda_drift(_map([204.5] * 9 + [195.5] + [204.5] * 5, held=(202.0, 207.0)))
    assert long.outside == (10,) and not long.moved
    assert long.line().startswith("stayed within 0.0 detector rows") and long.line().endswith("in frames 10")
    # Within 1.5 widths of the cut's centre a band is the row it was found in; two rows say nothing.
    assert yoneda_drift(_map([204.5, 205.5, 203.5, 211.5, 204.0], held=(202.0, 207.0))) is None
    assert yoneda_drift(_map([204.5, 195.5], held=(202.0, 207.0))) is None
    assert yoneda_drift(_map([204.5, 205.5, 203.5, 195.5, 204.0])) is None  # (each frame cut at its own band)


def test_the_rows_keep_their_band_through_a_worker_and_a_project(tmp_path: Path) -> None:
    from src.gimap.features.analyze.presentation.bindings.project import _row_from, _row_record

    label = RowLabel("film_00.tif", source="film_00.tif", yoneda=(204.5, 0.3), held_rows=(202.0, 207.0))
    row = (np.arange(3.0), np.ones(3), "qy (Å⁻¹)", label, (tmp_path / "film_00.tif", 0))
    restored = _row_from(json.loads(json.dumps(_row_record(row, False))))
    facts = row_facts([row, restored])
    assert facts[0].yoneda == facts[1].yoneda == (204.5, 0.3)
    assert facts[0].held_rows == facts[1].held_rows == (202.0, 207.0)


def test_the_map_says_the_band_left_the_cut_and_the_exports_record_it(tmp_path: Path) -> None:
    from tests.test_series_cut import _build, _close, _gisaxs_page

    page = _gisaxs_page(tmp_path, bands=(204, 204, 205, 206, 208, 209))
    try:
        _build(page, 6)
        assert ("The Yoneda band lies outside the horizontal cut held at rows 202–206 in 2 frames (5–6)"
                in page.status_text()) and page.status_level() == "warning"
        header = series_header(page._series_map)
        assert any(line.startswith("yoneda band: moved down the detector by ")
                   and "outside the held cut (rows 202-206) in frames 5–6"
                   in line for line in header)
        state = page.series_map_state()  # (a project opened again says it as Build Map did)
        assert any("lies outside the horizontal cut held at rows 202–206" in note
                   for note in page.restore_series_map(json.loads(json.dumps(state))))
        apply_language("zh")
        page.refresh_language()
        assert "Yoneda 带落在固定于第 202–206 行的水平切线之外" in page.status_text()
        apply_language("en")
        page.refresh_language()
        page.series_each_cut_check.setChecked(True)  # each frame cut at its own band: the move is still said
        _build(page, 6)
        assert "The Yoneda band moved down the detector, towards the horizon, by as much as 4.0 detector rows" in (
            page.status_text())
        assert "Measure from frame" in page.status_text() and page.status_level() == "info"  # (physics, maybe)
    finally:
        page.view_model.set_pin_series_cuts(True)
        _close(page)


def test_the_drift_texts_have_their_chinese() -> None:
    for text in (MISSES, MISSES_ONE, *CHANGED.values()):
        assert ZH.get(text) and ZH[text] != text
    assert isinstance(yoneda_drift(_map([204.5] * 4 + [209.5] * 4)), YonedaDrift)

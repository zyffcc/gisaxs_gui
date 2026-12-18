"""The peak window of a Series map that holds the peak in some frames only: the frames where it holds none are named
(a peak that moved through the window, or one not there yet); not when it holds the peak in every frame, nor when it
holds none at all. A window chosen by hand stays when the map is built again. Maps are synthetic."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.domain.series_map import SeriesMap, rows_without_peak, track_peak

X = np.linspace(-0.05, 0.05, 201)


def _map(centres, heights=None, seed=0) -> SeriesMap:
    """Rows of a sloping background plus a Gaussian peak at ``centres[row]`` (NaN: none), with counting noise."""
    rng = np.random.default_rng(seed)
    heights = [400.0] * len(centres) if heights is None else heights
    rows = []
    for centre, height in zip(centres, heights):
        level = 200.0 + 3000.0 * np.abs(X)
        if np.isfinite(centre):
            level = level + height * np.exp(-0.5 * ((X - centre) / 0.0015) ** 2)
        rows.append(rng.poisson(level).astype(float))
    return SeriesMap(X, np.vstack(rows), tuple(f"f{n}" for n in range(len(centres))), "qy (Å⁻¹)", "horizontal")


def test_a_peak_that_moves_into_the_window_names_the_frames_before() -> None:
    centres = [0.012 + 0.0002 * row + (0.008 if row >= 25 else 0.0) for row in range(40)]  # jumps at row 25
    series = _map(centres)
    track = track_peak(series, 0.02, 0.03)
    missed = rows_without_peak(series, track)
    assert missed == tuple(range(25))
    # The same window over the whole path: no frame is named.
    assert rows_without_peak(series, track_peak(series, 0.008, 0.03)) == ()


def test_a_peak_in_every_frame_or_in_none_names_no_frame() -> None:
    series = _map([0.02] * 30)
    assert rows_without_peak(series, track_peak(series, 0.015, 0.025)) == ()
    flat = _map([np.nan] * 30)
    assert rows_without_peak(flat, track_peak(flat, 0.015, 0.025)) == ()  # (nothing to compare with)


def test_a_peak_that_grows_from_nothing_names_the_frames_before_it_and_frames_without_beam_are_left_out() -> None:
    heights = [0.0 if row < 10 else 40.0 * (row - 9) for row in range(30)]
    series = _map([0.02] * 30, heights)
    missed = rows_without_peak(series, track_peak(series, 0.015, 0.025))
    assert missed and set(missed) <= set(range(12)) and set(range(10)) <= set(missed)
    assert not set(range(10)) & set(rows_without_peak(series, track_peak(series, 0.015, 0.025), skip=range(10)))


def test_a_window_chosen_by_hand_stays_when_the_map_is_drawn_again(tmp_path: Path) -> None:
    from tests.test_series_monitor import _build, _page

    page = _page(tmp_path)
    try:
        _build(page)
        x = page._series_map.x
        low, high = float(x[10]), float(x[30])
        page._series_pick_q(low, high)
        # As the first drawing of a map being built again does (no map on screen yet: nothing to keep but the choice).
        page._show_series_map(keep_view=False, keep_q=False)
        assert page._series_q == (low, high) and page._series_q_chosen
        # A window partly beyond the map is cut to it.
        page._series_pick_q(float(x[5]), float(x[-1]) + 1.0)
        page._show_series_map(keep_view=False, keep_q=False)
        assert page._series_q == (pytest.approx(float(x[5])), pytest.approx(float(np.nanmax(x))))
    finally:
        page.dispose()
        time.sleep(0.05)


def test_the_window_texts_have_chinese() -> None:
    from src.gimap.app.presentation.i18n.zh_series_map import SERIES_MAP_ZH
    from src.gimap.features.analyze.presentation.series_texts import PEAK_MISSED

    assert PEAK_MISSED in SERIES_MAP_ZH

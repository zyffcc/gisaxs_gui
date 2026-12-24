"""The trend of an in-situ series in Fitting: a long run is drawn in minutes, and a frame whose value is not a plain
result (a poor fit, not converged, flagged) gets a ring around its point; a list of frames names their runs.
Invented values."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.gimap.app.presentation.components.curve_plot import Marker
from src.gimap.features.fitting.presentation.single import series_chain
from src.gimap.features.fitting.presentation.single.series_trend import LEAST_SQUARES_COLOR, doubtful_marks


def _trend_x(monkeypatch, seconds: dict) -> tuple:
    monkeypatch.setattr(series_chain, "elapsed_times", lambda frames: seconds)
    page = SimpleNamespace(trend_axis_combo=SimpleNamespace(currentData=lambda: "time"), fits={})
    return series_chain.FitSeriesChainMixin.trend_x(page, sorted(seconds))


def test_a_long_run_is_drawn_in_minutes(monkeypatch) -> None:
    assert _trend_x(monkeypatch, {0: 0.0, 1: 10.0, 2: 25.0}) == ([0.0, 10.0, 25.0], "time (s)")
    x, axis = _trend_x(monkeypatch, {0: 0.0, 1: 300.0, 2: 900.0})
    assert axis == "time (min)" and x == [0.0, 5.0, 15.0]


def test_doubtful_frames_get_a_ring_at_the_point_drawn() -> None:
    entries = [("R", np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.5, 9.0]), "#2563eb", Marker("o", 6), None),
               ("least squares", np.array([1.0, 2.0, 3.0]), np.array([4.0, 4.0, 4.0]), LEAST_SQUARES_COLOR,
                Marker("s", 4, hollow=True), None)]
    x, y, color, marker = doubtful_marks(entries, {3.0})
    assert list(x) == [3.0] and list(y) == [9.0] and marker.hollow  # not on the grey least-squares point
    assert doubtful_marks(entries, set()) is None


def test_a_list_of_frames_gives_runs_and_never_cuts_off_the_last_frame() -> None:
    from src.gimap.features.fitting.presentation.single.series_results import NAMED_FRAMES, frame_numbers

    assert frame_numbers(range(3, 12)) == "4–12"  # nine poor frames in a row: all of them, the last one too
    assert frame_numbers([0, 2, 3, 4, 9]) == "1, 3–5, 10" and frame_numbers([]) == ""
    scattered = range(0, 4 * NAMED_FRAMES, 2)  # more runs than a sentence names: the first few
    assert frame_numbers(scattered).endswith(" …") and frame_numbers(scattered).count(",") == NAMED_FRAMES - 1

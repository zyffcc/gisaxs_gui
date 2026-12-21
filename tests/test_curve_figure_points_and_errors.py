"""A figure of a plot (Save Plot, a trend of fitted values) is drawn as the plot is: measured values as points with
their ±1σ bars, a model or trend as a line, and an axis title too long for the axis on two lines instead of cut at
the figure's edge."""

from __future__ import annotations

import numpy as np
import pytest

from src.gimap.app.presentation.components.curve_plot import CurvePlot
from src.gimap.features.analyze.infrastructure.adapters import figures
from src.gimap.features.analyze.infrastructure.adapters.figures import MatplotlibFigureWriter, wrapped_label


@pytest.fixture
def plot():
    widget = CurvePlot("", log_y=False, sides=False)
    yield widget
    widget.dispose()
    widget.deleteLater()


def test_the_figure_keeps_the_points_the_error_bars_and_a_long_axis_title(plot, tmp_path, monkeypatch) -> None:
    x = np.arange(6.0)
    y = 2.0 + 0.1 * x
    plot.set_curves([("PbI2 (001) area", x, y), ("linear trend", x, y)], markers=[True, False])
    plot.add_error_bars(x, y, np.full(6, 0.05))
    state = plot.figure_state()
    assert state["show_points"] == [True, False] and len(state["error_bars"]) == 1
    state["y_label"] = "Peak area in the window 0.875–0.925 Å⁻¹ (counts Å⁻¹)"
    drawn = {}

    def keep(figure, path, **_options):
        drawn["figure"] = figure
        return path

    monkeypatch.setattr(figures, "save_figure", keep)
    curves = state.pop("curves")
    MatplotlibFigureWriter().write_curves(curves, tmp_path / "trend.png", **state)
    axes = drawn["figure"].axes[0]
    points, line = [item for item in axes.get_lines() if item.get_label() in ("PbI2 (001) area", "linear trend")]
    assert points.get_marker() == "o" and points.get_linestyle() == "None" and line.get_marker() in ("None", "", None)
    assert axes.collections, "the error bars are drawn"
    assert "\n" in axes.get_ylabel()  # wrapped, not cut
    plot.set_curves([("other", x, y)])
    assert plot.figure_state()["error_bars"] == []  # (they go with the curves they belong to)


def test_a_bar_longer_than_its_point_does_not_push_a_log_axis_down(tmp_path, monkeypatch) -> None:
    """On a log axis a point whose error reaches below zero would otherwise stretch the axis down by decades and
    press the curve to the top: the bar stops at the curves' lower limit."""
    x = np.arange(6.0)
    y = np.array([100.0, 80.0, 60.0, 40.0, 20.0, 10.0])
    drawn = {}

    def keep(figure, path, **_options):
        drawn["figure"] = figure
        return path

    monkeypatch.setattr(figures, "save_figure", keep)
    error = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 12.0])  # (the last bar reaches below zero)
    MatplotlibFigureWriter().write_curves([("area", x, y)], tmp_path / "trend.png", log_y=True, x_label="t",
                                          y_label="area", show_points=[True], error_bars=[(x, y, error, "#000")])
    low, high = drawn["figure"].axes[0].get_ylim()
    assert 5.0 < low < 10.0 and high > 100.0


def test_a_short_axis_title_stays_on_one_line() -> None:
    assert wrapped_label("q (Å⁻¹)", 36) == "q (Å⁻¹)"
    assert wrapped_label("", 36) == ""
    assert max(len(part) for part in wrapped_label("a " * 40, 36).split("\n")) <= 36

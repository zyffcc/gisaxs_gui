"""±σ bars on the curves of a plot (Analyze's cuts and rings): a Marks kind, off until chosen, drawn in log10 on a
log axis, following the halves shown, and in a figure of the plot only while shown."""

from __future__ import annotations

import numpy as np
import pytest


def _bars(plot):
    import pyqtgraph as pg

    return [item for item in plot.plot.items if isinstance(item, pg.ErrorBarItem)]


def test_the_bars_are_a_marks_kind_off_until_chosen_and_go_into_a_figure_only_while_shown(qt_application):
    from src.gimap.app.presentation.components import CurvePlot

    plot = CurvePlot("cut", log_y=False)
    try:
        x, y, sigma = np.array([0.01, 0.02, 0.03]), np.array([10.0, 8.0, 6.0]), np.array([1.0, 0.5, 0.2])
        plot.set_curves([("I(qy)", x, y)], errors=[sigma])
        assert "errors" in plot.marks.present() and not plot.marks.is_visible("errors")
        assert len(_bars(plot)) == 1 and not _bars(plot)[0].isVisible() and plot.curve_count() == 1
        assert plot.figure_state()["error_bars"] == []
        plot.marks.set_visible("errors", True)
        assert _bars(plot)[0].isVisible()
        bx, by, bs, _color = plot.figure_state()["error_bars"][0]
        assert np.array_equal(bx, x) and np.array_equal(by, y) and np.array_equal(bs, sigma)
        plot.set_curves([("I(qy)", x, y)])  # (a curve without σ: no bars, and the kind is not offered again)
        assert _bars(plot) == [] and "errors" not in plot.marks.present()
        assert plot.figure_state()["error_bars"] == []
    finally:
        plot.dispose()


def test_switching_a_log_axis_draws_the_bars_again_in_its_scale(qt_application):
    from src.gimap.app.presentation.components import CurvePlot

    plot = CurvePlot("cut", log_y=False, log_x=False)
    try:
        x, y, sigma = np.array([0.01, 0.1]), np.array([100.0, 1000.0]), np.array([10.0, 100.0])
        plot.set_curves([("I(q)", x, y)], errors=[sigma])
        plot.marks.set_visible("errors", True)
        bars = _bars(plot)[0].opts
        assert list(bars["y"]) == [100.0, 1000.0] and list(bars["top"]) == [10.0, 100.0]
        plot.log_check.setChecked(True)
        plot.log_x_check.setChecked(True)
        (bars_item,) = _bars(plot)
        assert bars_item.isVisible()
        assert list(bars_item.opts["x"]) == pytest.approx([-2.0, -1.0])
        assert list(bars_item.opts["y"]) == pytest.approx([2.0, 3.0])
        assert list(bars_item.opts["top"]) == pytest.approx([np.log10(1.1)] * 2)
        plot.log_check.setChecked(False)
        assert list(_bars(plot)[0].opts["y"]) == [100.0, 1000.0]
    finally:
        plot.dispose()


def test_a_bar_to_zero_runs_below_every_curve_of_the_plot(qt_application):
    from src.gimap.app.presentation.components import CurvePlot

    plot = CurvePlot("rings", log_y=True)
    try:
        x = np.array([1.0, 2.0])
        plot.set_curves([("A", x, np.array([100.0, 50.0])), ("B", x, np.array([2.0, 1.0]))],
                        errors=[np.array([1.0, 60.0]), None])
        (bars,) = _bars(plot)
        assert float(bars.opts["y"][1] - bars.opts["bottom"][1]) == pytest.approx(np.log10(0.1))  # B's lowest / 10
    finally:
        plot.dispose()


def test_on_a_log_axis_the_bars_are_made_in_log10_and_one_reaching_zero_runs_past_the_lowest_point():
    from src.gimap.app.presentation.components.curve_plot_parts import error_bar_geometry

    x, y, top, bottom = error_bar_geometry([1.0, 2.0, 3.0], [10.0, 1.0, -1.0], [5.0, 2.0, 1.0], log_x=False,
                                           log_y=True)
    assert list(x) == [1.0, 2.0]  # (a non-positive point is not shown on a log axis)
    assert y == pytest.approx([1.0, 0.0])
    assert top == pytest.approx([np.log10(15) - 1, np.log10(3)])
    assert bottom == pytest.approx([1 - np.log10(5), 1.0])  # 1 − 2 < 0: down to a tenth of the lowest point (1)
    assert error_bar_geometry([1.0], [1.0], [0.0], log_x=False, log_y=False) is None


def test_the_bars_follow_the_half_shown(qt_application):
    from src.gimap.app.presentation.components import CurvePlot

    plot = CurvePlot("cut", log_y=False)
    try:
        x = np.array([-0.03, -0.02, 0.02, 0.03])
        plot.set_curves([("I(qy)", x, np.array([4.0, 5.0, 6.0, 7.0]))], errors=[np.array([0.4, 0.5, 0.6, 0.7])])
        plot.marks.set_visible("errors", True)
        control = plot.side_control
        plot._side_chosen(next(i for i in range(control.count()) if control.itemData(i) == "positive"))
        bars = plot.figure_state()["error_bars"]
        assert len(bars) == 1 and list(bars[0][0]) == [0.02, 0.03] and list(bars[0][2]) == [0.6, 0.7]
    finally:
        plot.dispose()

"""A saved I(q) keeps the reflections of the known phases drawn on the plot: their dashed lines, the labels the plot
shows and the phases' names in the legend, inside the x range of the curves (lines beyond it stay out, as on the
plot); a plot without phases saves as before."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.i18n import apply_language
from src.gimap.features.analyze.infrastructure.adapters.combined_figure import write_image_and_plots
from src.gimap.features.analyze.infrastructure.adapters.figures import MatplotlibFigureWriter
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_review_analyze_run_and_clear import _frames, _profiles


def _curve():
    x = np.linspace(0.5, 2.0, 200)
    return [("film", x, 100 * np.exp(-x) + 50 * np.exp(-0.5 * ((x - 1.1) / 0.02) ** 2))]


def test_the_marks_are_drawn_inside_the_curves_x_range_and_named_in_the_legend(tmp_path: Path) -> None:
    marks = [("#d9480f", 1.1, "(111)"), ("#d9480f", 1.27, ""), ("#d9480f", 3.5, "(400)")]
    path = MatplotlibFigureWriter().write_curves(_curve(), tmp_path / "plot.svg", x_label="q (Å⁻¹)", y_label="I",
                                                 marks=marks, mark_names=[("cubic", "#d9480f")])
    svg = path.read_text(encoding="utf-8")
    assert "(111)" in svg and "cubic" in svg
    assert "(400)" not in svg  # beyond the curve: left out, and the x range stays the curve's
    plain = MatplotlibFigureWriter().write_curves(_curve(), tmp_path / "plain.svg", x_label="q", y_label="I")
    assert "cubic" not in plain.read_text(encoding="utf-8")
    image = np.ones((20, 30))
    both = write_image_and_plots(tmp_path / "both.svg", image, plots=[
        {"curves": _curve(), "x_label": "q", "y_label": "I", "marks": marks[:1], "mark_names": [("cubic", "#d9480f")]}])
    assert "(111)" in both.read_text(encoding="utf-8")


def test_the_page_saves_i_of_q_with_the_reflections_it_shows(tmp_path: Path, monkeypatch) -> None:
    apply_language("en")
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in _frames(tmp_path, 1)])  # a ring at q = 1.1 Å⁻¹
        _done(page)
        assert page.top_plot.figure_state()["marks"] == []  # no phases: nothing to keep
        page.automation().set_phases([{"name": "cubic", "cell": (9.8935, 9.8935, 9.8935), "centring": "F",
                                       "orientation": "plane", "indices": (1, 1, 1)}])
        _done(page)
        state = page.top_plot.figure_state()
        assert state["marks"] and state["mark_names"] == [("cubic", state["marks"][0][0])]
        shown = [mark[2] for mark in state["marks"] if mark[2]]
        assert shown  # the labels the plot shows
        # The figure labels only the reflections a peak of I(q) was measured at: the ring at 1.1 Å⁻¹ (111).
        assert [round(mark[1], 2) for mark in state["marks"] if mark[2]] == [1.1]
        assert all(len(mark) == 4 and 0 < mark[3] <= 1 for mark in state["marks"])  # with its relative intensity
        on_screen = [text for _color, _x, text in page._curve_reflections.figure_lines() if text]
        assert len(on_screen) > len(shown)
        target = tmp_path / "out" / "plot.svg"
        target.parent.mkdir()
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_args, **_kw: (str(target), "")))
        page.save_plot(page.top_plot, "plot")
        svg = target.read_text(encoding="utf-8")
        assert "cubic" in svg and shown[0] in svg
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()

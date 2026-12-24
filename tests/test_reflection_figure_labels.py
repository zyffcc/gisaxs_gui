"""Reflections on a saved I(q) figure: labels only where a peak was measured, and close labels not printed over each
other."""

from __future__ import annotations

import math
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

from src.gimap.features.analyze.infrastructure.adapters.figures import (  # noqa: E402
    MARK_LEVELS, MatplotlibFigureWriter, _draw_marks,
)
from src.gimap.features.analyze.presentation.bindings.indexing import _observed  # noqa: E402


def _axes():
    from matplotlib.figure import Figure

    figure = Figure(figsize=(3.5, 2.5), dpi=150)
    axes = figure.add_subplot()
    axes.plot([0.5, 3.0], [1.0, 2.0])
    axes.set_xlim(0.5, 3.0)
    return axes


def test_close_labels_stand_on_their_lines_in_rows_below_each_other_and_the_rest_are_left_out() -> None:
    """A label on its own line (over the plot's ground) is not read as the label of the line beside it."""
    axes = _axes()
    names = ["002", "001", "110", "011", "101", "200", "020"]
    marks = [("#1f77b4", 1.0 + 0.001 * i, name) for i, name in enumerate(names)] + [("#1f77b4", 2.5, "222")]
    _draw_marks(axes, marks, 8)
    texts = {text.get_text(): text for text in axes.texts}
    assert set(texts) == {*names[:MARK_LEVELS], "222"}  # 011 on: no row left
    assert all(text.get_ha() == "center" and text.xyann[0] == 0.0 and text.get_bbox_patch() is not None
               for text in texts.values())
    drops = [texts[name].xyann[1] for name in ("002", "001", "110")]
    assert drops[0] > drops[1] > drops[2]  # each row below the one before
    assert texts["222"].xyann[1] == drops[0]  # far from the others: the top row
    assert len(axes.get_lines()) == 1 + len(marks)  # every line drawn, labelled or not


def test_a_reflection_is_labelled_only_where_a_peak_was_measured() -> None:
    peaks = [SimpleNamespace(q=1.0, q_err=0.001, fwhm=0.02), SimpleNamespace(q=2.0, q_err=math.nan, fwhm=0.04)]
    assert _observed(1.009, peaks) and _observed(2.019, peaks)  # within FWHM/2
    assert not _observed(1.02, peaks) and not _observed(1.5, peaks)


def test_a_saved_plot_draws_every_reflection_as_a_stick_under_the_curve_and_labels_the_observed(tmp_path) -> None:
    import numpy as np
    from matplotlib.collections import LineCollection

    captured = {}
    writer = MatplotlibFigureWriter()
    from src.gimap.features.analyze.infrastructure.adapters import figures

    saved = figures.save_figure
    figures.save_figure = lambda figure, path, **kw: captured.setdefault("figure", figure) and saved(figure, path, **kw)
    try:
        x = np.linspace(0.5, 3.0, 300)
        marks = [("#1f77b4", 1.0, "110", 1.0), ("#1f77b4", 1.6, "", 0.3), ("#ff7f0e", 2.0, "001", 1.0),
                 ("#ff7f0e", 4.0, "", 0.5)]
        writer.write_curves([("film", x, 10 + np.exp(-x))], tmp_path / "plot.png", x_label="q (Å⁻¹)", y_label="I",
                            marks=marks, mark_names=[("A", "#1f77b4"), ("B", "#ff7f0e")])
    finally:
        figures.save_figure = saved
    (curves,) = captured["figure"].axes
    (strip,) = curves.child_axes  # (an inset right under the curves: the layout puts no gap between them)
    assert strip.get_xlabel() == "q (Å⁻¹)" and curves.get_xlabel() == ""
    sticks = [item for item in strip.collections if isinstance(item, LineCollection)]
    assert sum(len(item.get_segments()) for item in sticks) == 3  # 4.0 lies beyond the curve: left out
    first = sticks[0].get_segments()  # phase A, the top row: 1.0 at full height, 1.6 at 0.3 of it
    assert first[0][1][1] - first[0][0][1] > 2.5 * (first[1][1][1] - first[1][0][1])
    assert sorted(text.get_text() for text in curves.texts) == ["001", "110"]
    dashed = [line for line in curves.get_lines() if line.get_linestyle() == "--"]
    assert len(dashed) == 2  # over the curve only the labelled reflections


def _lines(with_atoms: bool):
    from src.gimap.features.analyze.presentation.bindings.indexing import IndexingMixin

    state = SimpleNamespace(analysis=None, giwaxs=SimpleNamespace(x_axis="q"))
    page = SimpleNamespace(view_model=SimpleNamespace(state=state),
                           indexing=SimpleNamespace(settings=SimpleNamespace(label_fraction=0.1)))
    rings = tuple(SimpleNamespace(q=q, intensity=intensity, label=label) for q, intensity, label in
                  ((1.000, 40.0, "002"), (1.004, 90.0, "110"), (1.700, 10.0, "211"), (2.300, 5.0, "310")))
    overlay = SimpleNamespace(spec=SimpleNamespace(color="#336699"), rings=rings, with_atoms=with_atoms)
    peaks = [SimpleNamespace(q=1.002, q_err=0.001, fwhm=0.02), SimpleNamespace(q=1.701, q_err=0.001, fwhm=0.02)]
    return IndexingMixin._curve_lines(page, [overlay], peaks)


def test_reflections_of_one_phase_at_one_peak_share_one_label_at_the_strongest() -> None:
    lines = _lines(with_atoms=True)
    assert [line[2] for line in lines] == ["", "002, 110", "211", ""]  # one dashed line at 1.004, both names
    assert [round(line[3], 3) for line in lines] == [0.444, 1.0, 0.111, 0.056]


def test_a_phase_without_atom_sites_draws_sticks_of_one_height() -> None:
    """Without atoms its reflections have no intensities: the multiplicity is no height to read."""
    assert {line[3] for line in _lines(with_atoms=False)} == {0.5}


def test_labels_hanging_below_a_short_panel_do_not_squeeze_it_and_the_legend_stands_under_it() -> None:
    """Many labelled reflections over a short panel (the I(q) of Save Image and Plots): labels that reach below
    the frame are cut there; the layout keeps the panel's height (it once shrank it to a strip); the legend stands
    under the panel, clear of the labels along its top."""
    import numpy as np

    from src.gimap.features.analyze.infrastructure.adapters.figures import curve_axes, draw_curves
    from src.gimap.shared.figures import publication_figure

    figure = publication_figure(8.5, 4.1)
    labels = ("002, 110", "114, 204", "006, 314", "330, 116")
    marks = [("#d4a017", float(x), labels[index % 4], 0.5) for index, x in enumerate(np.linspace(1.0, 3.4, 30))]
    axes, sticks = curve_axes(figure, None, marks)
    q = np.linspace(0.05, 4.7, 400)
    draw_curves(axes, [("full ring", q, 20 + np.exp(-q)), ("in plane", q, 15 + np.exp(-q))], marks=marks,
                mark_names=[("Invented phase", "#d4a017")], sticks=sticks)
    figure.canvas.draw()
    assert axes.get_position().height > 0.5  # (0.39 when the labels were in the layout)
    assert all(not text.get_in_layout() for text in axes.texts)
    assert axes.get_legend() is None
    legend = sticks.get_legend()
    renderer = figure.canvas.get_renderer()
    assert legend.get_window_extent(renderer).y1 < sticks.get_window_extent(renderer).y0  # under the strip
    assert {text.get_text() for text in legend.get_texts()} == {"full ring", "in plane", "Invented phase"}


def test_a_lattice_on_the_cut_draws_lines_without_a_strip_of_sticks(tmp_path) -> None:
    """A lattice gives positions, no intensities: sticks of one height under the curve would only repeat its lines."""
    import numpy as np

    captured = {}
    writer = MatplotlibFigureWriter()
    from src.gimap.features.analyze.infrastructure.adapters import figures

    saved = figures.save_figure
    figures.save_figure = lambda figure, path, **kw: captured.setdefault("figure", figure) and saved(figure, path, **kw)
    try:
        x = np.linspace(0.5, 3.0, 300)
        marks = [("#ff4fd8", q, label) for q, label in ((1.0, "10"), (1.73, "11"), (2.0, "20"))]
        writer.write_curves([("cut", x, 10 + np.exp(-x))], tmp_path / "plot.png", x_label="q (Å⁻¹)", y_label="I",
                            marks=marks, mark_names=[("Lattice", "#ff4fd8")])
    finally:
        figures.save_figure = saved
    (curves,) = captured["figure"].axes
    assert not curves.child_axes and curves.get_xlabel() == "q (Å⁻¹)"
    assert sorted(text.get_text() for text in curves.texts) == ["10", "11", "20"]
    assert len([line for line in curves.get_lines() if line.get_linestyle() == "--"]) == 3

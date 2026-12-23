"""Save Image and Plots: the image as shown and both plots of Analyze as one figure two columns wide, (a) to (c)."""

import numpy as np
import pytest
from PIL import Image
from PyQt5.QtWidgets import QFileDialog

from src.gimap.features.analyze.infrastructure.adapters.combined_figure import DOUBLE_WIDTH_CM, write_image_and_plots
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_review_analyze_run_and_clear import _frames, _profiles


def _plot(title: str, x_label: str) -> dict:
    x = np.linspace(0.1, 2.0, 50)
    return {"curves": [("cut", x, 100 * np.exp(-x)), ("other", x, 50 * np.exp(-x))], "colors": ["#1f4e9c", "#d9480f"],
            "x_label": x_label, "y_label": "I", "log_y": True, "log_x": False, "title": title}


def test_the_figure_is_two_columns_wide_with_a_panel_per_plot(tmp_path):
    image = np.log10(1 + np.arange(40 * 60, dtype=float).reshape(40, 60))
    path = write_image_and_plots(tmp_path / "both.png", image, plots=[_plot("I(q)", "q"), _plot("I(χ)", "χ")],
                                 extent=(-1, 1, 0, 2), origin_upper=False, x_label="qy", y_label="qz",
                                 levels=(0.0, 3.5), title="frame 1")
    with Image.open(path) as figure:
        assert abs(figure.info["dpi"][0] - 600) < 0.5
        assert abs(figure.size[0] / 600 * 2.54 - DOUBLE_WIDTH_CM) < 0.05
    svg = write_image_and_plots(tmp_path / "both.svg", image, plots=[_plot("I(q)", "q"), _plot("I(χ)", "χ")]).read_text(
        encoding="utf-8")
    assert "(a)" in svg and "(b)" in svg and "(c)" in svg and "I(q)" in svg
    one = write_image_and_plots(tmp_path / "one.svg", image, plots=[{"curves": []}, _plot("I(χ)", "χ")]).read_text(
        encoding="utf-8")
    assert "(b)" in one and "(c)" not in one  # a plot without a curve is left out, the letters stay in order


@pytest.mark.parametrize("phases", [2, 5])
def test_many_reflections_and_curves_keep_the_i_of_q_panel_readable(tmp_path, monkeypatch, phases):
    """Three curves, two or five phases and a dozen labelled reflections: the I(q) panel keeps most of its room (it
    was once squeezed into two thin strips), the legend stands under it and the log axis labels are publication
    size."""
    from src.gimap.features.analyze.infrastructure.adapters import combined_figure

    captured = {}
    monkeypatch.setattr(combined_figure, "save_figure", lambda figure, path: captured.setdefault("figure", figure))
    q = np.linspace(0.1, 4.8, 600)
    curves = [(name, q, scale * (12 + 30 * np.exp(-0.5 * ((q - 1.0) / 0.01) ** 2))) for name, scale in
              (("full ring", 1.0), ("in plane", 0.9), ("out of plane", 1.1))]
    marks = [("#e6a800", x, f"{index}{index}0", 0.5) for index, x in enumerate(np.linspace(0.7, 2.9, 12))]
    colors = ["#22c3e6", "#c0392b", "#27ae60", "#8e44ad"][:phases - 1]
    marks += [(color, x + 0.05 * n, "", 0.6) for n, color in enumerate(colors) for x in (0.9, 1.8, 2.7)]
    names = [("Invented A", "#e6a800"), *((f"Invented {chr(66 + n)}", color) for n, color in enumerate(colors))]
    plot = {"curves": curves, "x_label": "q (Å⁻¹)", "y_label": "I (counts/pixel)", "title": "I(q)", "marks": marks,
            "mark_names": names}
    write_image_and_plots(tmp_path / "f.png", np.ones((30, 40)), plots=[plot, _plot("I(χ)", "χ")],
                          extent=(-1, 3, 0, 3), origin_upper=False)
    figure = captured["figure"]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    titled = {axes.get_title(): axes for axes in figure.axes}
    curves_axes, chi_axes = titled["I(q)"], titled["I(χ)"]
    assert curves_axes.get_position().height > 0.6 * chi_axes.get_position().height
    (strip,) = curves_axes.child_axes
    legend = strip.get_legend()
    assert legend.get_window_extent(renderer).y1 < strip.get_window_extent(renderer).y0
    assert legend.get_window_extent(renderer).y0 > chi_axes.get_tightbbox(renderer).y1  # above panel (c)
    assert all(label.get_fontsize() <= 8 for label in curves_axes.yaxis.get_ticklabels(minor=True))


def test_the_page_saves_the_q_map_with_its_regions_and_both_plots(tmp_path, monkeypatch):
    page = _page(_context(_profiles()))
    page.resize(1280, 800)
    page.show()
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in _frames(tmp_path, 1)])
        _done(page)
        page.set_view(1)
        _done(page)
        assert page.save_figure_action in page.export_plots_button.menu().actions()
        path = tmp_path / "combined.svg"
        asked = []
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda _parent, _title, proposed, *_: asked.append(proposed) or (str(path), ""))
        page.save_figure_action.trigger()
        assert asked and asked[0].endswith("_figure.png")
        svg = path.read_text(encoding="utf-8")
        assert "(a)" in svg and "(b)" in svg and "In-plane" in svg  # the cut regions of the q map are drawn
        assert page.status_text() == "Saved combined.svg"
        monkeypatch.setattr(page.top_plot, "figure_state", lambda: {"curves": []})
        monkeypatch.setattr(page.bottom_plot, "figure_state", lambda: {"curves": []})
        asked.clear()
        page.save_image_and_plots()
        assert not asked and page.status_text() == "The plot shows no curve."
    finally:
        page.dispose()
        page.close()


def test_a_long_phase_name_keeps_the_legend_inside_the_figure(tmp_path, monkeypatch):
    """A phase named with its edited cell is long: the legend under the I(q) panel takes fewer columns, then two
    lines, instead of running off both sides of the file."""
    from src.gimap.features.analyze.infrastructure.adapters import combined_figure

    captured = {}
    monkeypatch.setattr(combined_figure, "save_figure", lambda figure, path: captured.setdefault("figure", figure))
    q = np.linspace(0.1, 4.8, 300)
    curves = [(name, q, 10 + q) for name in ("full ring", "in plane", "out of plane")]
    long_name = "Invented rock salt (bulk reference), cell edited: a = 6.91 Å, b = 6.91 Å, c = 6.91 Å"
    marks = [("#e6a800", x, "200", 0.5) for x in (1.0, 2.0)]
    plot = {"curves": curves, "x_label": "q (Å⁻¹)", "y_label": "I (counts/pixel)", "title": "I(q)", "marks": marks,
            "mark_names": [(long_name, "#e6a800")]}
    write_image_and_plots(tmp_path / "f.png", np.ones((30, 40)), plots=[plot, _plot("I(χ)", "χ")],
                          extent=(-1, 3, 0, 3), origin_upper=False)
    figure = captured["figure"]
    figure.canvas.draw()
    titled = {axes.get_title(): axes for axes in figure.axes}
    (strip,) = titled["I(q)"].child_axes
    renderer = figure.canvas.get_renderer()
    box = strip.get_legend().get_window_extent(renderer)
    assert box.x0 >= -0.5 and box.x1 <= figure.bbox.width + 0.5
    assert box.y0 > titled["I(χ)"].get_tightbbox(renderer).y1  # (above panel (c))
    assert any(text.get_text().replace("\n", " ") == long_name for text in strip.get_legend().get_texts())


def test_a_long_label_breaks_at_a_comma_or_before_a_parenthesis():
    from src.gimap.shared.figures import _broken

    assert _broken("Rock salt (bulk), cell edited: a = 6.91 Å") == "Rock salt (bulk),\ncell edited: a = 6.91 Å"
    assert _broken("钙钛矿薄膜样品（改过的晶胞）") == "钙钛矿薄膜样品\n（改过的晶胞）"
    assert _broken("short") == "short"


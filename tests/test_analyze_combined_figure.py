"""Save Image and Plots: the image as shown and both plots of Analyze as one figure two columns wide, (a) to (c)."""

import numpy as np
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

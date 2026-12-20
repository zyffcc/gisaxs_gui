"""Save Image (and Save Image and Plots) shows the area on screen: zoomed in, the figure is zoomed in; after Fit view
it holds the whole frame, as before."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QFileDialog

from src.gimap.features.analyze.infrastructure.adapters import figures as figures_module
from src.gimap.features.analyze.infrastructure.adapters.figures import limit_to_view
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_review_analyze_run_and_clear import _frames, _profiles


def _axes(origin_upper: bool):
    from matplotlib.figure import Figure

    axes = Figure().add_subplot()
    axes.imshow(np.zeros((40, 60)), extent=(0, 60, 40, 0) if origin_upper else (0, 60, 0, 40),
                origin="upper" if origin_upper else "lower")
    return axes, (axes.get_xlim(), axes.get_ylim())


def test_the_axes_show_the_view_inside_the_image_with_their_direction_kept() -> None:
    axes, whole = _axes(origin_upper=True)  # a detector frame: row 0 at the top
    limit_to_view(axes, ((10.0, 30.0), (5.0, 20.0)), whole)
    assert axes.get_xlim() == (10.0, 30.0) and axes.get_ylim() == (20.0, 5.0)
    axes, whole = _axes(origin_upper=False)  # a map: y up
    limit_to_view(axes, ((-5.0, 80.0), (30.0, 10.0)), whole)  # beyond the image: clipped to it
    assert axes.get_xlim() == (0.0, 60.0) and axes.get_ylim() == (10.0, 30.0)
    axes, whole = _axes(origin_upper=False)
    limit_to_view(axes, ((100.0, 120.0), (10.0, 20.0)), whole)  # nothing of the image along x: x kept
    limit_to_view(axes, None, whole)
    assert axes.get_xlim() == whole[0] and axes.get_ylim() == (10.0, 20.0)


def test_save_image_writes_the_zoomed_area_and_after_fit_view_the_whole_frame(tmp_path: Path, monkeypatch) -> None:
    page = _page(_context(_profiles()))
    page.resize(1280, 800)
    page.show()
    drawn = []
    real = figures_module.save_figure

    def spy(figure, path, **kwargs):
        axes = figure.axes[0]
        drawn.append((axes.get_xlim(), axes.get_ylim()))
        return real(figure, path, **kwargs)

    monkeypatch.setattr(figures_module, "save_figure", spy)
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in _frames(tmp_path, 1)])
        _done(page)
        page.set_view(0)
        _done(page)
        rows, columns = page.detector_view.display_state()["image"].shape[:2]
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(tmp_path / "frame.png"), ""))
        page.detector_view.view_box.setRange(xRange=(0.2 * columns, 0.5 * columns), yRange=(0.3 * rows, 0.6 * rows),
                                             padding=0)
        (sx0, sx1), (sy0, sy1) = page.detector_view.view_range()  # square pixels: wider than asked along one axis
        assert sx1 - sx0 < 0.9 * columns and sy1 - sy0 < 0.9 * rows  # zoomed in on both
        page.save_image()
        (x0, x1), (y0, y1) = drawn[-1]
        assert abs(x0 - max(sx0, 0)) < 1 and abs(x1 - min(sx1, columns)) < 1
        assert y0 > y1 and abs(y1 - max(sy0, 0)) < 1 and abs(y0 - min(sy1, rows)) < 1  # row 0 stays at the top
        page.detector_view.fit_view()
        page.save_image()
        assert drawn[-1] == ((0.0, float(columns)), (float(rows), 0.0))
    finally:
        page.dispose()
        page.close()

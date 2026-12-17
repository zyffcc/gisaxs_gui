"""What the end-state plot and saved figures show after changing the comparison window."""

import json
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
from PyQt5.QtGui import QImage

from tests.test_compare import _close, _idle, _shown_page, _wait


def _ready(page):
    _wait(page, lambda: _idle(page) and page.comparison_current())


@pytest.mark.parametrize("axis", ["q (Å⁻¹)", "χ (°)"])
def test_end_plot_follows_the_window_without_normalizing_or_losing_the_full_grid(axis, tmp_path):
    page = _shown_page()
    try:
        x = np.arange(401) / 2000 + .01
        low, high = .145, .165
        if axis.startswith("χ"):
            x, low, high = np.arange(-200., 201.), -20., 20.
        points = (x >= low) & (x <= high)
        y = 10 + np.exp(-((x - (low + high) / 2) / ((high - low) / 5))**2)
        y[30] = 10000
        for name, scale in (("A", 1), ("B", 1.28)):
            image = np.tile(scale * y, (8, 1))
            page.add_map(SimpleNamespace(x=x, image=image, labels=tuple(map(str, range(8))), x_label=axis), name)
        page.end_spin.setValue(1)
        _ready(page)
        assert page.end_spin.text() == "1 frame"
        page.q_low_spin.setValue(low)
        page.q_high_spin.setValue(high)
        _ready(page)
        for shape in (True, False):
            page.shape_check.setChecked(shape)
            _ready(page)
            c = page.comparison
            assert c.distance[0, 1] == pytest.approx(0 if shape else 28, abs=1e-8)
            assert c.q.size == 401 and c.results[0].end_curve.size == 401
            state = page.end_plot.figure_state()
            for (_, xs, ys), scale in zip(state["curves"], [1, 1.28], strict=True):
                np.testing.assert_array_equal(xs, x[points])
                np.testing.assert_allclose(ys, y[points] * scale)
            assert state["x_label"] == axis and "intensity" in state["y_label"].lower()
            assert page.end_plot.plot.getViewBox().viewRange()[1][1] < 2  # log axis ignores the off-window spike
        page.show_step("results")
        for ext in ("svg", "png"):
            path = tmp_path / ("end." + ext)
            assert page._save_plot(page.end_plot, "end", path)
            desc = (QImage(str(path)).text("Description") if ext == "png"
                    else ElementTree.parse(path).findtext("{*}desc"))
            assert axis in desc and "original intensity scale" in desc
            assert "end frames: 8" in desc and f"{low:g}–{high:g}" in desc
        project = tmp_path / "example.gimap"
        saved = json.loads(json.dumps(page.project_state(project)))
        page.clear_all()
        page.apply_project_state(saved, project)
        _ready(page)
        np.testing.assert_array_equal(page.end_plot.figure_state()["curves"][0][1], x[points])
        assert page.end_spin.text() == "1 frame"
        page.whole_range()
        _ready(page)
        np.testing.assert_array_equal(page.end_plot.figure_state()["curves"][0][1], x)
        assert page.end_plot.plot.getViewBox().viewRange()[1][1] > 4
        page.end_spin.setValue(2)
        assert page.end_spin.text() == "2 frames"
        _ready(page)
    finally:
        _close(page)

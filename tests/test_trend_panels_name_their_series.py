"""The trend figure of a batch fit (``<batch>_<kind>_fits.png``): each series keeps one colour in every panel and a
panel names its series, so a peak's area is not read as the halo drawn in the same colour in the panel above."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from matplotlib.colors import to_hex

from src.gimap.features.analyze.infrastructure.adapters.figures import MatplotlibFigureWriter


def _drawn(panels, tmp_path):
    import matplotlib.figure

    captured, original = {}, matplotlib.figure.Figure.savefig

    def keep(figure, *args, **kwargs):
        captured["figure"] = figure
        return original(figure, *args, **kwargs)

    matplotlib.figure.Figure.savefig = keep
    try:
        MatplotlibFigureWriter().write_panels(panels, tmp_path / "fits.png")
    finally:
        matplotlib.figure.Figure.savefig = original
    return captured["figure"].axes


def _names(axes):
    legend = axes.get_legend()
    return [text.get_text() for text in legend.get_texts()] if legend is not None else []


def test_a_peak_and_the_halo_have_their_own_colours_and_names(tmp_path) -> None:
    x = np.arange(1.0, 6.0)
    panels = [("Xc of the halo", [("halo", x, 0.3 + 0.01 * x)]),
              ("area", [("peak 1.65", x, 10.0 + x)]),
              ("FWHM", [("peak 1.65", x, 0.1 + 0.001 * x), ("halo", x, 0.4 + 0.001 * x)])]
    halo, area, width = _drawn(panels, tmp_path)
    assert _names(halo) == ["halo"] and _names(area) == ["peak 1.65"]
    colour = {axes: to_hex(axes.get_lines()[0].get_color()) for axes in (halo, area)}
    assert colour[halo] != colour[area]
    by_name = dict(zip(_names(width), (to_hex(line.get_color()) for line in width.get_legend().get_lines())))
    assert by_name["halo"] == colour[halo] and by_name["peak 1.65"] == colour[area]


def test_one_peak_in_every_panel_is_the_title(tmp_path) -> None:
    x = np.arange(1.0, 6.0)
    panels = [("q", [("peak 1.65", x, 1.65 + 0.0 * x)]), ("area", [("peak 1.65", x, 10.0 + x)])]
    top, bottom = _drawn(panels, tmp_path)
    assert top.get_title() == "peak 1.65" and _names(top) == [] and _names(bottom) == []


def test_a_series_called_as_its_axis_is_not_named_again(tmp_path) -> None:
    x = np.arange(1.0, 6.0)
    panels = [("rDoC", [("rDoC", x, 0.5 + 0.0 * x)]), ("f", [("f measured", x, 0.2 + 0.0 * x)])]
    rdoc, f = _drawn(panels, tmp_path)
    assert _names(rdoc) == [] and _names(f) == ["f measured"]

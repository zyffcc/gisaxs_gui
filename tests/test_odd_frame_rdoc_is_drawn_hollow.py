"""The rDoC of an odd frame (a fraction of the intensity of its neighbours: a shorter exposure, a beam drop) does not
compare with the others; the trend figure draws it hollow, without a bar and named in the legend, so that it does not
read as a loss of crystallinity."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

from src.gimap.features.analyze.application import FitTable  # noqa: E402
from src.gimap.features.analyze.application.batch_fit import FIT_ORIENTATION  # noqa: E402
from src.gimap.features.analyze.application.batch_series_checks import dim_rows  # noqa: E402


def test_the_odd_frame_is_hollow_in_the_rdoc_panel(tmp_path) -> None:
    from src.gimap.features.analyze.infrastructure.adapters.figures import MatplotlibFigureWriter
    from src.gimap.features.analyze.presentation.batch_model import _trend_panels

    table = FitTable(FIT_ORIENTATION)
    for number in range(1, 6):
        table.add({"frame": f"a_{number:04d}.tif", "f measured": 0.1 * number, "f measured err": 0.01,
                   "rDoC": 0.09 if number == 3 else 0.9, "rDoC err": 0.004, "note": ""}, number)
    dim_rows(table.rows, {"a_0003.tif": 10.0})
    panels = _trend_panels(table, FIT_ORIENTATION)
    label, curves, option = panels[-1]
    assert label == "rDoC" and option["poor"].tolist() == [False, False, True, False, False]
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
    bottom = captured["figure"].axes[-1]
    names = [text.get_text() for text in bottom.get_legend().get_texts()]
    assert any(name.endswith("odd frame, does not compare") for name in names)
    low, _high = bottom.get_ylim()
    assert low < 0.09 and not math.isnan(low)  # (drawn, hollow: the value stays on the axis)

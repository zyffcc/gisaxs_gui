"""Where a curve has no point (a detector gap, a masked range, the missing wedge), its CSV, fit input and record say
between which measured points: no row is written there, and the plot draws no line across it."""

from __future__ import annotations

import numpy as np

from src.gimap.features.analyze.domain import Curve
from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter
from src.gimap.shared.figures import break_at_gaps, gap_ranges


def _curve(x) -> Curve:
    x = np.asarray(x, dtype=float)
    return Curve("horizontal", "Horizontal cut", x, np.ones_like(x), np.full_like(x, 0.1), np.full(x.size, 4),
                 "qy (Å⁻¹)")


def test_the_ranges_without_points_are_those_the_plot_breaks_at():
    x = [-0.03, -0.02, -0.01, 0.08, 0.09, 0.1]
    assert gap_ranges(x) == [(-0.01, 0.08)]
    drawn, _ = break_at_gaps(x, np.ones(6))
    assert np.isnan(drawn[3]) and drawn.size == 7  # (the same step)
    assert gap_ranges([0.01, 0.02, 0.03, 0.04]) == [] and gap_ranges([1.0, 2.0]) == []


def test_the_csv_the_fit_input_and_the_record_name_the_ranges_without_points(tmp_path):
    from src.gimap.features.analyze.application.export_record import _gaps

    curve = _curve([-0.03, -0.02, -0.01, 0.08, 0.09, 0.1])
    writer = CsvCurveWriter()
    table = writer.write([curve], tmp_path, "film", {"source_file": "film.tif"})[0]
    said = "# no points between (unit of the first column): -0.01 and 0.08"
    assert said in table.read_text(encoding="utf-8")
    fit_input = writer.write_xy(curve, tmp_path / "film_fit_input.dat", {"source_file": "film.tif"})
    assert said in fit_input.read_text(encoding="utf-8")
    assert _gaps(curve) == {"no_points_between": [[-0.01, 0.08]]}
    plain = _curve([0.01, 0.02, 0.03, 0.04])
    assert _gaps(plain) == {} and "no points" not in writer.write([plain], tmp_path / "b", "b", {})[0].read_text(
        encoding="utf-8")

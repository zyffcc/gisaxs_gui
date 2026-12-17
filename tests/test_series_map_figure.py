"""The Series map and its trace as one figure with the run along x: each frame a strip as wide as the run around it,
a pause of the run blank, a row without a place on the run left out, a cooling ramp drawn as measured."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.infrastructure.adapters.figures import MatplotlibFigureWriter
from src.gimap.features.analyze.infrastructure.adapters.series_figure import run_strips


def test_each_frame_is_a_strip_halfway_to_its_neighbours() -> None:
    edges, rows = run_strips([0.0, 1.0, 2.0, 4.0, 5.0])  # a step of 2 is no pause (at most 2 usual steps)
    assert edges == pytest.approx([-0.5, 0.5, 1.5, 3.0, 4.5, 5.5]) and rows.tolist() == [0, 1, 2, 3, 4]


def test_a_pause_of_the_run_is_a_blank_strip_and_the_frames_beside_it_keep_half_a_step() -> None:
    edges, rows = run_strips([0.0, 1.0, 2.0, 30.0, 31.0])
    assert rows.tolist() == [0, 1, 2, -1, 3, 4]
    assert edges == pytest.approx([-0.5, 0.5, 1.5, 2.5, 29.5, 30.5, 31.5])


def test_rows_without_a_place_are_left_out_and_a_falling_run_keeps_its_order() -> None:
    edges, rows = run_strips([np.nan, 150.0, 140.0, 130.0, np.nan])
    assert rows.tolist() == [1, 2, 3] and edges == pytest.approx([155.0, 145.0, 135.0, 125.0])
    with pytest.raises(ValueError):
        run_strips([25.0, 50.0, 25.0])  # heating and cooling: no axis of a map


@pytest.mark.parametrize("suffix", [".png", ".pdf"])
def test_the_figure_is_written_with_events_and_a_pause(tmp_path: Path, suffix: str) -> None:
    rows, columns = 12, 40
    image = np.log10(1.0 + np.outer(np.arange(1, rows + 1), np.exp(-np.linspace(0, 3, columns))))
    along = np.r_[np.arange(6.0), 20.0 + np.arange(6.0)]  # six frames, a pause, six more
    path = MatplotlibFigureWriter().write_map_and_trace(
        image, tmp_path / f"map_trace{suffix}", x_edges=np.linspace(0.1, 2.0, columns + 1), along=along,
        along_label="time (s)", x_label="q (Å⁻¹)", trace=np.arange(rows, dtype=float), trace_label="Intensity",
        levels=(0.0, 1.2), events=[("pulse 1", 2.5)])
    assert path.exists() and path.stat().st_size > 1000

"""A plain curve file whose header says when its frame was measured (``# time 80 s``): Fitting's In-situ series can
draw its trend against time. Exposure or counting times are other quantities, and a time without a unit is not read
(no unit is assumed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.fitting.application import LoadCurveRequest
from src.gimap.features.fitting.application.series_chain import acquisition_fields
from src.gimap.features.fitting.infrastructure.adapters.local_files import LocalCurveRepository, header_time_s


def _curve(path: Path, *header: str) -> Path:
    q = np.linspace(0.01, 0.2, 20)
    rows = "\n".join(f"{x:.5f} {1e4 * np.exp(-x * 30):.3f} {10.0:.3f}" for x in q)
    path.write_text("\n".join(("# q (A^-1) I sigma", *header, rows)) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(("line", "seconds"), [
    ("# time 80 s", 80.0), ("# t = 1.5 min", 90.0), ("# elapsed time: 12 s", 12.0), ("# Time: 2.5e2 ms", 0.25),
    ("# exposure time 1 s", None), ("# count time 1 s", None), ("# time 80", None),
])
def test_only_a_stated_time_with_its_unit_is_read(tmp_path: Path, line: str, seconds) -> None:
    assert header_time_s(_curve(tmp_path / "c.dat", line)) == (pytest.approx(seconds) if seconds is not None else None)


def test_the_time_reaches_the_curve_and_the_series_clock(tmp_path: Path) -> None:
    loaded = LocalCurveRepository().load(LoadCurveRequest(_curve(tmp_path / "c.dat", "# time 80 s"), "angstrom"))
    assert loaded.observation["frame_time_s"] == 80.0 and loaded.observation["frame_time_from"] == "file header"
    assert acquisition_fields(loaded.observation) == {"frame_time_s": 80.0}
    plain = LocalCurveRepository().load(LoadCurveRequest(_curve(tmp_path / "d.dat"), "angstrom"))
    assert "frame_time_s" not in plain.observation

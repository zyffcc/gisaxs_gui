"""What the live map of a Batch Export finds — an odd frame, a Yoneda band outside the cut held, αi measured in the
frames — goes into the README (CHECK) and the tables' ``#`` lines, not only into the status line after the batch."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def _map(step_row: int | None = None):
    q = np.linspace(0.01, 0.2, 120)
    rows = []
    for row in range(12):
        curve = 100.0 * np.exp(-q / (0.05 + 0.002 * row)) + 5.0
        rows.append(curve * (2.0 if row == step_row else 1.0))
    return SimpleNamespace(x=q, image=np.array(rows), rows=12, labels=[f"film_{k + 1:04d}.tif" for k in range(12)],
                           curve="radial", facts=(), built_with={})


def test_an_odd_frame_of_the_map_is_a_check_line() -> None:
    from src.gimap.features.analyze.application.batch_series_checks import map_checks

    assert map_checks(None) == [] and map_checks(_map()) == []
    lines = map_checks(_map(step_row=4))
    assert len(lines) == 1 and lines[0].startswith("Odd frame film_0005.tif: 200 % of the intensity of the frames")


def test_the_readme_and_the_tables_name_what_the_map_found(tmp_path) -> None:
    from src.gimap.features.analyze.application import BatchChoices
    from src.gimap.features.analyze.application.batch_report import BatchRun, batch_record, readme_text
    from src.gimap.features.analyze.presentation.batch_model import BatchModelMixin

    run = BatchRun(BatchChoices(), tmp_path, "run")
    run.map_checks = ["Odd frame film_0005.tif: 200 % of the intensity of the frames beside it."]
    run.incidence_measured = ("frames 9-12 0.3795 +- 0.0031 deg", {"frames": [9, 10, 11, 12]})
    readme = readme_text(run.choices, batch="run", frame="frame", frames=12, curves=[], run=run)
    assert "CHECK: Odd frame film_0005.tif: 200 % of the intensity" in readme
    assert "CHECK: Incidence angle measured in each frame (specular spot, shadow edge): frames 9-12" in readme
    assert batch_record(run, [])["map_checks"] == run.map_checks
    notes = BatchModelMixin._table_notes(SimpleNamespace(), run)
    assert "check: Odd frame film_0005.tif: 200 % of the intensity of the frames beside it." in notes
    assert any(note.startswith("check: incidence angle measured in each frame: frames 9-12") for note in notes)

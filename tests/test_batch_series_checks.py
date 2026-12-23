"""What the live map of a Batch Export finds — an odd frame, a Yoneda band outside the cut held, αi measured in the
frames — goes into the README (CHECK) and the tables' ``#`` lines, not only into the status line after the batch."""

from __future__ import annotations

from pathlib import Path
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


def test_an_orientation_row_of_a_frame_odd_for_its_intensity_says_its_rdoc_does_not_compare() -> None:
    from src.gimap.features.analyze.application.batch_series_checks import dim_rows

    rows = [{"frame": "a_0006.tif", "note": ""}, {"frame": "a_0007.tif", "note": "pole fit not determined"},
            {"frame": "a_0008.tif", "note": ""}]
    lines = dim_rows(rows, {"a_0007.tif": 10.0})
    assert rows[0]["note"] == ""
    assert rows[1]["note"] == ("pole fit not determined; odd frame: 10 % of the intensity of the frames beside it, so "
                               "its rDoC does not compare")  # (no f in this row: "(f does)" only with one)
    assert lines == ["rDoC of a_0007.tif does not compare with the other frames: the map finds it odd for its "
                     "intensity alone (a shorter exposure, an attenuator or a drop of the beam, README.txt, CHECK); "
                     "f is a ratio and is not affected"]
    assert dim_rows(rows, {}) == []
    measured = [{"frame": "a_0007.tif", "note": "", "f measured": 0.38}]
    dim_rows(measured, {"a_0007.tif": 10.0})
    assert measured[0]["note"].endswith("its rDoC does not compare (f does)")


def test_the_readme_of_an_orientation_batch_says_how_the_ring_was_measured() -> None:
    from src.gimap.features.analyze.application.batch_orientation import OrientationSetup
    from src.gimap.features.analyze.application.batch_orientation_methods import orientation_methods

    setup = OrientationSetup((0.985, 1.014))
    corrections = {"polarization": 0.99, "polarization_source": "synchrotron", "tilt_solid_angle": False,
                   "min_exit_deg": 0.4, "exit_angle_source": "2 × αi", "background_chi": False,
                   "radial_sampling": True}
    text = orientation_methods(setup, [{"corrections": corrections}, {"corrections": {}},
                                       {"corrections": {**corrections, "background_chi": True}}])
    assert "q = 0.9850–1.0140 Å⁻¹" in text and "above an exit angle of 0.4° (2 × αi)" in text
    assert "each pixel divided by the polarisation factor (P = 0.99, synchrotron). The exported curves are not" in text
    assert "same at every χ" in text and "1/A" not in text and "chi" not in text and " deg" not in text
    assert "in 1 of 2 frames it changed around the ring" in text and "sample the narrow ring unevenly" in text
    assert "oriented part (Gaussian in polar angle) about χ = 0°" in text and "exceeds 5 is not given" in text
    assert orientation_methods(setup, [{"corrections": {}}]) is None and orientation_methods(None, []) is None


def test_the_rows_shown_in_series_results_take_the_odd_frame_note() -> None:
    from src.gimap.features.analyze.application.batch_preview import FrameFitPreview
    from src.gimap.features.analyze.application.batch_series_checks import dim_rows, note_previews

    rows = [{"frame": "a_0006.tif", "note": ""}, {"frame": "a_0007.tif", "note": "", "f measured": 0.31}]
    previews = [FrameFitPreview(row["frame"], index, (Path("a.tif"), index), True, dict(row))
                for index, row in enumerate(rows)]
    dim_rows(rows, {"a_0007.tif": 10.0})
    note_previews(previews, rows, {"a_0007.tif": 10.0})
    assert previews[0].values["note"] == "" and previews[1].note == rows[1]["note"] == previews[1].values["note"]
    assert previews[1].note.startswith("odd frame: 10 % of the intensity")

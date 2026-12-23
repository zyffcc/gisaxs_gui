"""The Batch dialog says where each folder's geometry comes from in the muted colour, and keeps the warning colour for
what needs a look (frames that may find no geometry, frames missing)."""
from __future__ import annotations

from pathlib import Path

from src.gimap.features.analyze.application import BatchChoices, SeriesCorrection
from src.gimap.features.analyze.application.batch_geometry import (
    FOLDER_PONI, FOLDER_PROFILE, GEOMETRY_FACTS, batch_geometry_lines,
)
from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog
from tests.test_analyze_workspace import _app


def test_a_poni_beside_the_frames_is_a_fact_and_a_folder_without_one_a_note(tmp_path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    files = [tmp_path / "a" / "x_0001.tif", tmp_path / "b" / "y_0001.tif"]
    found = {files[0]: tmp_path / "a" / "setup.poni"}
    lines, possible = batch_geometry_lines(files, None, None, have_profiles=True, find_poni=found.get)
    assert possible and [template for template, _values in lines] == [FOLDER_PONI, FOLDER_PROFILE]
    assert FOLDER_PONI in GEOMETRY_FACTS and FOLDER_PROFILE not in GEOMETRY_FACTS


def test_the_dialog_shows_facts_muted_and_notes_as_warnings() -> None:
    _app()
    dialog = BatchExportDialog(frames=3, files=3, stem="run", settings_text="GISAXS", choices=BatchChoices(),
                               destination=Path("."), subfolder=True, series=SeriesCorrection(),
                               curve_options=[("horizontal", "I(qy)")], gisaxs=True,
                               notes=["2 frames failed."],
                               facts=["3 frame(s) in run: geometry from setup.poni beside them."])
    try:
        assert dialog.facts_label.text() == "3 frame(s) in run: geometry from setup.poni beside them."
        assert dialog.facts_label.property("gimapRole") == "muted" and not dialog.facts_label.isHidden()
        assert dialog.notes_label.text() == "2 frames failed." and dialog.notes_label.property("gimapRole") == "warning"
    finally:
        dialog.deleteLater()
    quiet = BatchExportDialog(frames=3, files=3, stem="run", settings_text="GISAXS", choices=BatchChoices(),
                              destination=Path("."), subfolder=True, series=SeriesCorrection(),
                              curve_options=[("horizontal", "I(qy)")], gisaxs=True,
                              facts=["3 frame(s) in run: geometry from setup.poni beside them."])
    try:
        assert quiet.notes_label.isHidden()  # nothing to look at: no warning colour
    finally:
        quiet.deleteLater()

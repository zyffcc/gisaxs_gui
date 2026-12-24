"""Batch Export and Send Series to Fitting start in the folder chosen in Export (Export Folder…) for these data, not
in gimap_analysis/ beside them, which a person who chose another folder does not expect to be written."""

from __future__ import annotations

from pathlib import Path

from tests.test_batch_export import batch_page  # noqa: F401  (the fixture)


def test_the_batch_dialog_starts_in_the_export_folder_chosen_for_these_data(
        batch_page, tmp_path: Path) -> None:  # noqa: F811
    page = batch_page
    stem = Path(page.view_model.state.files[0]).parent.name
    _choices, destination, _subfolder, beside, _carried = page._batch_folder(stem)
    assert destination == beside  # nothing chosen: beside the data
    chosen = tmp_path / "results"
    chosen.mkdir()
    page.keep_export_folder(chosen)
    assert page._batch_folder(stem)[1] == chosen

"""Send to Fitting writes where Export writes: next to the data, or the folder chosen with Change….

A person who chose an output folder for the export expects nothing new beside the data: the curve sent to Fitting
used to go to ``gimap_analysis`` next to the frames all the same, and Fitting's report then named that copy.
"""

from __future__ import annotations

from pathlib import Path

from tests.test_batch_halves import cbf_page  # noqa: F401  (the fixture)


def test_send_to_fitting_follows_the_chosen_export_folder(cbf_page, tmp_path: Path) -> None:  # noqa: F811
    page = cbf_page
    sent = []
    page._send_to_fitting = lambda path, side: sent.append(Path(path))
    page._confirm_fit_cut = lambda: True
    beside = page.view_model.default_export_dir()
    page.send_to_fitting()
    assert sent[-1].parent == beside and sent[-1].name.endswith("_fit_input.dat")  # by default next to the data

    out = tmp_path / "out"
    out.mkdir()
    page.keep_export_folder(out)
    assert page.export_target() == out
    page.send_to_fitting()
    assert sent[-1].parent == out and sent[-1].is_file()
    assert {path.name for path in out.iterdir()} == {sent[-1].name, sent[-1].with_suffix(".json").name}

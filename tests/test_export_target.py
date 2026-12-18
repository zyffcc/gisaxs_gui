"""Export (Ctrl+E) writes next to the data without a question, says where beside the button, and a folder the person
chooses holds for the frames of the data folder it was chosen for."""

import numpy as np
import pytest
from PyQt5.QtWidgets import QFileDialog, QMessageBox

from src.gimap.features.analyze.bootstrap import create_analyze_view_model
from src.gimap.features.analyze.presentation.page import AnalyzePage
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.poni import format_poni
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import save_tiff
from tests.test_giwaxs_workspace import _settle


@pytest.fixture
def two_folders(tmp_path, monkeypatch):
    _app()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: pytest.fail("no question box on the main flow"))
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository())))
    page.show()
    y, x = np.indices((240, 320))
    ring = 9 + 250 * np.exp(-((np.hypot(x + .5 - 160.25, y + .5 - 120.625) - 78) / 2) ** 2)
    frames = []
    for name in ("run_a", "run_b"):
        frames.append(save_tiff(tmp_path / name / f"{name}_001.tif", ring))
        (tmp_path / name / "beam.poni").write_text(
            format_poni(DetectorGeometry(100e-6, 100e-6, .48, 160.25, 120.625, 1.24, 0), shape=(240, 320)), encoding="utf-8")
    try:
        yield page, frames
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_the_export_step_says_where_it_writes_and_that_it_saved(two_folders, monkeypatch) -> None:
    from src.gimap.features.analyze.presentation.bindings.export_target import EXPORTED_STEP, EXPORT_STEP

    page, (first, second) = two_folders
    page.choose_mode("transmission")
    page.add_paths([first, second])
    _shown(page, first)
    assert page.step_rail.state("export") == "pending"
    assert page.step_rail.detail("export") == EXPORT_STEP.format(folder="gimap_analysis")
    page.export_current()
    assert page.step_rail.state("export") == "ok"
    assert page.step_rail.detail("export") == EXPORTED_STEP.format(folder="gimap_analysis")
    page.show_frame(1)  # another frame: not saved yet
    _shown(page, second)
    assert page.step_rail.state("export") == "pending"
    page.show_frame(0)  # analysed again: its curves may differ from the files saved
    _shown(page, first)
    assert page.step_rail.state("export") == "pending"


def _shown(page, path):
    state = page.view_model.state
    _settle(page, lambda: state.analysis is not None and state.analysis.path == path and state.analysis.geometry)


def test_export_writes_next_to_the_data_and_a_chosen_folder_holds_for_its_data_folder(two_folders, tmp_path,
                                                                                       monkeypatch):
    page, (first, second) = two_folders
    asked = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: asked.append(args) or "")
    page.choose_mode("transmission")
    page.add_paths([first, second])
    _shown(page, first)
    assert "gimap_analysis" in page.export_target_label.text() and "Change" in page.export_target_label.text()
    page.export_current()
    assert not asked and list((first.parent / "gimap_analysis").glob("*_analysis.json"))

    chosen = tmp_path / "chosen"
    chosen.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(chosen))
    page.choose_export_folder()
    # a folder elsewhere by its last two names, so that its end stays readable; the whole path in the tooltip
    assert f"…/{tmp_path.name}/chosen" in page.export_target_label.text()
    assert page.export_target_label.toolTip() == str(chosen)
    page.export_current()
    assert list(chosen.glob("*_analysis.json"))

    page.show_frame(1)  # another data folder: next to its data again, said once
    _shown(page, second)
    assert "next to the data again" in page.status_text() or page.export_target() == second.parent / "gimap_analysis"
    assert page.export_target() == second.parent / "gimap_analysis"
    page.export_current()
    assert list((second.parent / "gimap_analysis").glob("*_analysis.json"))


def test_a_folder_that_takes_no_file_asks_for_another_one(two_folders, tmp_path, monkeypatch):
    page, (first, _second) = two_folders
    page.choose_mode("transmission")
    page.add_paths([first])
    _shown(page, first)
    (first.parent / "gimap_analysis").write_text("a file where the folder would be", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(elsewhere))
    page.export_current()
    assert list(elsewhere.glob("*_analysis.json"))

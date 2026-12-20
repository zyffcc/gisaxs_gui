"""A calibration file is used for the folders it was confirmed for; elsewhere it is offered in one click. An αi set
by hand stays on a new folder, and after Clear, and is marked there until it is kept or replaced."""

import json

import numpy as np
import pytest
from PyQt5.QtWidgets import QMessageBox

from src.gimap.features.analyze.bootstrap import create_analyze_view_model
from src.gimap.features.analyze.presentation.page import AnalyzePage
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.poni import format_poni
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import save_tiff
from tests.test_giwaxs_workspace import _settle


@pytest.fixture
def folders(tmp_path, monkeypatch):
    _app()
    monkeypatch.setattr(QMessageBox, "question", lambda *_: pytest.fail("no question box on the main flow"))
    profiles = InMemoryInstrumentProfileRepository()
    page = AnalyzePage(create_analyze_view_model(_context(profiles)))
    page.show()
    y, x = np.indices((240, 320))
    ring = 9 + 250 * np.exp(-((np.hypot(x + .5 - 160.25, y + .5 - 120.625) - 78) / 2) ** 2)
    first = save_tiff(tmp_path / "run_a" / "ring_001.tif", ring)
    second = save_tiff(tmp_path / "run_b" / "ring_002.tif", ring)
    calibration = tmp_path / "standards" / "lab.poni"
    calibration.parent.mkdir()
    calibration.write_text(format_poni(DetectorGeometry(100e-6, 100e-6, .48, 160.25, 120.625, 1.24, 0), shape=(240, 320)), encoding="utf-8")
    try:
        yield page, profiles, first, second, calibration
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def _analysis(page, geometry=True):
    state = page.view_model.state
    _settle(page, lambda: state.analysis is not None and (state.analysis.geometry is not None) == geometry)
    return state.analysis


def test_a_calibration_file_is_confirmed_once_per_folder_and_alpha_i_is_marked_until_kept(folders, tmp_path):
    page, profiles, first, second, calibration = folders
    page.choose_mode("transmission")
    page.add_paths([first, second])
    _analysis(page, geometry=False)
    assert page.load_poni(str(calibration))
    assert _analysis(page).resolution.profile.confirmed_for(first.parent)
    page.incidence_spin.setValue(0.3)  # entered for the frames of run_a
    _settle(page, lambda: page.view_model.state.analysis.geometry.incidence_deg == pytest.approx(.3))
    assert page.incidence_note_label.isHidden()

    page.show_frame(1)  # another folder: the calibration is offered, not taken
    held = _analysis(page, geometry=False)
    assert held.resolution.held_profile and page.banner_anyway_button.isVisible()
    assert "for This Folder" in page.banner_anyway_button.text()
    assert "Confirm" in page.step_rail.detail("geometry")
    assert not page.incidence_note_label.isHidden() and "Keep" in page.incidence_note_label.text()
    page.use_profile_anyway()  # one click
    shown = _analysis(page)
    assert shown.resolution.how == "matched" and shown.geometry.incidence_deg == pytest.approx(.3)
    assert profiles.find(shown.resolution.profile.name).confirmed_for(second.parent)
    assert "αi from another folder" in page.step_rail.detail("geometry")
    written = page.view_model.export(tmp_path / "out")
    record = json.loads(next(path for path in written if path.name.endswith("_analysis.json")).read_text(encoding="utf-8"))
    assert record["incidence_carried_from_folder"] == str(first.parent)

    page.keep_incidence_for_folder()
    assert page.incidence_note_label.isHidden() and not page.view_model.export_notes
    assert "αi from another folder" not in page.step_rail.detail("geometry")
    page.show_frame(0)  # both folders now: no question, no mark
    assert _analysis(page).resolution.profile is not None and page.incidence_note_label.isHidden()


def test_after_clear_a_typed_alpha_i_is_marked_until_kept(folders, tmp_path):
    """Clear starts another data set, often another sample: the αi typed for the last one is not used silently."""
    page, _profiles, first, _second, calibration = folders
    page.choose_mode("transmission")
    page.add_paths([first])
    _analysis(page, geometry=False)
    assert page.load_poni(str(calibration))
    _analysis(page)
    page.incidence_spin.setValue(0.3)
    _settle(page, lambda: page.view_model.state.analysis.geometry.incidence_deg == pytest.approx(.3))
    assert page.incidence_note_label.isHidden()

    page.clear_files()
    page.add_paths([first])  # the next data set (here the same folder)
    shown = _analysis(page)
    assert shown.geometry.incidence_deg == pytest.approx(.3)  # kept, but marked
    assert not page.incidence_note_label.isHidden() and "Entered before Clear" in page.incidence_note_label.text()
    assert "entered before Clear" in page.incidence_spin.toolTip()
    assert "αi entered before Clear" in page.step_rail.detail("geometry")
    written = page.view_model.export(tmp_path / "out")
    record = json.loads(next(path for path in written if path.name.endswith("_analysis.json")).read_text(encoding="utf-8"))
    assert record["incidence_entered_before_clear"] is True

    page.keep_incidence_for_folder()
    assert page.incidence_note_label.isHidden() and not page.view_model.export_notes
    assert "before Clear" not in page.step_rail.detail("geometry")
    page.clear_files()
    page.add_paths([first])
    _analysis(page)
    page.incidence_spin.setValue(0.25)  # a new value for the new data set: nothing to keep
    _settle(page, lambda: page.view_model.state.analysis.geometry.incidence_deg == pytest.approx(.25))
    assert page.incidence_note_label.isHidden()

"""A calibration file is used for the folders it was confirmed for; elsewhere it is offered in one click. An αi set
by hand stays on a new folder, and after Clear, and is marked there until it is kept or replaced."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QMessageBox

from src.gimap.features.analyze.bootstrap import create_analyze_view_model
from src.gimap.features.analyze.presentation import page as page_module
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


def test_clear_forgets_the_typed_alpha_i_the_lock_and_the_intensity_corrections(folders, tmp_path, monkeypatch):
    """Clear starts another data set, often another sample: the αi typed for the last one, Keep entered αi and the
    intensity corrections (settings of the sample and the source) are not carried into it."""
    page, _profiles, first, _second, calibration = folders
    page.choose_mode("transmission")
    page.add_paths([first])
    _analysis(page, geometry=False)
    assert page.load_poni(str(calibration))
    profile_angle = _analysis(page).geometry.incidence_deg
    page.incidence_spin.setValue(0.3)
    _settle(page, lambda: page.view_model.state.analysis.geometry.incidence_deg == pytest.approx(.3))
    page.incidence_lock_check.setChecked(True)
    for check in (page.solid_angle_check, page.polarization_check, page.lorentz_check):
        check.setChecked(True)
    page.transmission_spin.setValue(0.5)
    page.thickness_spin.setValue(1.2)
    for check in (page.transmission_check, page.thickness_check):
        check.setChecked(True)
    page.view_model.set_sample_roll(0.4)
    page.view_model.state.yoneda_critical_deg = 0.21
    state = page.view_model.state
    assert state.incidence_locked and state.corrections.solid_angle and state.corrections.polarization is not None
    assert state.corrections.normalisation.transmission == pytest.approx(.5)
    toasts = []
    monkeypatch.setattr(page_module, "show_toast", lambda _window, text, **_kw: toasts.append(text))

    page.clear_files()
    state = page.view_model.state  # (Clear starts a new state)
    normalisation = state.corrections.normalisation
    assert normalisation.transmission is None and normalisation.thickness_mm is None  # the sample's T and d
    assert state.sample_roll_deg is None and state.yoneda_critical_deg is None
    assert toasts == ["αi = 0.3° is cleared with the data: the next frames take αi from their header or profile, or "
                      "enter it again."]  # the typed αi is said to go; nothing of the sample stays to be named
    toasts.clear()
    assert state.incidence_deg is None and not state.incidence_locked and not page.incidence_lock_check.isChecked()
    assert not any(check.isChecked() for check in (page.solid_angle_check, page.polarization_check, page.lorentz_check,
                                                  page.film_controls.check, page.refraction_check))
    corrections = state.corrections
    assert not corrections.solid_angle and corrections.polarization is None and not corrections.lorentz
    assert corrections.critical_angle_deg is None and corrections.film_thickness_nm is None
    page.add_paths([first])  # the next data set (here the same folder): the profile's angle again
    assert _analysis(page).geometry.incidence_deg == pytest.approx(profile_angle)
    assert "αi from another folder" not in page.step_rail.detail("geometry")
    written = page.view_model.export(tmp_path / "out")
    record = json.loads(next(path for path in written if path.name.endswith("_analysis.json")).read_text(encoding="utf-8"))
    assert "incidence_carried_from_folder" not in record
    page._apply_background(str(first))
    assert page.view_model.state.corrections.background_path
    page.clear_files()  # a background frame (a bare substrate, an empty cell at one αi and distance) goes too
    assert not page.view_model.state.corrections.background_path and page.background_label.text() == "No background"
    assert not toasts


def test_the_proposed_polarisation_factor_follows_the_source_of_a_new_frame(folders):
    """A factor ticked on synchrotron frames (0.99) is not used for the frames of a laboratory Cu Kα source: the
    proposed factor follows the wavelength, and a factor typed by hand stays, even 0 or 0.99."""
    page = folders[0]
    page.polarization_spin.setValue(0.99)
    page.polarization_check.setChecked(True)  # proposed: 0.99 of a synchrotron (no frame yet)
    assert page.view_model.state.corrections.polarization == pytest.approx(0.99)
    copper = SimpleNamespace(geometry=SimpleNamespace(wavelength_angstrom=1.5406))
    assert page.follow_source_polarization(copper)
    assert page.view_model.state.corrections.polarization == 0.0 and page.polarization_spin.value() == 0.0
    assert not page.follow_source_polarization(copper)  # (already the laboratory's)
    assert page.follow_source_polarization(SimpleNamespace(geometry=SimpleNamespace(wavelength_angstrom=0.6888)))
    assert page.view_model.state.corrections.polarization == pytest.approx(0.99)
    page.polarization_spin.setValue(0.95)  # typed for a monochromator: kept
    assert not page.follow_source_polarization(copper)
    assert page.view_model.state.corrections.polarization == pytest.approx(0.95)
    page.polarization_spin.setValue(0.0)  # typed 0 for a synchrotron frame (unpolarised by choice): kept too
    assert not page.follow_source_polarization(SimpleNamespace(geometry=SimpleNamespace(wavelength_angstrom=0.6888)))
    assert page.view_model.state.corrections.polarization == 0.0

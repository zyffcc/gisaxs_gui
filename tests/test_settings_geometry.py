"""One detector ring, two settings files bearing the same instrument name."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from src.gimap.features.analyze.application import AnalyzeSettings, settings_record
from src.gimap.features.analyze.bootstrap import create_analyze_view_model
from src.gimap.features.analyze.presentation.page import AnalyzePage
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import save_tiff
from tests.test_giwaxs_workspace import _settle


@pytest.fixture
def scene(tmp_path):
    _app()
    profiles = InMemoryInstrumentProfileRepository()
    page = AnalyzePage(create_analyze_view_model(_context(profiles)))
    page.show()
    y, x = np.indices((240, 320))
    r = np.hypot(x + .5 - 160.25, y + .5 - 120.625)
    image = save_tiff(tmp_path / "ring.tif", 9 + 250*np.exp(-((r-78)/2)**2))
    files = []
    for label, distance in (("A", .48), ("B", .96)):
        geometry = DetectorGeometry(100e-6, 100e-6, distance, 160.25, 120.625, 1.24, 0)
        profile = InstrumentProfile("Station", geometry, None, r.shape, source=label)
        settings = AnalyzeSettings(mode="transmission", profile_name=profile.name, profile=profile)
        path = tmp_path / (label + ".json")
        path.write_text(json.dumps(settings_record(settings)), encoding="utf-8")
        files.append(path)
    try:
        yield page, profiles, image, *files
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def shown(page, distance):
    state = page.view_model.state
    _settle(page, lambda: state.analysis is not None and state.analysis.geometry is not None)
    assert state.analysis.geometry.distance_m == pytest.approx(distance)
    assert state.analysis.kind == "transmission"
    radial = state.analysis.reduction.curve("radial")
    expected = 4*np.pi/1.24 * np.sin(.5*np.arctan(.0078 / distance))
    assert radial.x[np.nanargmax(radial.intensity)] == pytest.approx(expected, rel=.01)


def test_transmission_cursor_reads_a_real_bin_and_follows_settings(scene):
    from src.gimap.app.presentation.components.curve_plot_extras import readout_text

    page, _, image, first, second = scene
    page.import_paths([first, image])
    top = page.top_plot
    for settings, distance in ((first, .48), (second, .96)):
        if settings is second:
            assert page.import_paths([second])
        shown(page, distance)
        curve = page.view_model.state.analysis.reduction.curve("radial")
        index = np.nanargmax(curve.intensity)
        x = curve.x[index] + .2 * (curve.x[index + 1] - curve.x[index])
        text = readout_text(top, x, 0)
        assert f"q = {curve.x[index]:.6g} Å⁻¹" in text
        assert f"I = {curve.intensity[index]:.6g}" in text
        assert f"{curve.pixels[index]} pixels" in text
        assert readout_text(top, x, 99) == text
        top.log_x_check.setChecked(True)
        assert readout_text(top, np.log10(x), 2) == text
        top.log_x_check.setChecked(False)
    top.set_curves([("new", np.arange(1., 5.), np.arange(2., 6.))])
    assert "pixels" not in readout_text(top, 2, 0)


def test_second_settings_replace_geometry_without_replacing_the_local_profile(scene, tmp_path):
    page, profiles, image, first, second = scene
    page.add_paths([str(image)])
    _settle(page, lambda: page.view_model.state.analysis is not None)
    assert page.load_settings(first)
    shown(page, .48)
    original = profiles.find("Station")
    page.view_model.state.forced_shapes = ((240, 320),)
    assert page.import_paths([second])
    assert page.view_model.state.analysis is None and not page.top_plot.has_curves()
    assert page.export_curves(tmp_path / "old") is None
    assert not (tmp_path / "old").exists()
    shown(page, .96)
    assert page.view_model.state.forced_shapes == ()
    assert "B.json" in page.step_rail.detail("geometry")
    out = tmp_path / "export"
    assert page.export_curves(out)
    record = json.loads((out / "ring_analysis.json").read_text(encoding="utf-8"))
    assert record["geometry"]["distance_m"] == .96 and record["measurement"] == "transmission"
    assert record["settings_geometry_source"] == {"path": str(second.resolve()), "sha256": sha256(second.read_bytes()).hexdigest()}
    assert record["instrument_profile"]["source"] == "B"
    assert page.load_settings(second)
    shown(page, .96)
    assert len(profiles.load_all()) == 2 and profiles.find("Station") == original
    assert all(p.manual_only for p in profiles.load_all())
    assert profiles.match(detector_name=None, shape=(240, 320)) is None
    assert page.load_settings(first)
    shown(page, .48)


@pytest.mark.parametrize("together", [True, False])
def test_drop_setup_with_or_before_the_image(scene, together):
    page, _, image, first, second = scene
    if together:
        assert page.import_paths([image, second])
    else:
        assert page.import_paths([second])
        assert page.import_paths([image])
    shown(page, .96)
    assert list(page.view_model.state.files) == [image]
    assert not page.import_paths([first, second])
    assert "one Analyze settings" in page.status_text()
    assert not page.import_paths([image, first, second])
    assert not page.import_paths([image, first, image.with_suffix(".poni")])
    assert "either" in page.status_text()
    second.write_text("{", encoding="utf-8")
    assert not page.import_paths([second])
    shown(page, .96)


def test_profile_copy_is_not_reselected_when_a_fresh_session_starts(scene):
    page, profiles, _, first, second = scene
    assert page.load_settings(first) and page.load_settings(second)
    selected = page.view_model.state.profile_name
    assert profiles.find(selected).manual_only
    page._remember()
    prefs = page.view_model.settings.get_section("analyze")
    assert prefs.get("profile_name") is None and prefs.get("incidence_deg") is None
    context = _context(profiles, {"analyze": {**prefs, "profile_name": selected}})
    other = AnalyzePage(create_analyze_view_model(context))
    try:
        assert selected in other.view_model.profile_names()
        assert other.view_model.state.profile_name is None
        assert other.profile_combo.currentData() is None
    finally:
        other.dispose()
        other.close()


def test_explicit_transmission_stays_in_transmission_and_exports_the_manual_curve(scene, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog

    page, _, image, first, _ = scene
    page.import_paths([first, image])
    shown(page, .48)
    from src.gimap.features.analyze.application.export_record import fit_input_observation
    observation = fit_input_observation(page.view_model.state.analysis)
    assert observation["source"] == "radial_bins" and observation["measurement"] == "transmission"
    calls = []
    page.set_automatic_analysis(run=lambda: calls.append("auto"), find_geometry=lambda: None)
    assert page.tasks.wait(30)  # the numbers without a model, worked out in the background
    # Results in transmission: the numbers without a model when there are any, else the curves.
    expected = "results" if page.model_free_panel.report is not None else "curves"
    page.show_right("curves")
    page.right_tabs.activated.emit(page.right_tabs.findData("results"))
    assert page.current_right() == expected
    page.show_right("curves")
    page._step_chosen("results")
    assert page.current_right() == expected
    page.run_pipeline_button.click()  # SAXS: the automatic analysis runs (its own procedure), without asking αi
    assert calls == ["auto"] and page.view_model.state.mode == "transmission"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: pytest.fail("Export Curves asks for no folder"))
    page.export_current()
    assert (tmp_path / "gimap_analysis" / "ring_analysis.json").is_file()  # next to the data
    assert calls == ["auto"]


def test_existing_calibration_survives_collision_including_absolute_scale_bindings(scene):
    from dataclasses import replace
    from src.gimap.features.analyze.application import settings_from_record
    from src.gimap.shared.geometry.instrument_profile import scale_geometry

    page, profiles, _, first, second = scene
    original = settings_from_record(json.loads(first.read_text(encoding="utf-8"))).profile
    profiles.save(original)
    saved = settings_from_record(json.loads(second.read_text(encoding="utf-8")))
    profile = saved.profile
    reference = {
        "instrument_profile": profile.name, "instrument_geometry": scale_geometry(profile.geometry),
        "detector_shape": list(profile.detector_shape), "factor": 1.2, "sigma_factor": .01,
        "standard": "synthetic", "source_path": "standard.tif", "q_range_A_inv": [.01, .1],
        "date_utc": "2026-01-01",
    }
    norm = replace(saved.corrections.normalisation, standard_calibration=reference, absolute_factor=1.2, thickness_mm=.1)
    saved = replace(saved, profile=replace(profile, standard_calibration=reference),
                    corrections=replace(saved.corrections, normalisation=norm))
    for _ in range(2):
        page.view_model.apply_settings(saved)
        loaded = page.view_model.current_settings()
        assert loaded.profile.name != original.name and loaded.profile.manual_only
        assert loaded.profile.standard_calibration == loaded.corrections.normalisation.standard_calibration
        loaded.profile.check_scale_setup(loaded.profile.standard_calibration, profile.geometry, profile.detector_shape)
        assert reference["instrument_profile"] == original.name
        assert profiles.match(detector_name=None, shape=profile.detector_shape) == original
        assert len(profiles.load_all()) == 2


def test_newer_setup_or_failed_profile_save_keeps_existing_result(scene, monkeypatch):
    page, profiles, image, first, second = scene
    assert page.import_paths([first, image])
    shown(page, .48)
    old = page.view_model.state.analysis
    first.write_text(json.dumps({**json.loads(first.read_text(encoding="utf-8")), "version": 777}), encoding="utf-8")
    assert not page.import_paths([first])
    assert "not supported" in page.status_text()

    def fail(_profile):
        raise OSError("read-only storage")

    monkeypatch.setattr(profiles, "save", fail)
    assert not page.load_settings(second)
    assert "read-only" in page.status_text()
    assert page.view_model.state.analysis is old and page.view_model.state.profile_name == "Station"


@pytest.mark.parametrize("distance", [.48, .96])
def test_transmission_run_applies_pending_calibration_before_export(scene, tmp_path, monkeypatch, distance):
    from PyQt5.QtWidgets import QFileDialog
    from src.gimap.features.assistant.bootstrap import create_guided_analysis
    from src.gimap.shared.geometry.poni import format_poni
    from tests.test_guided_start import _attach
    from tests.test_assistant_gui import _wait

    page, profiles, image, _, _ = scene
    geometry = DetectorGeometry(100e-6, 100e-6, .48, 160.25, 120.625, 1.24, 0)
    adjacent = tmp_path / "geometry.poni"
    adjacent.write_text(format_poni(geometry, shape=(240, 320)), encoding="utf-8")
    guided = create_guided_analysis(_context(profiles), automation=page.automation, parent=page)
    _attach(page, guided)
    page.pending_calibration = guided.pending_calibration
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    page.choose_mode("transmission")
    page.add_paths([image])
    shown(page, .48)
    chosen = adjacent
    if distance != .48:
        chosen = tmp_path / "new.poni"
        chosen.write_text(format_poni(replace(geometry, distance_m=distance), shape=(240, 320)), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(chosen), ""))
    guided.choose_file.click()
    assert guided.pending_calibration() and page._cannot_export_curves()
    page._step_chosen("results")
    assert page.run_automatic()
    _wait(lambda: not guided._busy())
    assert guided.report["ok"] and guided.report["procedure"] == "transmission"
    assert all(item.get("option") != "incidence_deg" for item in guided.report["needs_attention"])
    assert not guided.pending_calibration()
    assert page.tasks.wait(30)
    shown(page, distance)
    assert not page._cannot_export_curves()
    output = tmp_path / "gimap_analysis"  # Export Curves: next to the data, no question
    page.export_current()
    record = json.loads((output / "ring_analysis.json").read_text(encoding="utf-8"))
    assert record["geometry"]["distance_m"] == pytest.approx(distance)
    rows = (line for line in (output / "ring_radial.csv").read_text(encoding="utf-8").splitlines() if not line.startswith("#"))
    assert next(rows).startswith("q (1/A)")
    data = np.loadtxt(rows, delimiter=",")
    curve = page.view_model.state.analysis.reduction.curve("radial")
    np.testing.assert_allclose(data[:, 0], curve.x)
    assert not guided.report.get("peaks") and not (guided.report.get("gisaxs") or {}).get("fit")
    guided.choose_file.click()  # the calibration the curves already use: nothing to apply
    assert not guided.pending_calibration()
    other = tmp_path / "other.poni"
    other.write_text(format_poni(replace(geometry, distance_m=.7), shape=(240, 320)), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(other), ""))
    guided.choose_file.click()
    assert guided.pending_calibration() and page._cannot_export_curves()


def test_an_unverified_poni_is_used_without_a_question_and_said_until_replaced(scene, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QMessageBox
    from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS, format_poni, read_poni
    from src.gimap.features.analyze.application.geometry_files import SiblingPoni

    page, profiles, image, _, _ = scene
    source = tmp_path / "geometry.poni"
    geometry = DetectorGeometry(100e-6, 100e-6, .48, 160.25, 120.625, 1.24, 0)
    source.write_text(format_poni(geometry, shape=(240, 320), comments=(UNVERIFIED_RINGS,)), encoding="utf-8")
    assert UNVERIFIED_RINGS in SiblingPoni()(image, (240, 320)).source  # beside the frame: used, and said
    monkeypatch.setattr(QMessageBox, "question", lambda *_: pytest.fail("no question for an unverified .poni"))
    page.choose_mode("transmission")
    page.add_paths([image])
    shown(page, .48)
    assert page.load_poni(str(source))
    shown(page, .48)
    analysis = page.view_model.state.analysis
    assert UNVERIFIED_RINGS in analysis.resolution.profile.source
    assert UNVERIFIED_RINGS in page.view_model.geometry_summary()  # one line in the Geometry step
    assert "Unverified calibration" in page.step_rail.detail("geometry")
    written = page.view_model.export(tmp_path / "out")
    record = json.loads(next(path for path in written if path.name.endswith("_analysis.json")).read_text(encoding="utf-8"))
    assert record["geometry_status"] == "unverified"
    saved = tmp_path / "copy.poni"
    page.export_poni(str(saved))
    assert read_poni(saved.read_text(encoding="utf-8")).insufficient_support


def test_transmission_full_ring_has_real_limits_adjustable_bins_and_export(scene, tmp_path, monkeypatch):
    page, _, image, first, _ = scene
    page.import_paths([first, image])
    shown(page, .48)
    page._step_chosen("cuts")
    state = page.view_model.state
    assert [row.key for row in page._region_rows] == ["full", "ring"]
    assert all(row.chi_range == (-180, 180) for row in page._region_rows)
    assert "-180" in page.region_list.item(0).text()
    assert "90°" in page.region_note_label.text() and "horizon" not in page.region_note_label.text()
    assert not page.region_add_in_plane_action.isVisible()
    assert "90°" in page.giwaxs_section.toggle_button.toolTip()
    assert page.giwaxs_section.isEnabled()
    if not page.giwaxs_section.is_expanded():
        page.giwaxs_section.toggle_button.click()
    assert page.bins_spin.isVisible() and page.bins_spin.isEnabled()
    assert page.box_check.isHidden() and page.box_grid.isHidden() and page.box_hint.isHidden()
    page.bins_spin.setValue(400)
    _settle(page, lambda: state.analysis is not None and
            state.analysis.reduction.markers["radial_bins"]["bins"] == 400, 8)
    radial = state.analysis.reduction.curve("radial")
    assert radial.pixels.sum() == np.count_nonzero(state.analysis.valid)
    assert radial.region["chi_deg"] == (-180, 180)
    assert radial.x_label.startswith("q ")
    assert len(radial.x) <= 400
    assert f"400 → {len(radial.x)}" in page.region_note_label.text()
    _outlines, rects = page.region_shapes(2)
    assert len(rects) == 1 and (rects[0][2], rects[0][4]) == (-180, 180)
    outlines, _ = page.region_shapes(1)
    assert len(outlines) == 1
    x, z, _ = outlines[0]
    q = page._region_rows[1].q_range[1]
    assert x[0] == pytest.approx(-q * np.sqrt(1 - (q * 1.24 / (4*np.pi))**2))
    assert z[0] == pytest.approx(0)
    page.export_current()
    record = json.loads((tmp_path / "gimap_analysis" / "ring_analysis.json").read_text(encoding="utf-8"))
    assert record["markers"]["radial_bins"]["bins"] == 400
    assert record["markers"]["radial_bins"]["chosen"] == "set"
    page.choose_mode("giwaxs")
    _settle(page, lambda: state.analysis is not None and state.analysis.kind == "giwaxs", 8)
    assert page._region_rows[0].chi_range == (-90, 90)
    assert page.region_add_in_plane_action.isVisible()
    assert not page.box_check.isHidden()
    assert "horizon" in page.region_note_label.text()


def test_transmission_azimuthal_sources_match_every_pixel_in_both_halves(scene):
    page, _, image, first, _ = scene
    page.import_paths([first, image])
    shown(page, .48)
    analysis = page.view_model.state.analysis
    ring = analysis.reduction.curve("azimuthal")
    masks = page.view_model.source_masks(analysis, ["azimuthal", "radial"])
    assert masks["azimuthal"].sum() == ring.pixels.sum()
    assert masks["azimuthal"][:, :150].any() and masks["azimuthal"][:, 170:].any()
    assert ring.region["chi_deg"] == (-180, 180)
    np.testing.assert_array_equal(masks["radial"], analysis.valid)


def test_transmission_horizontal_pair_has_separate_sources_and_survives_reload(scene, tmp_path, monkeypatch):
    page, _, image, first, _ = scene
    page.import_paths([first, image])
    shown(page, .48)
    page._step_chosen("cuts")
    state = page.view_model.state
    assert page.horizontal_pair.isVisible()
    from PyQt5.QtCore import Qt
    assert page.region_export_hint.isHidden()
    page.region_list.item(0).setCheckState(Qt.Unchecked)
    assert not page.region_export_hint.isHidden()
    for bad in ("180", "90", "nan", "-5", "1.25", "0"):
        page.horizontal_half.setText(bad)
        page.horizontal_pair_button.click()
        assert not state.giwaxs.regions
    page.horizontal_half.setText("12,0")
    page.horizontal_pair_button.click()
    _settle(page, lambda: state.analysis is not None and state.analysis.reduction.curve("region2") is not None, 8)
    analysis = state.analysis
    left, right = state.giwaxs.regions
    assert left.transmission and right.transmission
    assert left.chi_range == (168., 180.) and right.chi_range == (0., 12.)
    assert page.region_chi_center.value() == 180. and page.region_chi_half.value() == 12.
    masks = page.view_model.source_masks(analysis, ["region1", "region2"])
    y, x = np.indices(analysis.data.shape)
    dx, dz = x + .5 - 160.25, 120.625 - y - .5
    near = analysis.valid & (np.abs(dz) <= np.abs(dx) * np.tan(np.deg2rad(12.)))
    for key, expected in (("region1", near & (dx < 0)), ("region2", near & (dx > 0))):
        np.testing.assert_array_equal(masks[key], expected)
        assert np.any(expected & (dz > 0)) and np.any(expected & (dz < 0))
        for suffix in ("", "_chi"):
            curve = analysis.reduction.curve(key + suffix)
            assert curve.pixels.sum() == expected.sum()
            assert "right" in curve.region["chi_convention"]
    page.export_current()
    record = json.loads((tmp_path / "gimap_analysis" / "ring_analysis.json").read_text(encoding="utf-8"))
    saved = {item["key"]: item["region"] for item in record["curves"]}
    assert "radial" in saved
    assert saved["region1"]["chi_deg"] == [168., 180.]
    assert saved["region2"]["chi_deg"] == [0., 12.]
    target = tmp_path / "cuts.json"
    page.save_cuts(target)
    page.view_model.set_regions([])
    assert page.load_cuts(target)
    assert state.giwaxs.regions == (left, right)
    _settle(page)
    page.choose_mode("giwaxs")
    _settle(page, lambda: state.analysis is not None and state.analysis.kind == "giwaxs", 8)
    assert state.analysis.reduction.curve("region1") is None
    assert not any(row.key == "region1" for row in page._region_rows)
    assert page.horizontal_pair.isHidden()
    page.choose_mode("transmission")
    _settle(page, lambda: state.analysis is not None and state.analysis.kind == "transmission", 8)
    assert state.analysis.reduction.curve("region1").pixels.sum() == masks["region1"].sum()


def test_transmission_pick_and_edit_left_side(scene):
    page, _, image, first, _ = scene
    page.import_paths([first, image])
    shown(page, .48)
    state = page.view_model.state
    analysis = state.analysis
    q, chi = page.view_model.region_at_pixel(analysis, 82.4, 120.6)
    assert abs(chi) > 179
    pick = page.view_model.pick_region(analysis, "sector", q, chi, name="")
    assert pick.region.transmission and pick.region.chi_range[0] > 140.
    page._region_picked(pick)
    _settle(page, lambda: state.analysis is not None and state.analysis.reduction.curve("region1") is not None, 8)
    page.region_chi_center.setValue(180)
    page.region_chi_half.setValue(12)
    assert state.giwaxs.regions[0].chi_range == (168., 180.)
    assert state.giwaxs.regions[0].name == "Region 1"
    assert page.region_chi_center.value() == 180.


def test_scrolling_the_cut_controls_cannot_silently_change_the_extraction(scene):
    from PyQt5.QtCore import QPoint, QPointF, Qt
    from PyQt5.QtGui import QWheelEvent
    from PyQt5.QtWidgets import QApplication

    page, _, image, first, _ = scene
    page.import_paths([first, image])
    shown(page, .48)
    page._step_chosen("cuts")
    page.region_list.setCurrentRow(1)
    page.giwaxs_section.set_expanded(True)
    _app().processEvents()
    values = page.view_model.state.giwaxs
    for spin in (page.ring_q_center, page.ring_q_half, page.bins_spin):
        spin.setFocus()
        value = spin.value()
        point = spin.rect().center()
        QApplication.sendEvent(spin, QWheelEvent(
            QPointF(point), QPointF(spin.mapToGlobal(point)), QPoint(), QPoint(0, 120), Qt.NoButton,
            Qt.NoModifier, Qt.NoScrollPhase, False))
        assert spin.value() == value
    assert page.view_model.state.giwaxs == values

"""Desktop confirmation, stale results and export boundaries on public or synthetic inputs."""
import json
from pathlib import Path
import shutil

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QLabel

from src.gimap.app.presentation.i18n import tr
from src.gimap.features.assistant.application import PipelineOptions, StandardPipeline
from src.gimap.features.assistant.bootstrap import create_guided_analysis
from src.gimap.features.assistant.presentation.guided_inputs import ANGLE_KEPT_NOTE, applied_inputs, check_angle
from tests.test_assistant_gui import (
    AnalyzePage, AppContext, InMemoryInstrumentProfileRepository, InMemorySessionRepository,
    InMemorySettingsRepository, InMemoryUserPreferencesRepository, _app, _wait, create_analyze_view_model,
)
from tests.test_assistant_pipeline import POOR_AGBH, setup, touch
from tests.test_guided_start import _attach


@pytest.mark.parametrize("old_profile", [False, True])
def test_external_standard_and_symlink_wait_for_confirmation(tmp_path, old_profile):
    catalog, bench, calibrator = setup(tmp_path)
    external = touch(tmp_path / "beamtime" / "processed" / "other.poni", POOR_AGBH)
    if old_profile:
        status = bench.status
        bench.status = lambda: dict(status(), geometry={"resolved_by": "matched", "incidence_deg": .2},
                                    profile_source=f"automatic analysis: other.poni [{external}]")
    else:
        try:
            (bench.frame.parent / "link.poni").symlink_to(external)
        except OSError:
            pytest.skip("This account cannot create a symlink")
    options = PipelineOptions(energy_kev=10, incidence_deg=.2, confirm_external_calibration=True)
    report = StandardPipeline(catalog, options).run()
    assert not report["ok"] and not report["peaks"] and not calibrator.calls
    assert not any(step["tool"] in {"use_geometry", "calibrate_geometry", "fit_horizontal_cut"}
                   for step in report["steps"])
    candidates = next(i["candidates"] for i in report["needs_attention"] if "candidates" in i)
    assert candidates.count(str(external.resolve())) == 1
    assert any(p.endswith("AgBH_00001.tif") for p in candidates)


@pytest.mark.parametrize("old_profile", [False, True])
@pytest.mark.parametrize("geometry_only", [False, True])
def test_local_choices_pause_before_profile_or_fit(tmp_path, old_profile, geometry_only):
    catalog, bench, calibrator = setup(tmp_path)
    one = touch(bench.frame.parent / "north.poni", POOR_AGBH)
    two = touch(bench.frame.parent / "other" / "south.poni", POOR_AGBH.replace("0.025", "0.025025"))
    if old_profile:
        status = bench.status
        bench.status = lambda: dict(status(), geometry={"resolved_by": "matched", "incidence_deg": .2},
                                    profile_source=f"automatic analysis: north.poni [{one}]")
    options = PipelineOptions(energy_kev=10, incidence_deg=.2, confirm_external_calibration=True,
                              stop_after_geometry=geometry_only)
    report = StandardPipeline(catalog, options).run()
    assert not report["ok"] and not report["peaks"] and not calibrator.calls
    assert not any(step["tool"] in {"use_geometry", "calibrate_geometry", "fit_horizontal_cut", "set_incidence_angle"}
                   for step in report["steps"])
    point = next(i for i in report["needs_attention"] if i.get("candidate_reason") == "multiple_local")
    assert set(point["candidates"]) == {str(one.resolve()), str(two.resolve())}
    assert point["candidate_details"][str(two.resolve())]["distance_mm"] == pytest.approx(100)
    assert point["candidate_details"][str(two.resolve())]["beam_center_px"][1] == pytest.approx(250.25)


@pytest.mark.parametrize("explicit", [False, True])
def test_local_choice_explicit_or_command_line(tmp_path, explicit):
    catalog, bench, _ = setup(tmp_path)
    one = touch(bench.frame.parent / "north.poni", POOR_AGBH)
    touch(bench.frame.parent / "south.poni", POOR_AGBH)
    options = PipelineOptions(energy_kev=10, incidence_deg=.2, confirm_external_calibration=explicit,
                              calibration=str(one) if explicit else None)
    report = StandardPipeline(catalog, options).run()
    assert report["ok"]
    if explicit:
        assert report["geometry"]["source"] == one.name


def test_local_link_to_same_file_is_one_choice(tmp_path):
    catalog, bench, _ = setup(tmp_path)
    one = touch(bench.frame.parent / "first.poni", POOR_AGBH)
    try:
        (bench.frame.parent / "second.poni").symlink_to(one)
    except OSError:
        pytest.skip("This account cannot create a symlink")
    options = PipelineOptions(energy_kev=10, incidence_deg=.2, confirm_external_calibration=True)
    assert StandardPipeline(catalog, options).run()["ok"]


@pytest.mark.parametrize("given", [None, 10.0])
def test_two_energies_in_notes_require_an_explicit_answer(tmp_path, given):
    catalog, bench, _ = setup(tmp_path)
    path = touch(bench.frame.parent / "ready.poni", POOR_AGBH)
    options = PipelineOptions(energy_kev=given, incidence_deg=.2, confirm_external_calibration=True,
                              calibration=str(path), notes="Acquisition 10,00 keV after calibration at 12.3984 keV")
    report = StandardPipeline(catalog, options).run()
    if given:
        assert report["ok"] and bench.geometry["wavelength_angstrom"] == pytest.approx(1.2398419843320026)
    else:
        assert not report["ok"] and bench.geometry is None
        assert any(p["option"] == "energy_kev" for p in report["needs_attention"])
        assert not any(step["tool"] == "use_geometry" for step in report["steps"])


def test_acquisition_answer_rejects_bad_values_and_clears_previous_energy(monkeypatch, tmp_path):
    _app()
    from src.gimap.features.assistant.presentation.guided_analysis import GuidedAnalysis

    guided = GuidedAnalysis(lambda: None)
    guided._shown_path = str(tmp_path / "frame.tif")
    guided.notes_edit.setPlainText("Calibration 12.3984 keV, acquisition 10 keV")
    guided.questions.show_questions([dict(option="energy_kev")])
    field = guided.question_fields["energy_kev"]
    calls = []
    monkeypatch.setattr(guided, "_launch", lambda options, *_: calls.append(options.energy_kev))
    field.setText("10,00")
    guided.run()
    assert calls == [10]
    field.clear()
    assert guided.options().energy_kev is None
    for wrong in ("10..5", "nan", "inf", "0", "-2"):
        field.setText(wrong)
        guided.run()
        guided.find_geometry()
        assert calls == [10] and "keV" in guided._saying()
    field.setText("10.00")
    guided.find_geometry()
    assert calls == [10, 10]
    assert "10.00 keV" in guided.input_summary.text()


@pytest.mark.parametrize("manual", [True, False])
def test_replace_and_reset_keeps_the_folder_calibration_and_resets_the_angle(tmp_path, monkeypatch, manual):
    from hashlib import sha256
    from tests.test_assistant_gui import _write_frame
    from src.gimap.features.assistant.application.peak_export import peak_table_csv

    _app()
    first = _write_frame(tmp_path / "run_a.tif")
    second = Path(shutil.copy(first, tmp_path / "run_b.tif"))
    cal = touch(tmp_path / "north.poni", POOR_AGBH)
    other = touch(tmp_path / "south.poni", POOR_AGBH.replace("Distance: 0.1", "Distance: 0.13"))
    digest = sha256(cal.read_bytes()).hexdigest()
    profiles = InMemoryInstrumentProfileRepository([])
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(), instrument_profiles=profiles)
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.filesCleared.connect(guided.files_cleared)  # as the main window wires it: Replace forgets the answers
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([first])
        assert page.tasks.wait(60)
        if manual:
            assert page.load_poni(str(cal))
            assert page.tasks.wait(60)
            assert cal.name not in page._sample_choices()  # it goes with the folder it was confirmed for
            cal.write_bytes(other.read_bytes())  # the selected snapshot must retain its original fingerprint
        else:
            guided._answers["calibration"] = str(cal)
            guided._input_changed()
        page.incidence_spin.setValue(.16)
        page.commit_pending_incidence()
        assert page.tasks.wait(60)
        page.incidence_lock_check.setChecked(True)
        assert page.view_model.state.incidence_locked
        guided.run()
        _wait(lambda: not guided._busy())
        r = guided.report
        assert r["ok"] and r["geometry"]["distance_mm"] == pytest.approx(100)
        assert r["inputs"]["calibration"]["sha256"] == digest
        assert digest in peak_table_csv(r) and r["peaks"]
        assert digest[:10] in applied_inputs(r) and f"{tmp_path.name[-9:]}/" in applied_inputs(r)
        assert str(cal.resolve()) in guided._status()["geometry"]["poni_reference"]["path"]
        assert str(cal.resolve()) in guided.input_summary.toolTip()
        summary = guided.results.findChild(QLabel, "guidedAppliedInputs")
        assert summary is not None and digest in summary.toolTip()
        assert page.view_model.state.analysis.resolution.profile.poni_reference["sha256"] == digest
        monkeypatch.setattr(page, "ask_replace_or_add", lambda _paths: "reset")
        page.import_paths([second])
        assert page.tasks.wait(60)
        _wait(lambda: page.view_model.current_path == second and not page.tasks.is_busy())
        # The same folder keeps the calibration confirmed for it; the angle and its lock are reset.
        assert page.view_model.state.analysis.geometry.distance_m == pytest.approx(.1)
        assert not page.view_model.state.incidence_locked
        assert not page.view_model.state.incidence_deg and not guided.report
        assert not guided.options().calibration and not guided.options().incidence_deg
        saved = profiles.load_all()
        guided.run()
        _wait(lambda: not guided._busy())
        r = guided.report
        if manual:  # the calibration loaded for this folder, as it was loaded (north.poni was rewritten since)
            assert r["ok"] and r["geometry"]["distance_mm"] == pytest.approx(100)
            return
        assert not r["ok"] and not r["peaks"] and not any(r["geometry"].values())
        assert profiles.load_all() == saved and len(saved) == 1
        box = guided.questions.findChild(QComboBox, "guidedCandidates")
        index = box.findData(str(other.resolve()))
        assert index > 0
        box.setCurrentIndex(index)
        box.activated.emit(index)
        guided.run()
        _wait(lambda: not guided._busy())
        r = guided.report
        assert r["ok"] and r["geometry"]["distance_mm"] == pytest.approx(130)
        assert r["inputs"]["calibration"]["sha256"] == sha256(other.read_bytes()).hexdigest()
        assert digest not in peak_table_csv(r)
    finally:
        page.dispose()
        page.close()


def test_unknown_incidence_warns_on_screen_and_in_exports_without_relabeling_real_zero(tmp_path, monkeypatch):
    from dataclasses import replace

    from src.gimap.features.analyze.presentation.bindings import workspace as workspace_binding
    from tests.test_assistant_gui import _write_frame

    _app()
    toasts = []
    monkeypatch.setattr(workspace_binding, "show_toast", lambda _parent, text, **options: toasts.append(options))
    image = _write_frame(tmp_path / "film.tif")
    touch(tmp_path / "beam.poni", POOR_AGBH)
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(),
                         instrument_profiles=InMemoryInstrumentProfileRepository([]))
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([image])
        assert page.tasks.wait(60)
        state = page.view_model.state
        assert state.analysis.incidence_preview and page.automation().status()["incidence_preview"]
        assert not replace(state.analysis, metadata={"incidence_deg": 0.}).incidence_preview
        assert not replace(state.analysis, kind="transmission").incidence_preview
        page.results_prompt.refresh()
        card = page.results_panel_empty
        assert "preview" in card.title_label.text() and "Export saves" in card.message_label.text()
        assert "preview at 0°" in guided.input_summary.text()

        def exported(folder, preview):
            paths = page.export_curves(tmp_path / folder)
            record = json.loads(next(p for p in paths if p.name.endswith("_analysis.json")).read_text(encoding="utf-8"))
            assert record["geometry_resolution"]["incidence_preview"] is preview
            assert (page.status_level() == "warning") is preview
            assert (toasts[-1]["timeout_ms"] == 0) is preview  # the warning about 0° stays until it is closed
            tables = [path for path in paths if path.suffix in (".csv", ".dat")]
            assert tables
            for table in tables:
                assert ("PREVIEW: incidence unknown" in table.read_text(encoding="utf-8")) is preview
            return record

        initial = exported("initial", True)
        assert initial["geometry_resolution"]["nominal_incidence_source"] == "missing"
        page.incidence_spin.setValue(.123)
        page.commit_pending_incidence()
        assert page.tasks.wait(60)
        assert not state.analysis.incidence_preview
        page.results_prompt.refresh()
        assert "Curves ready" in card.title_label.text()
        assert "Entered" in guided.input_summary.text() and "unknown" not in guided.input_summary.text()
        record = exported("entered", False)
        assert record["geometry_resolution"]["nominal_incidence_source"] == "entered"
        assert record["geometry"]["incidence_deg"] == .123
        # A typed 0 is no angle given (0° is not a measured grazing angle): back to the preview, never "entered 0°".
        page.incidence_spin.setValue(0.)
        page.commit_pending_incidence()
        assert page.tasks.wait(60)
        assert state.analysis.incidence_preview and state.incidence_deg is None
        record = exported("typed_zero", True)
        assert record["geometry_resolution"]["nominal_incidence_source"] == "missing"
    finally:
        page.dispose()
        page.close()


def test_switch_poni_folders_keeps_and_marks_the_angle_and_hides_previous_curves(tmp_path):
    from tests.test_assistant_gui import _write_frame

    _app()
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    image = _write_frame(first / "one.tif")
    repeat = Path(shutil.copy(image, first / "two.tif"))
    other = Path(shutil.copy(image, second / "three.tif"))
    touch(first / "beam.poni", POOR_AGBH)
    touch(second / "beam.poni", POOR_AGBH.replace("Distance: 0.1", "Distance: 0.13"))
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(),
                         instrument_profiles=InMemoryInstrumentProfileRepository([]))
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.fileChanging.connect(guided.file_changing)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([image, repeat, other])
        assert page.tasks.wait(60)
        state = page.view_model.state
        assert state.analysis.path == image
        shown = []
        page.analysisShown.connect(lambda frame: shown.append((frame.path, frame.geometry.incidence_deg)))

        def use(angle):
            page.incidence_spin.setValue(angle)
            page.commit_pending_incidence()
            assert page.tasks.wait(60)
            page.incidence_lock_check.setChecked(True)
            assert page.tasks.wait(60)
            assert state.incidence_locked and state.analysis.geometry.incidence_deg == angle

        use(.16)
        project = page.project_state()
        page.show_frame(state.files.index(repeat), 0)
        assert page.tasks.wait(60)
        assert state.analysis.path == repeat and state.incidence_locked and state.incidence_deg == .16
        for path, distance, angle in ((other, 130, .16), (image, 100, .075)):
            shown.clear()
            page.show_frame(state.files.index(path), 0)
            assert state.analysis is None and not page.canvas_save_button.isEnabled() and not page.fit_button.isEnabled()
            assert not page._plot_keys["top"] and guided.inputs.isHidden()
            assert page.tasks.wait(60)
            # The αi set by hand stays in another folder, marked beside the field until kept or replaced.
            assert state.incidence_deg == angle and state.incidence_locked
            assert not page.incidence_note_label.isHidden()
            assert shown == [(path, angle)]
            assert state.analysis.geometry.distance_m * 1000 == pytest.approx(distance)
            assert page.canvas_save_button.isEnabled() and state.analysis.reduction is not None
            if path == other:
                use(.075)
        page.show_frame(state.files.index(other), 0)
        assert page.tasks.wait(60)
        page.apply_project_state(project)
        assert page.tasks.wait(60)
        restored = page.view_model.state
        assert restored.analysis.path == image
        assert restored.incidence_deg == .16 and restored.incidence_locked
    finally:
        page.dispose()
        page.close()


def test_changed_poni_text_expires_the_report_even_for_identical_geometry(tmp_path):
    from tests.test_assistant_gui import _write_frame

    _app()
    image = _write_frame(tmp_path / "frame.tif")
    cal = touch(tmp_path / ("calibration_" + "abcdefgh" * 10 + "_01.poni"), POOR_AGBH)
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(),
                         instrument_profiles=InMemoryInstrumentProfileRepository([]))
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.fileChanging.connect(guided.file_changing)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([image])
        assert page.tasks.wait(60)
        before = page.view_model.state.analysis.geometry
        assert before
        assert cal.name not in guided.input_summary.text() and "_01.poni" in guided.input_summary.text()
        assert str(cal.resolve()) in guided.input_summary.toolTip()
        assert "SHA-256" in guided.input_summary.toolTip()
        report = {"frame": str(image), "ok": True}
        guided.report = report
        guided._keep(report, None)
        page.run_analysis()
        assert page.tasks.wait(60) and guided.report is report
        cal.write_text(POOR_AGBH + "\n# second acquisition\n", encoding="utf-8")
        page.run_analysis()
        assert page.tasks.wait(60)
        assert page.view_model.state.analysis.geometry == before
        assert guided._expired and not guided.report
    finally:
        page.dispose()
        page.close()


def test_restarting_does_not_pin_a_previous_poni_but_its_folder_still_takes_it(tmp_path):
    """The calibration file loaded for a folder is not picked again after a restart: it is matched for the frames
    of the folder it was confirmed for (``ResolveGeometry``), and the αi set by hand stays."""
    from tests.test_assistant_gui import _write_frame
    from src.gimap.features.analyze.presentation.preferences import AnalyzePreferences, save_preferences

    _app()
    first = _write_frame(tmp_path / "run_a.tif")
    second = Path(shutil.copy(first, tmp_path / "run_b.tif"))
    cal = touch(tmp_path / "north.poni", POOR_AGBH)
    touch(tmp_path / "south.poni", POOR_AGBH.replace("Distance: 0.1", "Distance: 0.13"))
    profiles = InMemoryInstrumentProfileRepository([])
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(), instrument_profiles=profiles)
    page = AnalyzePage(create_analyze_view_model(context))
    try:
        page.add_paths([first])
        assert page.tasks.wait(60)
        assert page.load_poni(str(cal)) and page.tasks.wait(60)
        name = page.view_model.state.profile_name
        assert name
        page.view_model.set_incidence(.16)
        page._remember()
        current = context.settings.get_section("analyze")
    finally:
        page.dispose()
        page.close()
    assert not current.get("profile_name") and current.get("incidence_deg") == .16
    # Also restore the settings produced by older versions (they pinned the file's profile).
    save_preferences(context.settings, AnalyzePreferences(profile_name=name, incidence_profile=name, incidence_deg=.16))
    page = AnalyzePage(create_analyze_view_model(context))
    try:
        page.add_paths([second])
        assert page.tasks.wait(60)
        state = page.view_model.state
        assert state.profile_name is None and page.profile_combo.findData(name) > 0
        assert state.analysis.resolution.how == "matched" and state.analysis.resolution.profile.name == name
        assert state.incidence_deg == .16 and state.analysis.geometry.incidence_deg == pytest.approx(.16)
    finally:
        page.dispose()
        page.close()


def test_changed_energy_preserves_both_pixel_axes_and_requires_fresh_confirmation(tmp_path):
    from tests.test_assistant_gui import _context, _write_frame

    _app()
    frame = _write_frame(tmp_path / "film.tif")
    source = POOR_AGBH.replace('"pixel1": 0.0001,', '"pixel1": 0.000125,').replace("Distance: 0.1", "Distance: 0.100027")
    cal = touch(tmp_path / "beam.poni", source)
    original = cal.read_bytes()
    context = _context(tmp_path)
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.add_paths([frame])
        assert page.tasks.wait(60)
        notes = "Calibration beam.poni at 12.3984 keV. Acquisition at 10 keV, alpha_i = 0.2 deg."
        page.pending_calibration = guided.pending_calibration
        guided.notes_edit.setPlainText(notes)
        guided.find_geometry()
        _wait(lambda: not guided._busy())
        assert not guided.report["ok"] and page._cannot_export_curves()
        assert "Check the acquisition" in guided.notes_found.text()
        guided.question_fields["energy_kev"].setText("10,00")
        guided.find_geometry()
        _wait(lambda: not guided._busy())
        assert guided.report["ok"]
        assert guided.report["calibration"]["wavelength_angstrom"] == pytest.approx(1)
        g = page.view_model.state.analysis.geometry
        assert [g.pixel_size_x_m, g.pixel_size_y_m, g.distance_m, g.wavelength_angstrom] == pytest.approx(
            [.0001, .000125, .100027, 1.2398419843320025], abs=1.e-11)
        assert "1.239842" in guided.notes_found.text() and "Check the acquisition" not in guided.notes_found.text()
        guided.notes_edit.setPlainText(notes.replace("10 keV", "11 keV"))
        assert not guided.report and guided.options().energy_kev is None
        assert page._cannot_export_curves()
        guided.find_geometry()
        _wait(lambda: not guided._busy())
        assert not guided.report["ok"] and not guided.question_fields["energy_kev"].text()
        assert "Check the acquisition" in guided.notes_found.text()
        assert cal.read_bytes() == original
    finally:
        page.dispose()
        page.close()


def test_two_calibrations_in_notes_are_not_a_choice(tmp_path):
    catalog, bench, _ = setup(tmp_path)
    touch(bench.frame.parent / "north.poni", POOR_AGBH)
    touch(bench.frame.parent / "south.poni", POOR_AGBH.replace("Distance: 0.1", "Distance: 0.13"))
    options = PipelineOptions(energy_kev=10, incidence_deg=.2, confirm_external_calibration=True,
                              notes="Distance unknown. Compare north.poni and south.poni")
    report = StandardPipeline(catalog, options).run()
    assert not report["ok"] and bench.geometry is None
    choices = next(i["candidates"] for i in report["needs_attention"] if i.get("candidates"))
    assert sorted(Path(s).name for s in choices) == ["north.poni", "south.poni"]


@pytest.mark.parametrize("notes", ["", "calibration other.poni"])
def test_wrong_explicit_selection_does_not_fall_back(tmp_path, notes):
    catalog, bench, calibrator = setup(tmp_path)
    touch(bench.frame.parent / "other.poni", POOR_AGBH)
    options = PipelineOptions(energy_kev=10, calibration=str(tmp_path / "absent.poni"),
                              confirm_external_calibration=True, notes=notes)
    report = StandardPipeline(catalog, options).run()
    assert not report["ok"] and not calibrator.calls and bench.geometry is None


def test_xeuss_distance_visible_before_run_and_profile_angle_separate_from_frame(tmp_path, monkeypatch):
    _app()
    folder = Path(__file__).parent / "data/external/giwaxs_xeuss_pbte"
    path = Path(shutil.copy(next(folder.glob("PbTe*.edf")), tmp_path))
    shutil.copy(next(folder.glob("*.poni")), tmp_path)
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(),
                         instrument_profiles=InMemoryInstrumentProfileRepository([]))
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([path])
        assert page.tasks.wait(60)
        page.incidence_spin.setValue(.235)
        page.commit_pending_incidence()
        assert page.tasks.wait(60)
        guided._refresh_inputs()
        text = guided.input_summary.text()
        assert "147.6 mm" in text and "370 mm" in text and "0.235" in text
        assert page.sources_button.text() == "Sources"
        page._enter_geometry()
        editor = page._geometry_dialog
        assert editor.incidence_spin.value() == 0
        assert editor.frame_incidence_label.text() == "This frame αi = 0.235°"
        editor.incidence_spin.setValue(.4)
        assert editor.frame_incidence_label.text() == "This frame αi = 0.235°"
        assert page.view_model.state.analysis.geometry.incidence_deg == .235
        from src.gimap.app.presentation.i18n import apply_language, current_language
        previous = current_language()
        try:
            apply_language("zh", [page])
            assert "波长来自" in editor.wavelength_source_label.text()
            assert editor.frame_incidence_label.text() == "本帧 αi = 0.235°"
            apply_language("en", [page])
            assert editor.distance_spin.suffix().strip() == "mm"
            assert editor.wavelength_source_label.text().startswith("Wavelength from ")
        finally:
            apply_language(previous, [page])
        status = guided._status()
        monkeypatch.setattr(guided, "_status", lambda: dict(status, header={"distance_mm": 148}))
        guided._refresh_inputs()
        assert "370 mm" not in guided.input_summary.text()
    finally:
        page.dispose()
        page.close()


@pytest.mark.parametrize("local", [False, True])
def test_public_galaxi_does_not_use_p08_then_accepts_chosen_calibration(tmp_path, local):
    _app()
    public = Path(__file__).parent / "data/external"
    root = tmp_path / "public" / "examples"
    for folder in ("film", "shared", "other"):
        (root / folder).mkdir(parents=True)
    frame = Path(shutil.copy(public / "gisaxs_galaxi/galaxi_data.tif", root / "film"))
    wrong = Path(shutil.copy(public / "giwaxs_p08_mapi/LaB6_2021_12_DESY_P08.poni", root / ("film" if local else "other")))
    correct = Path(shutil.copy(public / "gisaxs_galaxi/galaxi_bornagain.poni", root / ("film" if local else "shared")))
    profiles = InMemoryInstrumentProfileRepository([])
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(), instrument_profiles=profiles)
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.add_paths([frame])
        assert page.tasks.wait(60)
        guided.run()
        _wait(lambda: not guided._busy())
        assert not guided.report["ok"] and not guided.report["peaks"] and not profiles.load_all()
        box = guided.questions.findChild(QComboBox, "guidedCandidates")
        assert box.currentData() == "" and box.findData(str(wrong.resolve())) > 0
        assert guided.controls.layout().indexOf(guided.questions) == 0
        assert guided.again_button.text() == "Apply and Run Analysis"
        index = box.findData(str(correct.resolve()))
        assert index > 0
        if local:
            assert "mm" in box.itemText(index) and "Å" in box.itemText(index)
            assert "px" in box.itemData(index, Qt.ToolTipRole)
            assert any("Several calibrations" in w.text() for w in guided.results.findChildren(QLabel))
        box.setCurrentIndex(index)
        box.activated.emit(index)
        assert correct.name in guided.input_summary.text()
        assert "Run to apply" in guided.input_summary.text()
        page.pending_calibration = guided.pending_calibration
        assert page._cannot_export_curves()
        guided.find_geometry()
        assert guided.report is None and guided.results.isHidden()
        _wait(lambda: not guided._busy())
        assert guided.report["ok"] and guided.report["geometry"]["source"] == correct.name
        assert len(profiles.load_all()) == 1 and correct.name in profiles.load_all()[0].source
        assert not guided.pending_calibration()
        assert guided.controls.layout().indexOf(guided.questions) > 0
        guided._answers["calibration"] = str(wrong)
        guided._input_changed()
        assert guided.pending_calibration() and "Run to apply" in guided.input_summary.text()
        assert guided.report is None and page._cannot_export_curves()
        assert page.export_curves(tmp_path / "changed") is None
        assert not (tmp_path / "changed").exists()
        called = []
        page._send_to_fitting = lambda *args: called.append(args)
        page._confirm_fit_cut = lambda: called.append("confirm")
        page.send_to_fitting()
        assert not called
        guided.frame_shown(str(wrong.with_suffix(".tif")))
        if local:  # another frame of the same folder keeps the folder's answer
            assert guided.options().calibration == str(wrong) and guided.pending_calibration()
        else:  # another folder: nothing is used unseen
            assert guided.options().calibration is None and not guided.pending_calibration()
    finally:
        page.dispose()


def test_expired_on_edit_no_resurrection_after_failure(tmp_path):
    _app()
    from src.gimap.features.assistant.presentation.guided_analysis import GuidedAnalysis

    frame = str(tmp_path / "sample.tif")
    guided = GuidedAnalysis(lambda: None)
    report = dict(ok=True, frame=frame, procedure="giwaxs", geometry={"incidence_deg": .075},
                  incidence_measurement=dict(deg=.501, error_deg=.012, decision="user_override", reference_deg=.075))
    guided._finished(report)
    text = guided.results.findChild(QLabel, "guidedAppliedInputs")
    assert ".075" in text.text() and ".501" in text.text() and "kept" in text.text()
    assert not check_angle(report)  # kept by request: said, not asked again
    guided.notes_edit.setPlainText("alpha_i = 0.3 deg")
    assert guided.report is None and guided.results.isHidden() and not guided.results.actions_enabled
    guided._failed("test failure")
    guided.frame_shown(frame + "2")
    guided.frame_shown(frame)
    assert not guided.report and not guided._for_this_frame() and not guided._reports


def test_an_angle_kept_by_request_against_the_frame_is_said_and_not_asked():
    """Keep entered αi while the frame differs by more than 3σ: one line says both values and the feature; the
    Results step is not left on Review αi, and the record still holds the comparison."""
    from src.gimap.features.assistant.presentation.guided_results import automatic_outcome

    spot = {"deg": .501, "error_deg": .012}
    measurement = dict(spot, decision="user_override", reference_deg=.075, reference_source="entered",
                       used_estimators=["specular"], specular=spot)
    report = dict(ok=True, frame="sample.tif", procedure="giwaxs", geometry={"incidence_deg": .075},
                  incidence_measurement=measurement, peaks=[], rings=[])
    assert applied_inputs(report).splitlines()[-1] == (
        "Entered αi 0.075° kept · frame suggests 0.501 ± 0.012° (specular-like spot only)")
    assert not check_angle(report) and automatic_outcome(report)[1] != "Done · Review αi"
    one_feature = dict(report, geometry={"incidence_deg": .075},
                       incidence_measurement=dict(measurement, decision="uncorroborated"))
    assert check_angle(one_feature) and automatic_outcome(one_feature) == ("warn", "Done · Review αi")
    assert applied_inputs(one_feature).splitlines()[-1].startswith(
        "Entered αi 0.075° kept · frame suggests 0.501 ± 0.012° (specular-like spot only) · Review αi")


def test_applied_wavelength_is_distinct_from_the_original_file():
    report = {"calibration": {"wavelength_angstrom": 1.},
              "geometry": {"wavelength_A": 1.2398419843320025, "incidence_deg": .2}}
    text = applied_inputs(report)
    assert "Calibration λ 1 Å · Used λ 1.239842 Å" in text
    assert text.splitlines()[-1].startswith("Used αi")
    report["geometry"]["wavelength_A"] = 1.
    assert "Used λ" not in applied_inputs(report)


def test_matched_profile_is_not_evidence_a_calibration_file_was_reloaded():
    geometry = dict(instrument_profile="Example", profile_source="automatic analysis: example.poni [/test/example.poni]",
                    source="instrument profile 'Example'", resolved_by="matched", incidence_deg=.25)
    summary = applied_inputs(dict(geometry=geometry))
    assert "Saved profile" in summary and "no calibration file read" in summary and "example.poni" not in summary
    geometry["source"] = "example.poni"
    assert "Calibration · example.poni" in applied_inputs(dict(geometry=geometry))


def test_a_profile_calibrated_in_gimap_names_its_standard_and_date():
    """“its stored values (no calibration file read)” for a profile Geometry Calibration saved was read as “your
    calibration was not used”: such a profile has no file, and the line now says what it was calibrated on."""
    geometry = dict(instrument_profile="Pilatus 1M 1043×981", source="instrument profile 'Pilatus 1M 1043×981'",
                    resolved_by="matched", calibrated_in_gimap={"standard": "Silver behenate (AgBH)", "rings": 5,
                                                                "date": "2026-03-01"})
    summary = applied_inputs(dict(geometry=geometry))
    assert ("Saved profile · Pilatus 1M 1043×981 · calibrated in GIMaP with silver behenate (AgBH) on 2026-03-01"
            in summary)
    assert "no calibration file read" not in summary
    from src.gimap.app.presentation.i18n import apply_language, current_language

    _app()
    language = current_language()
    try:
        apply_language("zh")
        assert "2026-03-01 在 GIMaP 中用 山嵛酸银（AgBH） 标定" in applied_inputs(dict(geometry=geometry))
    finally:
        apply_language(language)


def test_reference_angle_explains_the_choice_only_before_an_unlocked_run():
    from src.gimap.app.presentation.i18n import apply_language, current_language
    from src.gimap.features.assistant.presentation.guided_inputs import reference_angle

    _app()
    language = current_language()
    try:
        apply_language("en")
        status = {"incidence_override": .12}
        before = reference_angle(status, "", None, before_run=True)
        assert "0.12°" in before and "keeps this αi unless two features of the frame (the specular spot" in before
        assert "two features" not in reference_angle(status, "", None)
        assert "two features" not in reference_angle(dict(status, incidence_locked=True), "", None, before_run=True)
        assert "unknown" in reference_angle({}, "", None, before_run=True)
        apply_language("zh")
        hint = reference_angle({}, "alpha_i = 0.08 deg", None, before_run=True)
        assert "0.08°" in hint and "运行自动分析会保留此 αi" in hint and "两个特征（镜面反射点" in hint
    finally:
        apply_language(language)


@pytest.mark.parametrize("language", ["en", "zh"])
def test_locking_the_entered_angle_keeps_the_step_rail_in_place(monkeypatch, tmp_path, language):
    from src.gimap.app.presentation.i18n import apply_language, current_language
    from src.gimap.features.assistant.presentation.guided_analysis import GuidedAnalysis

    app = _app()
    original = current_language()
    guided = GuidedAnalysis(lambda: None)
    status = {"incidence_override": .12, "measurement": "giwaxs", "geometry": {"incidence_deg": .12}}
    monkeypatch.setattr(guided, "_status", lambda: status)
    guided._shown_path = str(tmp_path / "frame.tif")
    try:
        apply_language(language, [guided.inputs])
        guided._refresh_inputs()
        app.processEvents()
        # Before a run, one line says what Run Analysis does: it finds the peaks and keeps αi unless the frame
        # contradicts it twice; Keep entered αi has the whole rule in its tooltip.
        assert ("finds the peaks and keeps this αi" if language == "en" else "运行自动分析会寻峰") in guided.input_summary.text()
        assert ("尚未寻峰" if language == "zh" else "Peak search has not run") not in guided.input_summary.text()
        assert ("only if two features" if language == "en" else "两个特征各自") in guided.keep_angle.toolTip()
        assert not guided.keep_angle.isHidden() and not guided.keep_angle.isChecked()
        layout = guided.inputs.layout()
        heights = [layout.heightForWidth(width) for width in (740, 1040)]
        assert all(h > 0 for h in heights)
        status["incidence_locked"] = True
        guided._refresh_inputs()
        app.processEvents()
        assert ("Keep entered αi" if language == "en" else "保留输入的 αi") in guided.input_summary.text()
        assert ("尚未寻峰" if language == "zh" else "Peak search has not run") in guided.input_summary.text()
        assert guided.keep_angle.isChecked()
        assert [layout.heightForWidth(width) for width in (740, 1040)] == heights
        # Ticked or unticked in the Geometry step: the box follows at once and stays so, whatever the last run had.
        page_box = [False]
        guided.angle_kept = lambda: page_box[0]
        guided.show_angle_kept(False)
        guided._refresh_inputs()
        assert not guided.keep_angle.isChecked()
        page_box[0] = True
        guided.show_angle_kept(True)
        status["incidence_locked"] = False  # (the last run's request)
        guided._refresh_inputs()
        assert guided.keep_angle.isChecked()
        # Results that asked about the frame's αi: ticking says the point is answered and the results stand.
        shown, guided.report = guided.report, {"ok": True, "needs_attention": [{"item": "frame estimate of αi"}]}
        guided._for_this_frame = lambda: True  # (results of the frame shown)
        guided.show_angle_kept(True)
        assert guided.status_label.text() == tr(ANGLE_KEPT_NOTE)
        # Expired results (or another frame's) are not said to stand.
        guided.status_label.setText("")
        guided._expired = True
        guided.show_angle_kept(True)
        assert guided.status_label.text() != tr(ANGLE_KEPT_NOTE)
        guided._expired = False
        del guided._for_this_frame
        guided.report = shown
        guided.angle_kept = None
        status["mode"] = "transmission"
        guided._refresh_inputs()
        assert ("Radial q" if language == "en" else "径向 q") in guided.input_summary.text()
        assert guided.edit_angle.isHidden() and guided.keep_angle.isHidden()
        status["mode"] = "gisaxs"
        guided._refresh_inputs()
        assert not guided.edit_angle.isHidden()
    finally:
        guided.inputs.close()
        apply_language(original)


def test_a_stop_before_the_fit_keeps_the_shape_and_substrate_fields():
    """The particle shape and substrate typed before a run that was stopped before its fit stayed in the answers but
    their fields went, so they could not be checked or changed: they stay, with why."""
    _app()
    from src.gimap.features.assistant.presentation.guided_analysis import KEPT_STOPPED, GuidedAnalysis

    guided = GuidedAnalysis(lambda: None)
    guided.questions.show_questions([dict(option="particle_shape"), dict(option="substrate")])
    guided._answers = {"particle_shape": "sphere", "substrate": "Si"}
    guided._show_questions([], {"stopped": True, "procedure": "gisaxs"})
    assert {"particle_shape", "substrate"} <= set(guided.question_fields)
    guided._show_questions([], {"ok": True, "procedure": "giwaxs"})  # a finished run asks what it asks
    assert "particle_shape" not in guided.question_fields
    assert KEPT_STOPPED.endswith("uses it.")


def test_keep_entered_angle_answers_the_point_in_results_and_the_results_step(monkeypatch, tmp_path):
    """Ticked after a run that asked about the frame's αi (the entered angle was kept, so nothing changes): the point
    leaves To check, αi reads kept by request and the Results step no longer asks to review αi, until unticked. The
    report (what Save Report writes) keeps what the run said until a new run records the choice."""
    from src.gimap.features.assistant.presentation.guided_analysis import GuidedAnalysis
    from src.gimap.features.assistant.presentation.guided_inputs import angle_kept_view
    from src.gimap.features.assistant.presentation.guided_outcome import automatic_outcome

    app = _app()
    guided = GuidedAnalysis(lambda: None)
    monkeypatch.setattr(guided, "_status", lambda: {"measurement": "giwaxs", "geometry": {"incidence_deg": .075}})
    guided._shown_path = str(tmp_path / "frame.tif")
    point = {"item": "frame estimate of αi", "why": "It rests on one feature.", "hint": "Review αi."}
    other = {"item": "refraction", "why": "q_z is not corrected.", "hint": ""}
    report = {"ok": True, "procedure": "giwaxs", "needs_attention": [point, other], "geometry": {"incidence_deg": .075},
              "incidence_measurement": {"decision": "uncorroborated", "deg": .501, "error_deg": .012,
                                        "reference_deg": .075, "method": "specular"}}
    assert automatic_outcome(report)[1] == tr("Done · Review αi")
    outcomes = []
    guided.outcomeTranslated.connect(lambda state, text: outcomes.append(text))
    guided.report = report
    guided._for_this_frame = lambda: True
    try:
        guided.show_angle_kept(True)
        app.processEvents()
        shown = guided.results.report
        assert [item["item"] for item in shown["needs_attention"]] == ["refraction"]
        assert shown["incidence_measurement"]["decision"] == "user_override"
        assert outcomes and outcomes[-1] != tr("Done · Review αi")
        assert guided.status_label.text() == tr(ANGLE_KEPT_NOTE)
        assert report["needs_attention"] == [point, other]  # (the run's report itself is not changed)
        assert angle_kept_view(report) == shown
        guided.show_angle_kept(False)
        app.processEvents()
        assert guided.results.report is report and outcomes[-1] == tr("Done · Review αi")
    finally:
        del guided._for_this_frame
        guided.results.hide()

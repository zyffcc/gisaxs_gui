"""The roll shown in Analyze survives file export, session restore and asynchronous measurement."""

from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

from src.gimap.app.presentation.i18n import apply_language
from src.gimap.features.analyze.application import analysis_metadata, read_poni_file, settings_from_record, settings_record
from src.gimap.features.analyze.presentation.bindings import sample_roll
from src.gimap.shared.geometry.sample_roll import RollEstimate, RollMeasurement
from tests.test_analyze_geometry_adjustment import page  # noqa: F401  (workspace with two memory-backed sources)


def _incidence(*features):
    """A frame estimate of 0.50 ± 0.012° that two features each resolve (one feature: ``_incidence("specular")``)."""
    features = features or ("horizon", "specular")
    estimate = {"deg": 0.50, "error_deg": 0.012}
    record = dict(estimate, horizon=None, specular=None, yoneda=None, used_estimators=features,
                  method="combined" if len(features) > 1 else features[0])
    record.update({name: estimate for name in features})
    return SimpleNamespace(as_dict=lambda: dict(record))


@pytest.mark.parametrize(("value", "record", "expected"), [
    (.35, dict(deg=.35, error_deg=.013, decision="agreement"), "0.35"),
    (.35, dict(deg=.35, error_deg=.013, decision="user_override"), "0.35"),
    (.27, dict(deg=.35, error_deg=.013, decision="measured"), "0.27"),
    (.15, dict(deg=.15, error_deg=.072, origin="measured", significant=False), "0.150"),
    (.15, dict(deg=.15, error_deg=.072, origin="automatic", significant=False), "0.15"),
])
def test_only_an_applied_estimate_supplies_the_angle_precision(value, record, expected):
    from src.gimap.shared.numbers import applied_angle

    assert applied_angle(value, record) == expected


def test_measure_roll_on_worker_and_round_trip(page, monkeypatch, tmp_path):
    main = get_ident()
    result = RollMeasurement(RollEstimate(1.234, .12), RollEstimate(1.236, .1), 1.235619, .1, "combined", "specular rod")

    def measure(analysis, source, *, critical_angle_deg, yoneda_material, use_resolved_roll=False):
        assert not use_resolved_roll  # as the automatic analysis: αi with the ψ that is applied (a significant one)
        assert yoneda_material is None
        assert critical_angle_deg == pytest.approx(.134)
        assert source is page.view_model.frames
        assert get_ident() != main and analysis is page.view_model.state.analysis
        return result, _incidence()

    monkeypatch.setattr(sample_roll, "measure_frame_angles", measure)
    page.yoneda_angle_spin.setValue(.134)
    assert page.tasks.wait(10)
    page._use_incidence(.075)
    assert page.tasks.wait(10)
    page.show_step("geometry")
    page.measure_roll_button.click()
    assert page.tasks.wait(10)
    model = page.view_model
    current = model.state.analysis
    assert current.geometry.sample_roll_deg == result.deg
    assert "1.24 ± 0.10°" in page.roll_estimate_label.text()
    assert "ψ 1.24°" in page.step_rail.detail("geometry")  # said where it is set: no ψ in the command bar
    assert "ψ = 1.24°" in page.summary_label.text()
    assert "αi = 0.500°" in page.summary_label.text()
    assert "0.500 ± 0.012°" in page.incidence_spin.toolTip()
    assert current.sample_roll_measurement["method"] == "combined"
    assert current.geometry.incidence_deg == pytest.approx(.5)
    assert "0.075°" in page.incidence_estimate_label.text() and "3σ" in page.incidence_estimate_label.text()
    assert page.incidence_spin.value() == pytest.approx(.5)
    record = analysis_metadata(current)["incidence_measurement"]
    assert record["reference_deg"] == pytest.approx(.075)
    assert record["reference_source"] == "entered" and record["decision"] == "disagreement"
    assert record["horizon"] == _incidence().as_dict()["horizon"]
    assert record["calibration"]["beam_center_y_px"] == current.geometry.beam_center_y_px
    assert analysis_metadata(current)["sample_roll_measurement"]["horizon"] == result.as_dict()["horizon"]
    saved = settings_from_record(settings_record(model.current_settings()))
    assert saved.incidence_measurement == record
    assert saved.yoneda_critical_deg == pytest.approx(.134)
    assert current.geometry.critical_angle_deg == 0
    model.set_incidence_measurement(None)
    model.set_sample_roll(0)
    model.apply_settings(saved)
    assert model.state.incidence_measurement == record
    assert model.state.sample_roll_measurement == current.sample_roll_measurement
    assert model.state.sample_roll_deg == result.deg
    assert all(req.sample_roll_deg == result.deg for req in model.batch_requests())
    written = page.export_poni(str(tmp_path / "example.poni"))
    poni = read_poni_file(written)
    assert poni.geometry().sample_roll_deg == result.deg
    assert poni.sample_roll_measurement == current.sample_roll_measurement
    page._enter_geometry()
    assert page._geometry_dialog.geometry().sample_roll_deg == result.deg
    profile_angle = current.resolution.profile.geometry.incidence_deg
    assert page._geometry_dialog.geometry().incidence_deg == pytest.approx(profile_angle)
    assert page.load_poni(str(written), dialog=page._geometry_dialog)
    assert page._geometry_dialog.geometry().incidence_deg == pytest.approx(profile_angle)
    try:
        apply_language("zh", [page])
        page.refresh_language()
        assert "镜面杆" in page.roll_estimate_label.text()
        assert page.measure_roll_button.text() == "从当前帧测量"
        assert "参考值（0.075°）" in page.incidence_estimate_label.text()
    finally:
        apply_language("en", [page])


def test_roll_measurement_finishing_after_edit_is_dropped(page, monkeypatch):
    started, release = Event(), Event()
    def measure(_analysis, _source, **_options):
        started.set()
        assert release.wait(5)
        return RollMeasurement(RollEstimate(1., .1), None, 1., .1, "horizon"), _incidence()
    monkeypatch.setattr(sample_roll, "measure_frame_angles", measure)
    page.measure_roll_button.click()
    try:
        assert started.wait(2)
        page.sample_roll_spin.setValue(-2.0)
    finally:
        release.set()
    assert page.tasks.wait(10)
    assert page.view_model.state.analysis.geometry.sample_roll_deg == -2.
    assert page.view_model.state.sample_roll_measurement is None
    assert page.view_model.state.incidence_measurement is None


def test_incidence_override_scope_and_sample_reset(page, monkeypatch, tmp_path):
    model = page.view_model
    monkeypatch.setattr(sample_roll, "measure_frame_angles", lambda *_, **_options: (
        RollMeasurement(None, None, None, None, "unavailable"), _incidence()))
    page._use_incidence(.075)
    assert page.tasks.wait(10)
    page.incidence_lock_check.click()
    assert page.tasks.wait(10)
    page.measure_roll_button.click()
    assert page.tasks.wait(10)
    assert model.state.analysis.geometry.incidence_deg == pytest.approx(.075)
    assert model.state.analysis.incidence_measurement["decision"] == "user_override"
    page.incidence_lock_check.click()
    assert page.tasks.wait(10)
    measured = model.state.analysis
    assert measured.geometry.incidence_deg == pytest.approx(.5)
    original = model.request()
    other = model.analyze(replace(original, frame_index=1))
    assert other.incidence_measurement is None and other.geometry.incidence_deg == pytest.approx(.075)
    changed = model.analyze(replace(original, beam_center=(200., 105.)))
    assert changed.incidence_measurement is None and changed.geometry.incidence_deg == pytest.approx(.075)
    remasked = model.analyze(replace(original, corrections=replace(original.corrections, maximum=40.)))
    assert remasked.incidence_measurement is None and remasked.geometry.incidence_deg == pytest.approx(.075)
    for stale, expected in ((False, .5), (True, .075)):
        observation = original.incidence_measurement
        if stale:
            observation = dict(observation, frame_files={"changed input": {"sha256": "different"}})
        fast = model.analyze(replace(original, with_record=False, incidence_measurement=observation))
        assert fast.geometry.incidence_deg == pytest.approx(expected)
    # A project or batch request can substitute a nominal angle while retaining the observed pixels.
    agreed = model.analyze(replace(original, incidence_deg=.495))
    assert agreed.incidence_measurement["decision"] == "agreement"
    assert agreed.incidence_measurement["override_deg"] == pytest.approx(.495)
    assert agreed.geometry.incidence_deg == pytest.approx(.495)
    locked = model.analyze(replace(original, incidence_locked=True))
    assert locked.incidence_measurement["decision"] == "user_override"
    assert locked.incidence_measurement["applied_deg"] is None
    assert locked.geometry.incidence_deg == pytest.approx(.075)
    page.incidence_spin.setValue(.2)
    assert page.tasks.wait(10)
    assert model.state.analysis.geometry.incidence_deg == pytest.approx(.2)
    assert model.state.analysis.incidence_measurement["decision"] == "user_override"
    assert model.state.analysis.incidence_measurement["reference_deg"] == pytest.approx(.075)
    assert model.state.analysis.incidence_measurement["override_deg"] == pytest.approx(.2)
    assert page.incidence_lock_check.isChecked()
    profile_angle = model.state.analysis.resolution.profile.geometry.incidence_deg
    saved = page.export_poni(str(tmp_path / "geometry.poni"))
    assert page.load_poni(saved)
    assert page.tasks.wait(10)
    assert model.state.analysis.resolution.profile.geometry.incidence_deg == pytest.approx(profile_angle)
    page._reset_sample_choices()
    assert model.state.incidence_measurement is None
    assert not model.state.incidence_locked and model.state.incidence_deg is None


def test_yoneda_material_and_roll_must_match_saved_measurement(page):
    from src.gimap.features.analyze.application.incidence_record import frame_incidence_record

    model = page.view_model
    analysis = model.state.analysis
    estimate = {"deg": .45, "error_deg": .01}
    measured = dict(estimate, method="yoneda", yoneda=estimate, critical_angle_deg=.14,
                    critical_angle_source="Yoneda critical angle", roll_deg=0.)
    record = frame_incidence_record(analysis, measured, origin="measured", reference_deg=.075,
                                    reference_source="entered", applied_deg=.45, decision="disagreement")
    request = replace(model.request(), incidence_measurement=record, yoneda_critical_deg=.14)
    assert model.analyze(request).geometry.incidence_deg == pytest.approx(.45)
    assert model.analyze(replace(request, yoneda_critical_deg=.18)).incidence_measurement is None
    assert model.analyze(replace(request, sample_roll_deg=3.)).incidence_measurement is None


def test_automatic_roll_is_scoped_to_original_sum(page):
    model = page.view_model
    req = model.request()
    record = dict(origin="automatic", path=str(req.path), frame_index=req.frame_index, summed_frames=[])
    model.set_sample_roll(1.5, record)
    assert model.request().sample_roll_deg == 1.5
    other = replace(model.request(), summed_frames=((req.path, 1),))
    assert other.with_scoped_roll().sample_roll_deg is None
    assert model.analyze(other).geometry.sample_roll_deg == 0


def test_invalid_roll_measurement_in_saved_settings(page):
    record = settings_record(page.view_model.current_settings())
    record["sample_roll_measurement"] = {"method": "horizon", "horizon": "bad data"}
    with pytest.raises(ValueError, match="Invalid sample roll"):
        settings_from_record(record)


def test_invalid_incidence_settings(page):
    record = settings_record(page.view_model.current_settings())
    with pytest.raises(ValueError, match="Yoneda critical angle"):
        settings_from_record(dict(record, yoneda_critical_deg=-.2))
    with pytest.raises(ValueError, match="Invalid incidence measurement"):
        settings_from_record(dict(record, incidence_measurement={"method": "specular", "deg": .3}))
    with pytest.raises(ValueError, match="Unknown Yoneda material"):
        settings_from_record(dict(record, yoneda_material="unknown"))


def test_material_selection_uses_frame_wavelength_and_preserves_manual_entry(page):
    from src.gimap.shared.material_optics import critical_angle_deg

    model = page.view_model
    page.yoneda_angle_spin.setValue(.134)
    assert page.tasks.wait(10)
    combo = page.yoneda_material_combo
    combo.setCurrentIndex(combo.findData("SiO2"))
    assert page.tasks.wait(10)
    expected = critical_angle_deg("SiO2", model.state.analysis.geometry.wavelength_angstrom / 10)
    assert f"{expected:.4f}°" in page.yoneda_material_value.text()
    assert model.request().yoneda_critical_deg is None
    page.measure_roll_button.click()
    assert page.tasks.wait(10)
    measured = model.state.analysis.incidence_measurement
    assert measured["critical_angle_source"] == "material optical constants"
    assert measured["critical_angle_deg"] == pytest.approx(expected)
    assert measured["yoneda_material"] == "SiO2" and measured["material_wavelength_angstrom"] == pytest.approx(1.)
    assert model.state.analysis.geometry.critical_angle_deg == 0
    assert model.analyze(replace(model.request(), yoneda_material="Au")).incidence_measurement is None
    saved = settings_from_record(settings_record(model.current_settings()))
    assert saved.yoneda_material == "SiO2" and saved.yoneda_critical_deg == pytest.approx(.134)
    combo.setCurrentIndex(0)
    assert page.tasks.wait(10)
    assert model.request().yoneda_material is None and model.request().yoneda_critical_deg == pytest.approx(.134)
    model.apply_settings(saved)
    profile = model.state.analysis.resolution.profile
    model._profiles.save(replace(profile, geometry=replace(profile.geometry, wavelength_angstrom=4.)))
    page.run_analysis()
    assert page.tasks.wait(10)
    assert combo.currentData() == "SiO2" and "Outside the optical table" in page.yoneda_material_value.text()
    assert model.state.analysis.incidence_measurement is None
    page.measure_roll_button.click()
    assert page.tasks.wait(10)
    unavailable = model.state.analysis.incidence_measurement
    assert unavailable["material_optics_error"] and unavailable["yoneda"] is None
    assert unavailable["material_wavelength_angstrom"] == pytest.approx(4.)
    assert model.state.analysis.geometry.critical_angle_deg == 0


def test_one_feature_keeps_the_entered_angle_until_the_frame_value_is_used(page, monkeypatch):
    """A frame estimate that rests on one feature does not replace the entered αi; Use frame αi enters it."""
    model = page.view_model
    monkeypatch.setattr(sample_roll, "measure_frame_angles", lambda *_, **_options: (
        RollMeasurement(None, None, None, None, "unavailable"), _incidence("specular")))
    page._use_incidence(.075)
    assert page.tasks.wait(10)
    page.incidence_lock_check.setChecked(False)
    assert page.tasks.wait(10)
    page.measure_roll_button.click()
    assert page.tasks.wait(10)
    record = model.state.analysis.incidence_measurement
    assert record["decision"] == "uncorroborated" and record["applied_deg"] is None
    assert model.state.analysis.geometry.incidence_deg == pytest.approx(.075)
    text = page.incidence_estimate_label.text()
    assert "Using reference αi (0.075°)" in text and "the specular-like spot alone" in text
    page.use_frame_incidence()
    assert page.tasks.wait(10)
    assert model.state.incidence_deg == pytest.approx(.5) and model.state.incidence_locked
    assert model.state.analysis.geometry.incidence_deg == pytest.approx(.5)
    assert model.state.analysis.incidence_measurement["decision"] == "user_override"
    # The run names the frame estimate as the source of the αi entered, until another value is typed.
    assert page.automation().status()["incidence_override_source"] == "frame estimate"
    page._use_incidence(.3)
    assert page.tasks.wait(10)
    assert page.automation().status()["incidence_override_source"] == "entered"
    page._use_incidence(.5)  # the same value typed back by hand is the user's own
    assert page.tasks.wait(10)
    assert page.automation().status()["incidence_override_source"] == "entered"
    # Another frame open with the field unchanged: not that frame's estimate.
    from pathlib import Path

    from src.gimap.features.analyze.presentation.automation import _override_source

    measured_on = (.5, Path("a.tif"), 0)
    assert _override_source(.5, measured_on, SimpleNamespace(path=Path("a.tif"), frame_index=0)) == "frame estimate"
    assert _override_source(.5, measured_on, SimpleNamespace(path=Path("b.tif"), frame_index=0)) == "entered"
    assert _override_source(.5, measured_on, SimpleNamespace(path=Path("a.tif"), frame_index=1)) == "entered"


def test_measure_from_frame_applies_only_a_psi_beyond_three_sigma(page, monkeypatch):
    """As the automatic analysis: a ψ within 3σ of 0° is shown with its error but not applied (invented values)."""
    weak = RollMeasurement(RollEstimate(.43, .3), RollEstimate(.43, .3), .43, .3, "combined", "specular rod")
    monkeypatch.setattr(sample_roll, "measure_frame_angles", lambda *args, **kwargs: (weak, _incidence()))
    page.show_step("geometry")
    page.measure_roll_button.click()
    assert page.tasks.wait(10)
    assert page.view_model.state.analysis.geometry.sample_roll_deg == 0
    assert "ψ" not in page.step_rail.detail("geometry")  # not applied: the subtitle names no roll
    text = page.roll_estimate_label.text()
    assert "0.43 ± 0.30°" in text and "Within 3σ of 0°: not applied. Enter ψ to use it." in text


def test_keep_entered_angle_and_measure_from_frame_leave_the_results_current_while_the_angle_used_stays_the_same():
    """The automatic results expire when a scientific input changes (``analysis_inputs``). Keep entered αi changes the
    request (the lock and the measurement's decision), and Measure from frame its measurement, but not the αi used
    when it stays the one applied: the geometry, which holds the αi used, decides ("Previous results expired" after
    Measure from frame had changed nothing)."""
    from dataclasses import replace
    from pathlib import Path
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.models import AnalysisRequest
    from src.gimap.features.analyze.presentation.automation_sample_roll import SampleRollAutomationMixin

    measured = {"deg": 0.5, "error_deg": 0.01, "reference_deg": 0.5, "applied_deg": 0.5, "decision": "agrees"}
    request = AnalysisRequest(Path("film.tif"), mode="giwaxs", incidence_measurement=measured)
    geometry = SimpleNamespace(incidence_deg=0.5)

    def inputs(request, geometry):
        analysis = SimpleNamespace(request=request, geometry=geometry, resolution=None)
        automation = SampleRollAutomationMixin()
        automation._page = SimpleNamespace(view_model=SimpleNamespace(state=SimpleNamespace(analysis=analysis)))
        return automation.analysis_inputs()

    locked = replace(request, incidence_locked=True,
                     incidence_measurement=dict(measured, decision="user_override", applied_deg=None))
    assert inputs(locked, geometry) == inputs(request, geometry)
    assert inputs(locked, SimpleNamespace(incidence_deg=0.45)) != inputs(request, geometry)  # another αi used
    remeasured = replace(request, incidence_measurement=dict(measured, deg=0.48))
    assert inputs(remeasured, geometry) == inputs(request, geometry)  # measured again, the αi applied the same
    assert inputs(replace(request, incidence_measurement=None), geometry) == inputs(request, geometry)


def test_the_same_profile_named_for_the_frame_or_matched_by_detector_is_one_calibration():
    """Stepping to another frame and back resolved the run's profile by detector instead of by the name the run had
    given its frame: the same profile, file and geometry, yet "Previous results expired: the calibration changed".
    Another profile still counts."""
    from pathlib import Path
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.models import AnalysisRequest
    from src.gimap.features.analyze.presentation.automation_sample_roll import SampleRollAutomationMixin

    geometry = SimpleNamespace(incidence_deg=0.2)
    used = SimpleNamespace(name="Pilatus 1M · film.poni", poni_reference={"path": "/data/film.poni", "sha256": "ab"})

    def inputs(profile_name, profile, how):
        request = AnalysisRequest(Path("film_0001.tif"), mode="giwaxs", profile_name=profile_name)
        analysis = SimpleNamespace(request=request, geometry=geometry,
                                   resolution=SimpleNamespace(profile=profile, how=how))
        automation = SampleRollAutomationMixin()
        automation._page = SimpleNamespace(view_model=SimpleNamespace(state=SimpleNamespace(analysis=analysis)))
        return automation.analysis_inputs()

    assert inputs(used.name, used, "chosen") == inputs(None, used, "matched")
    other = SimpleNamespace(name="Pilatus 1M · other.poni", poni_reference=used.poni_reference)
    assert inputs(None, other, "matched") != inputs(used.name, used, "chosen")


def test_a_pole_figure_of_one_ring_leaves_the_automatic_results_current():
    """Pole Figure of This Ring sets the q window of I(χ); the automatic analysis cuts each ring itself, so its
    results do not expire (they did: "Previous results expired · Run again" after opening a pole figure)."""
    from dataclasses import replace
    from pathlib import Path
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.models import AnalysisRequest
    from src.gimap.features.analyze.presentation.automation_sample_roll import SampleRollAutomationMixin

    request = AnalysisRequest(Path("film.tif"), mode="giwaxs")
    geometry = SimpleNamespace(incidence_deg=0.5)

    def inputs(request):
        analysis = SimpleNamespace(request=request, geometry=geometry, resolution=None)
        automation = SampleRollAutomationMixin()
        automation._page = SimpleNamespace(view_model=SimpleNamespace(state=SimpleNamespace(analysis=analysis)))
        return automation.analysis_inputs()

    windowed = replace(request, giwaxs=replace(request.giwaxs, chi_q_window=(0.98, 1.02)))
    assert inputs(windowed) == inputs(request)
    # nor a q box, a χ sector or a region of the person's ("Previous results expired" on ticking q box)
    from src.gimap.features.analyze.domain.models import QBox
    from src.gimap.features.analyze.domain.regions import CutRegion
    cut = replace(request, giwaxs=replace(request.giwaxs, box=QBox((0.6, 0.8), (0.6, 0.8)),
                                          regions=(CutRegion("ring", (0.95, 1.05), (3.0, 8.0), True),)))
    assert inputs(cut) == inputs(request)
    assert inputs(replace(request, giwaxs=replace(request.giwaxs, chi_q_window=(0.98, 1.02), bins=777))) != \
        inputs(request)


def test_the_specular_spot_found_and_the_one_the_angle_in_use_expects_are_marked(page, monkeypatch):
    """A walkthrough looked for the "specular-like spot" its αi verdict named and found no mark on the image. After
    Measure from frame: a circle where it was found and a cross where the αi in use puts the specular beam."""
    from src.gimap.features.analyze.domain.specular_cut import specular_point

    found = (310.5, 120.4)
    measured = _incidence("specular")
    record = dict(measured.as_dict(), specular={"deg": 0.50, "error_deg": 0.012, "position_px": found})
    monkeypatch.setattr(sample_roll, "measure_frame_angles", lambda *_a, **_k: (
        RollMeasurement(None, None, None, None, "none", ""), SimpleNamespace(as_dict=lambda: dict(record))))
    page._use_incidence(.075)
    assert page.tasks.wait(10)
    view = page.detector_view
    assert not view.specular_item.isVisible()  # nothing measured yet: no mark
    page.show_step("geometry")
    page.measure_roll_button.click()
    assert page.tasks.wait(10)
    analysis = page.view_model.state.analysis
    assert analysis.geometry.incidence_deg == pytest.approx(.075)  # one feature: the nominal angle is kept
    xs, ys = view.specular_item.getData()
    points = sorted(zip(xs, ys))
    expected = specular_point(analysis.geometry)
    assert view.specular_item.isVisible() and len(points) == 2
    assert any(point == pytest.approx(found) for point in points)
    assert any(point == pytest.approx(expected) for point in points)
    tip = view.specular_item.toolTip()
    assert "(310.5, 120.4) px" in tip and "αi = 0.5°" in tip and "0.075°" in tip
    assert "Specular spot (found and expected)" in [view.marks._titles[key] for key in view.marks.present()]
    # Other views and a transmission frame clear them (each view clears its overlays first).
    page.set_view(1)  # the q map
    assert not view.specular_item.isVisible()
    page.set_view(0)
    assert view.specular_item.isVisible()
    page.choose_mode("transmission")
    assert page.tasks.wait(10)
    assert page.view_model.state.analysis.kind == "transmission"
    assert not view.specular_item.isVisible() and "specular" not in view.marks.present()

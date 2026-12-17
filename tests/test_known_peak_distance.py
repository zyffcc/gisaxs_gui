"""Analyze ▸ Geometry ▸ Distance from a known peak: the distance that puts one peak of known spacing where it belongs
(``analyze/domain/known_peak.py``), on synthetic GIWAXS frames (made-up geometry and intensities)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.gimap.features.analyze.application import (
    AnalyzeFrame,
    ExportAnalysis,
    SaveInstrumentProfile,
)
from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps
from src.gimap.features.analyze.domain.known_peak import candidates, solve_distance
from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter
from src.gimap.features.analyze.presentation import AnalyzePage, AnalyzeViewModel
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository, InMemorySettingsRepository
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from src.gimap.shared.profiles import Profile
from src.gimap.shared.radial_peaks import find_peaks
from tests.test_analyze_frames_and_center import FakeFrames

SHAPE = (420, 460)
TRUE = DetectorGeometry(pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=0.250, beam_center_x_px=230.5,
                        beam_center_y_px=400.0, wavelength_angstrom=1.0, incidence_deg=0.2,
                        rot1_rad=math.radians(2.0), rot2_rad=math.radians(-1.0))
Q_KNOWN = 1.0


def _frame(geometry: DetectorGeometry = TRUE, *, second: float = 1.6, textured: bool = True) -> np.ndarray:
    maps = giwaxs_maps(SHAPE, geometry)
    texture = 0.3 + np.cos(np.radians(maps.chi_deg)) ** 2 if textured else 1.0
    ring = 400.0 * np.exp(-0.5 * ((maps.q - Q_KNOWN) / 0.006) ** 2) * texture
    other = 60.0 * np.exp(-0.5 * ((maps.q - second) / 0.008) ** 2)
    return np.random.default_rng(3).poisson(50.0 + ring + other).astype(np.float64)


def _peaks(image, geometry):
    maps = giwaxs_maps(SHAPE, geometry)
    usable = maps.above_horizon
    edges = np.linspace(0.3, 2.0, 600)
    index = np.digitize(maps.q[usable], edges)
    values = image[usable]
    counts = np.bincount(index, minlength=len(edges) + 1)[1:len(edges)]
    sums = np.bincount(index, weights=values, minlength=len(edges) + 1)[1:len(edges)]
    keep = counts > 0
    mean = sums[keep] / counts[keep]
    x = 0.5 * (edges[1:] + edges[:-1])[keep]
    return find_peaks(Profile.of(x, mean, np.sqrt(mean / counts[keep]), counts[keep])).peaks, maps


@pytest.mark.parametrize("start_mm", [262.0, 241.0])
def test_a_known_peak_gives_the_distance_on_a_tilted_detector(start_mm):
    """The solution moves only the distance: from 262 mm or 241 mm back to the 250 mm the frame was made with, on a
    detector tilted by 2° and 1°, with a ring brighter along the surface normal than in the plane."""
    image = _frame()
    wrong = replace(TRUE, distance_m=start_mm * 1e-3)
    peaks, maps = _peaks(image, wrong)
    near = candidates(peaks, Q_KNOWN)
    assert len(near) == 1  # the second ring at 1.6 Å⁻¹ lies far outside ±15 %
    result = solve_distance(wrong, "giwaxs", image, maps.above_horizon, near[0], Q_KNOWN,
                            q=maps.q.astype(np.float64), chi_deg=maps.chi_deg)
    assert result.distance_m * 1e3 == pytest.approx(250.0, abs=0.05)
    assert result.sigma_m is not None and 0 < result.sigma_m * 1e3 < 0.05  # the peak position's share only
    assert result.change == pytest.approx(250.0 / start_mm - 1.0, abs=2e-4)
    assert not result.large_change and result.out_of_plane_share > 0.5


def test_a_change_above_ten_percent_and_an_out_of_plane_peak_are_said():
    image = _frame()
    wrong = replace(TRUE, distance_m=0.283)  # 13 % too far
    peaks, maps = _peaks(image, wrong)
    result = solve_distance(wrong, "giwaxs", image, maps.above_horizon, candidates(peaks, Q_KNOWN)[0], Q_KNOWN,
                            q=maps.q.astype(np.float64), chi_deg=maps.chi_deg)
    assert result.large_change and result.distance_m * 1e3 == pytest.approx(250.0, abs=0.1)
    flat = _frame(textured=False)
    peaks, maps = _peaks(flat, TRUE)
    result = solve_distance(TRUE, "giwaxs", flat, maps.above_horizon, candidates(peaks, Q_KNOWN)[0], Q_KNOWN,
                            q=maps.q.astype(np.float64), chi_deg=maps.chi_deg)
    assert not result.mostly_out_of_plane  # an even ring is not called out of plane


def test_no_peak_and_several_peaks_near_the_known_spacing():
    image = _frame(second=1.08)  # a second peak 8 % above the known one
    peaks, _maps = _peaks(image, TRUE)
    near = candidates(peaks, Q_KNOWN)
    assert [round(peak.q, 2) for peak in near] == [1.0, 1.08]  # nearest first
    assert candidates(peaks, 0.5) == []


# -- the dialog and the page ----------------------------------------------------------------------------------


def _page(tmp_path, image, geometry):
    frames = FakeFrames({"film.tif": [image]})
    profiles = InMemoryInstrumentProfileRepository([InstrumentProfile("Test", geometry, "Test", SHAPE)])
    model = AnalyzeViewModel(
        analyze_frame=AnalyzeFrame(frames, profiles), export_analysis=ExportAnalysis(CsvCurveWriter()),
        save_profile=SaveInstrumentProfile(profiles), frames=frames, profiles=profiles,
        read_setting=InMemorySettingsRepository({}).get, settings=InMemorySettingsRepository({}),
    )
    page = AnalyzePage(model)
    page.mode_combo.setCurrentIndex(page.mode_combo.findData("giwaxs"))  # the frame is small enough to pass as GISAXS
    page._mode_chosen(page.mode_combo.currentIndex())
    page.add_paths([tmp_path / "film.tif"])
    assert page.tasks.wait(30)
    return page, profiles


def test_find_distance_fills_the_field_and_the_saved_profile_says_where_it_came_from(tmp_path, qt_application):
    del qt_application
    page, profiles = _page(tmp_path, _frame(), replace(TRUE, distance_m=0.262))
    try:
        page._enter_geometry()
        dialog = page._geometry_dialog
        assert dialog.known_peak_section.isVisibleTo(dialog)  # GIWAXS has a radial I(q)
        dialog._request_known_peak()
        assert "Enter the known spacing d first." in dialog.known_peak_label.text()
        dialog.known_d_spin.setValue(2 * math.pi / Q_KNOWN)
        assert dialog.known_q_label.text() == "q = 1 Å⁻¹"
        dialog._request_known_peak()
        assert page.tasks.wait(30)
        assert dialog.distance_spin.value() == pytest.approx(250.0, abs=0.05)
        text = dialog.known_peak_label.text()
        assert "262.00 →" in text and "Save Profile" in text
        source = dialog.source_text()
        assert "distance from a known peak: d = 6.2832 Å" in source and "centre, tilt and wavelength kept" in source
        dialog.name_edit.setText("Test")
        dialog._save_if_named()  # “Test” was matched by detector: what would change is said first, nothing replaced
        assert "distance 262.0 → 250.0 mm" in dialog.status_label.text()
        assert profiles.find("Test").geometry.distance_m == pytest.approx(0.262)
        dialog._save_if_named()  # the second Save Profile replaces it
        assert page.tasks.wait(30)
        saved = profiles.find("Test")
        assert saved.geometry.distance_m * 1e3 == pytest.approx(250.0, abs=0.05)
        assert "distance from a known peak" in saved.source
        for _ in range(3):  # the re-analysis, then the check of the peak
            assert page.tasks.wait(30)
            qt_wait()
        check = dialog.known_peak_label.text()
        assert "After the save the peak lies at 1 Å⁻¹ (known: 1 Å⁻¹; < 0.01 % apart)" in check, check
        status = page.automation().status()
        assert status["calibration_reference_q"] == pytest.approx(Q_KNOWN, rel=1e-4)  # the reference of the runs
        dialog.distance_spin.setValue(240.0)  # typed over: the record no longer describes the field
        assert "known peak" not in dialog.source_text()
    finally:
        page.dispose()
        assert page.tasks.wait(10)
        page.close()


def test_several_peaks_ask_for_a_choice_before_any_distance(tmp_path, qt_application):
    del qt_application
    page, _profiles = _page(tmp_path, _frame(second=1.08), TRUE)
    try:
        page._enter_geometry()
        dialog = page._geometry_dialog
        dialog.known_d_spin.setValue(2 * math.pi / Q_KNOWN)
        dialog._request_known_peak()
        assert page.tasks.wait(30)
        assert dialog.known_peak_combo.count() == 3 and dialog.known_peak_combo.currentData() is None
        assert "2 peaks lie within ±15 %" in dialog.known_peak_label.text()
        # Each choice says the distance it would give: both are within 10 % of 250 mm here, so neither is chosen.
        assert "→ 250.0 mm (+0.0 %)" in dialog.known_peak_combo.itemText(1).replace("−", "-")
        assert "→ 270.5 mm (+8.2 %)" in dialog.known_peak_combo.itemText(2) and "unlikely" not in dialog.known_peak_combo.itemText(2)
        assert dialog.distance_spin.value() == pytest.approx(250.0, abs=1e-6)  # nothing changed yet
        dialog._request_known_peak()
        assert "Choose the peak to use first." in dialog.known_peak_label.text()
        dialog.known_peak_combo.setCurrentIndex(1)
        dialog._request_known_peak()
        assert page.tasks.wait(30)
        assert dialog.distance_spin.value() == pytest.approx(250.0, abs=0.05)
        dialog.known_d_spin.setValue(2 * math.pi / 0.5)  # nothing near 0.5 Å⁻¹
        dialog._request_known_peak()
        assert page.tasks.wait(30)
        assert "No peak of I(q) lies within ±15 % of q = 0.5 Å⁻¹" in dialog.known_peak_label.text()
    finally:
        page.dispose()
        assert page.tasks.wait(10)
        page.close()


def test_the_one_peak_within_ten_percent_is_chosen_but_not_applied(tmp_path, qt_application):
    """A second peak 14 % above the known one would change the distance by more than a nominal distance is off: the
    dialog marks it unlikely and chooses the near one, which Find Distance then applies."""
    del qt_application
    page, _profiles = _page(tmp_path, _frame(second=1.14), TRUE)
    try:
        page._enter_geometry()
        dialog = page._geometry_dialog
        dialog.known_d_spin.setValue(2 * math.pi / Q_KNOWN)
        dialog._request_known_peak()
        assert page.tasks.wait(30)
        assert dialog.known_peak_combo.count() == 3 and dialog.known_peak_combo.currentIndex() == 1
        assert "unlikely: a change above 10 %" in dialog.known_peak_combo.itemText(2)
        assert "Chosen: the only one that changes the distance by 10 % or less" in dialog.known_peak_label.text()
        assert dialog.distance_spin.value() == pytest.approx(250.0, abs=1e-6)  # nothing applied yet
        dialog._request_known_peak()
        assert page.tasks.wait(30)
        assert "Distance 250.00 →" in dialog.known_peak_label.text()
    finally:
        page.dispose()
        assert page.tasks.wait(10)
        page.close()


def qt_wait():
    from PyQt5.QtTest import QTest

    QTest.qWait(50)


def test_the_peak_the_distance_was_set_from_is_tagged_in_the_automatic_peak_table():
    """A profile whose distance came from a known peak carries that q in its source: the automatic analysis marks the
    peak as the calibration reference, so its q and d are not reported as measurements."""
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.known_peak import reference_q
    from src.gimap.features.assistant.application.giwaxs_checks import CALIBRATION_REFERENCE_NOTE, peak_notes
    from src.gimap.features.assistant.application.pipeline_rows import peak_rows

    source = ("entered by hand · wavelength: .poni · distance from a known peak: d = 6.2832 Å (q = 1 Å⁻¹), measured at "
              "1.0479 Å⁻¹ with 262 mm → 250 mm; centre, tilt and wavelength kept")
    assert reference_q(source) == 1.0 and reference_q("entered by hand") is None

    def peak(q):
        return SimpleNamespace(q=q, d=2 * math.pi / q, fwhm=0.01, snr=30.0, flags=(), window=None, q_err=1e-4)

    search = SimpleNamespace(peaks=[peak(0.5), peak(1.0002), peak(1.5)], data_y=np.zeros(0))
    results = SimpleNamespace(peak_searches={"radial": search}, sector_rows=[], sizes=[], peak_pixels=[],
                              status={"calibration_reference_q": reference_q(source)})
    rows = peak_rows(results)
    assert [bool(row.get("calibration_reference")) for row in rows] == [False, True, False]
    assert peak_notes(rows[1]) == [(CALIBRATION_REFERENCE_NOTE, {})]


# -- the automatic analysis (--known-peak) -------------------------------------------------------------------------


def _synthetic_run(tmp_path, image, known_d, distance_m=0.262, technique="giwaxs"):
    """The command line's procedure on ``image`` saved as a TIFF, with a .poni whose distance is off (untilted)."""
    from PIL import Image

    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.features.assistant.application import PipelineOptions

    frame = tmp_path / "film_known_peak.tif"
    Image.fromarray(image.astype(np.float32)).save(frame)
    calibration = tmp_path / "setup.poni"
    pixel = TRUE.pixel_size_x_m
    calibration.write_text(
        f'poni_version: 2\nDetector: Detector\nDetector_config: {{"pixel1": {pixel}, "pixel2": {pixel}}}\n'
        f"Distance: {distance_m}\nPoni1: {TRUE.beam_center_y_px * pixel}\nPoni2: {TRUE.beam_center_x_px * pixel}\n"
        "Rot1: 0\nRot2: 0\nRot3: 0\nWavelength: 1e-10\n", encoding="utf-8")
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        return session.run_pipeline(PipelineOptions(calibration=str(calibration), incidence_deg=0.2, rings=1,
                                                    technique=technique, known_peak_d=known_d, fit=False))
    finally:
        session.close()


def test_the_command_line_sets_the_distance_from_the_one_peak_near_the_known_spacing(tmp_path):
    from src.gimap.features.assistant.application.known_peak_step import (
        DISTANCE_CHECK_ITEM, KNOWN_PEAK_ITEM, OUT_OF_PLANE)
    from src.gimap.features.assistant.application.pipeline_report import pipeline_markdown

    flat = replace(TRUE, rot1_rad=0.0, rot2_rad=0.0)
    report = _synthetic_run(tmp_path, _frame(flat), 2 * math.pi / Q_KNOWN, distance_m=0.255)  # a sample 5 mm off
    items = [entry for entry in report["needs_attention"] if entry["item"] in (KNOWN_PEAK_ITEM, DISTANCE_CHECK_ITEM)]
    # The ring is brightest along the surface normal and no αc is given: the distance carries refraction, a check.
    assert [(entry["item"], entry["why"]) for entry in items] == [(DISTANCE_CHECK_ITEM, OUT_OF_PLANE)]
    assert report["geometry"]["distance_mm"] == pytest.approx(250.0, abs=0.1)
    decision = next(entry for entry in report["decisions"] if entry["what"] == "distance")
    assert decision["decision"].endswith("mm from the known peak (was 255 mm)")
    assert "beam centre, tilt and wavelength kept" in decision["why"] and "calibration reference" in decision["why"]
    reference = [row for row in report["peaks"] if row.get("calibration_reference")]
    assert len(reference) == 1 and reference[0]["q"] == pytest.approx(Q_KNOWN, abs=2e-3)
    assert "mm from the known peak" in pipeline_markdown(report)


def test_the_command_line_sets_aside_a_peak_further_off_than_a_calibrated_distance_can_be(tmp_path):
    """A second peak 8 % from the known q would need a 6 % change of a calibrated distance: only the near one can be the
    reflection, so the run uses it and records the other."""
    flat = replace(TRUE, rot1_rad=0.0, rot2_rad=0.0)
    report = _synthetic_run(tmp_path, _frame(flat, second=1.08), 2 * math.pi / Q_KNOWN, distance_m=0.255)
    assert report["geometry"]["distance_mm"] == pytest.approx(250.0, abs=0.1)
    decision = next(entry for entry in report["decisions"] if entry["what"] == "distance")
    assert "; set aside: 1.05" in decision["why"] and "more than 3 % from the distance before" in decision["why"]
    from src.gimap.features.assistant.application.known_peak_step import DISTANCE_CHECK_ITEM
    checks = [entry["why"] for entry in report["needs_attention"] if entry["item"] == DISTANCE_CHECK_ITEM]
    assert any(why.startswith("The distance was set from the peak at 0.98") and "If the detector moved" in why
               for why in checks)  # a point to check: the set-aside peak may be the reflection after all


def test_the_command_line_keeps_the_distance_when_two_peaks_could_each_be_the_reflection(tmp_path):
    from src.gimap.features.assistant.application.known_peak_step import KNOWN_PEAK_ITEM

    flat = replace(TRUE, rot1_rad=0.0, rot2_rad=0.0)
    report = _synthetic_run(tmp_path, _frame(flat, second=1.04), 2 * math.pi / Q_KNOWN, distance_m=0.255)
    entry = next(entry for entry in report["needs_attention"] if entry["item"] == KNOWN_PEAK_ITEM)
    assert entry["why"].startswith("2 peaks of I(q) lie within ±15 % of q = 1 Å⁻¹") and "at most 3 %" in entry["why"]
    assert entry["why"].endswith("so the distance was not changed.")
    assert report["geometry"]["distance_mm"] == pytest.approx(255.0, abs=1e-6)
    assert not any(entry["what"] == "distance" for entry in report["decisions"])


class _Pipeline:
    """Just enough of ``AutomaticPipeline`` for ``known_peak_distance``."""

    def __init__(self, summary, d_known=2 * math.pi):
        from types import SimpleNamespace

        self.options = SimpleNamespace(known_peak_d=d_known, known_peak_max_change=None)
        self.attention, self.decisions, self.applied = [], [], []
        workbench = SimpleNamespace(known_peak_distance=lambda d: summary,
                                    set_distance=lambda mm, record: self.applied.append((mm, record)) or {"ok": 1})
        self.catalog = SimpleNamespace(workbench=workbench, results=SimpleNamespace(
            status=None, clear_measurements=lambda: None))

    def _attention(self, item, why, option, hint):
        self.attention.append((item, why, option, hint))

    def _decide(self, what, decision, why):
        self.decisions.append((what, decision, why))


def test_a_known_spacing_the_run_cannot_use_or_trust_keeps_the_distance_and_asks():
    from types import SimpleNamespace

    from src.gimap.features.assistant.application.known_peak_step import (
        DISTANCE_CHECK_ITEM, KNOWN_PEAK_ITEM, OUT_OF_PLANE, TOO_FAR_HINT, known_peak_distance)
    from src.gimap.features.assistant.application.pipeline_phases import RESULT_CHECKS

    run = _Pipeline({})
    known_peak_distance(run, "gisaxs")
    assert run.attention[0][0] == KNOWN_PEAK_ITEM and "analysed as GISAXS" in run.attention[0][1] and not run.applied
    run = _Pipeline({"error": "No peak of I(q) lies within ±15 % of q = 1 Å⁻¹ (d = 6.283 Å).", "candidates": []})
    known_peak_distance(run, "giwaxs")
    assert run.attention[0][1].endswith("The distance was not changed.") and not run.applied
    peak = {"q": 1.064, "q_err": 1e-4, "distance_mm": 266.0, "previous_mm": 250.0, "sigma_mm": 0.01,
            "q_measured": 1.064, "q_measured_err": 1e-4, "change": 0.064, "large_change": False,
            "mostly_out_of_plane": False, "refraction_set": False, "record": "rec"}

    def summary(*peaks):
        return {"d_known": 2 * math.pi, "q_known": 1.0, "candidates": list(peaks)}

    found = summary(peak)
    run = _Pipeline(found)
    known_peak_distance(run, "giwaxs")  # a nominal distance: 6 % is within what a motor reading may be off
    assert run.applied == [(266.0, "rec")] and run.decisions[0][1] == "266 mm from the known peak (was 250 mm)"
    assert not run.attention
    run = _Pipeline(found)
    run._run = SimpleNamespace(calibration={"distance_mm": 250.0})
    known_peak_distance(run, "giwaxs")  # a calibrated distance: 6 % is more than a sample offset explains
    [(item, why, option, hint)] = run.attention
    assert item == KNOWN_PEAK_ITEM and item not in RESULT_CHECKS and not run.applied and not run.decisions
    assert "would move the distance by +6.4 % (250 → 266 mm), more than 3 % (the distance is calibrated" in why
    assert why.endswith("The distance was not changed.")
    assert hint == TOO_FAR_HINT.format(needed="6.4")
    run = _Pipeline(found)
    run._run = SimpleNamespace(calibration={"distance_mm": 250.0})
    run.options.known_peak_max_change = 6.4  # the person checked the peak
    known_peak_distance(run, "giwaxs")
    assert run.applied and run.decisions[0][2].endswith("a change of up to 6.4 % allowed (--known-peak-max-change)")
    run = _Pipeline(summary({**peak, "change": 0.132, "distance_mm": 283.0, "large_change": True}))
    known_peak_distance(run, "giwaxs")  # above 10 % of a nominal distance
    assert not run.applied and "more than 10 % (a nominal distance is seldom further off)" in run.attention[0][1]
    run = _Pipeline(summary({**peak, "change": 0.02, "distance_mm": 255.0, "mostly_out_of_plane": True}))
    run._run = SimpleNamespace(calibration={"distance_mm": 250.0})
    known_peak_distance(run, "giwaxs")  # applied, but the out-of-plane peak carries refraction: a check of the result
    assert run.applied and [(item, why) for item, why, *_rest in run.attention] == [(DISTANCE_CHECK_ITEM, OUT_OF_PLANE)]
    assert DISTANCE_CHECK_ITEM in RESULT_CHECKS
    run = _Pipeline(found, d_known=None)
    known_peak_distance(run, "giwaxs")
    assert not run.applied and not run.attention and not run.decisions
    near = {**peak, "q": 1.02, "change": -0.021, "distance_mm": 244.8, "record": "near"}
    run = _Pipeline(summary(near, peak))
    run._run = SimpleNamespace(calibration={"distance_mm": 250.0})
    known_peak_distance(run, "giwaxs")  # 6.4 % is beyond a calibrated distance: the 2.1 % peak is the only one left
    assert run.applied == [(244.8, "near")]
    assert run.decisions[0][2].endswith("; set aside: 1.06400 Å⁻¹ → 266 mm (+6.4 %), also within ±15 % but more than 3 % "
                                        "from the distance before (the distance is calibrated, and a sample stands at "
                                        "most a few mm off the calibrant's position)")
    [(item, why, _option, _hint)] = run.attention
    assert item == DISTANCE_CHECK_ITEM and why.startswith("The distance was set from the peak at 1.06400 Å⁻¹; 1.06400")
    run = _Pipeline(summary(near, peak))
    known_peak_distance(run, "giwaxs")  # a nominal distance: both changes are within 10 %
    [(item, why, _option, _hint)] = run.attention
    assert not run.applied and why.startswith("2 peaks of I(q) lie within ±15 % of q = 1 Å⁻¹ (d = 6.283 Å) and would "
                                              "each move the distance by at most 10 %: 1.02000 Å⁻¹ → 244.8 mm (-2.1 %), "
                                              "1.06400 Å⁻¹ → 266 mm (+6.4 %).")
    far = {**peak, "q": 0.88, "change": -0.13, "distance_mm": 217.5}
    run = _Pipeline(summary({**peak, "change": 0.132, "distance_mm": 283.0}, far))
    known_peak_distance(run, "giwaxs")  # neither is near enough: the nearer change is the one named
    assert not run.applied and "would move the distance by -13.0 %" in run.attention[0][1]


def test_the_command_line_refuses_a_spacing_that_is_not_a_positive_length(capsys):
    import tools.gimap_agent as gimap_agent

    assert gimap_agent.main(["auto", "film.tif", "--known-peak", "-3.1"]) == 1
    assert "--known-peak -3.1: give the known d-spacing in Å" in capsys.readouterr().err
    assert gimap_agent.main(["auto", "film.tif", "--known-peak", "3.1", "--known-peak-max-change", "20"]) == 1
    assert "--known-peak-max-change 20: give a percentage above 0 and at most 15" in capsys.readouterr().err


def test_a_new_known_peak_record_replaces_the_one_a_source_had():
    from src.gimap.features.analyze.application.known_peak import reference_q, with_record

    old = ("automatic analysis: calibrated from AgBH · distance from a known peak: d = 3.1 Å (q = 2.0268 Å⁻¹), measured "
           "at 2.1 Å⁻¹ with 250 mm → 259 mm; centre, tilt and wavelength kept")
    new = ("distance from a known peak: d = 6.2832 Å (q = 1 Å⁻¹), measured at 1.04 Å⁻¹ with 259 mm → 250 mm; centre, "
           "tilt and wavelength kept")
    source = with_record(old, new)
    assert source == f"automatic analysis: calibrated from AgBH · {new}" and reference_q(source) == 1.0
    assert with_record("", new) == new

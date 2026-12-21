"""The standard GIWAXS pipeline: decisions in code, open questions named, same tools as the GUI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from src.gimap.features.assistant.application import (
    GOALS,
    PERMISSION_AUTO,
    PERMISSION_CONFIRM,
    AnalysisGoals,
    PipelineOptions,
    RunResults,
    StandardPipeline,
    ToolCatalog,
    ToolOutcome,
    batch_markdown,
    pipeline_markdown,
)
from src.gimap.features.assistant.infrastructure import LocalFileExplorer, McpDispatcher, serve_stdio
from tests.assistant_fakes import FakeWorkbench, besides_refraction, call
from tests.test_assistant_calibration import (
    ENERGY_KEV,
    POOR_AGBH,
    CalibrationWorkbench,
    Confirmer,
    FakeCalibrator,
    agbh_image,
    giwaxs_frame,
    save_tiff,
    touch,
)


class SeriesWorkbench(CalibrationWorkbench):
    """A series of 257 frames without geometry until ``use_geometry``."""

    def __init__(self, frame: Path, frames: int = 257):
        super().__init__(frame)
        self.frames, self.first, self.summed = frames, 1, 1

    def status(self) -> dict:
        status = super().status()
        status.update(frames=self.frames, frame=self.first, summed_frames=self.summed)
        return status

    def set_frame(self, frame_number, sum_count):
        self.first, self.summed = frame_number, sum_count
        return self._record("set_frame", frame_number, sum_count)


def setup(tmp_path: Path, *, notes: str = "", frames: int = 257):
    root = tmp_path / "beamtime" / "raw"
    frame = touch(root / "film" / "film_00001_m01.nxs", "x")  # the fake workbench never reads it
    save_tiff(root / "calib" / "AgBH_00001.tif", agbh_image())
    workbench = SeriesWorkbench(frame, frames)
    calibrator = FakeCalibrator()
    catalog = ToolCatalog(
        workbench, AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO, instructions=notes), RunResults(),
        explorer=LocalFileExplorer(), calibrator=calibrator,
    )
    return catalog, workbench, calibrator


def decision(report: dict, what: str) -> dict:
    return next(item for item in report["decisions"] if item["what"] == what)


def test_the_pipeline_finds_a_calibration_and_says_why_it_did_everything(tmp_path: Path) -> None:
    catalog, workbench, calibrator = setup(tmp_path, notes="P03 GIWAXS, alpha_i = 0.2 deg")
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, notes="P03 GIWAXS, alpha_i = 0.2 deg")).run()

    assert report["ok"] and besides_refraction(report) == []
    assert calibrator.calls == [("AgBH_00001.tif", "agbh", 12.4, None, None)]
    assert decision(report, "geometry")["decision"] == "calibrated from AgBH_00001.tif"
    assert decision(report, "geometry")["why"].startswith("good")
    assert decision(report, "incidence angle")["why"] == "from the notes"
    used = next(item for item in workbench.calls if item[0] == "use_geometry")
    assert used[1]["incidence_deg"] == pytest.approx(0.2)
    assert ("set_frame", 248, 10) in workbench.calls  # the last ten frames: the final state
    assert "the last frames show the final state" in decision(report, "frames")["why"]
    found = [peak["q"] for peak in report["peaks"]]
    for expected in (0.40, 0.80, 1.20, 1.65):
        assert min(abs(q - expected) for q in found) < 0.01, found
    assert len(report["rings"]) == 3 and report["calibration_quality"]["assessment"].startswith("good")
    assert [step["tool"] for step in report["steps"]][:6] == [
        "get_status", "find_calibration_files", "inspect_file", "calibrate_geometry", "use_geometry", "set_frame",
    ]


def test_a_list_of_one_frame_files_is_said_to_be_answered_for_the_frame_shown(tmp_path: Path) -> None:
    """Twelve TIFFs of a growth run: nothing is summed, and Decisions says which frame the run answers for and how to
    analyse the final state instead."""
    catalog, workbench, _calibrator = setup(tmp_path, frames=1)
    original = workbench.status
    workbench.status = lambda: {**original(), "files_listed": 12}
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4)).run()
    assert report["ok"] and not any(call[0] == "set_frame" for call in workbench.calls)
    made = decision(report, "frames")
    assert made["decision"] == "the frame shown, film_00001_m01.nxs"
    assert made["why"].startswith("12 files of one frame each are listed") and "Sum last files" in made["why"]


@pytest.mark.parametrize("frames, first, count", [
    (403, 394, 10), (50, 41, 10), (49, 41, 9), (10, 9, 2), (9, 9, 1), (4, 4, 1), (2, 2, 1),
])
def test_the_frames_summed_by_default_are_at_most_the_last_fifth_of_the_series(tmp_path: Path, frames, first, count) -> None:
    """A short series is not summed whole and called its final state: frame 1 of ten is the start."""
    catalog, workbench, _calibrator = setup(tmp_path, frames=frames)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4)).run()
    assert report["ok"] and ("set_frame", first, count) in workbench.calls
    assert report["frames"] == {"total": frames, "first": first, "summed": count}
    made = decision(report, "frames")
    assert made["why"].startswith(f"a series of {frames} frames (an in-situ run or a scan): ")
    if count == 1:
        assert made["decision"] == f"frame {first} of {frames}"
        assert "the last frame shows the final state" in made["why"] and "not summed" in made["why"]
        assert "sum_frames" in made["why"] and "--sum" in made["why"]  # how to sum, for a series that does not change
    else:
        assert made["decision"] == f"frames {first}–{frames} summed of {frames}"
        assert "the last frames show the final state" in made["why"]
    if 1 < count < 10:
        assert "the last fifth" in made["why"]


def test_a_block_from_the_start_that_covers_the_series_says_so(tmp_path: Path) -> None:
    """``frame=1, sum_frames=10`` on nine frames is the whole series (what "compare with the start" asked
    for before): the decision says so instead of only "as asked"; a start block without a count is the
    first fifth, the mirror of the final state."""
    catalog, workbench, _calibrator = setup(tmp_path, frames=9)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, frame=1, sum_frames=10)).run()
    assert ("set_frame", 1, 9) in workbench.calls
    made = decision(report, "frames")
    assert made["decision"] == "frames 1–9 summed of 9"
    assert made["why"] == "as asked: all 9 frames are summed, so this is the whole series, not one state of it"

    for frames, count in ((9, 1), (12, 2), (240, 10)):  # the start as the end is taken: the first fifth, at most ten
        catalog, workbench, _calibrator = setup(tmp_path / str(frames), frames=frames)
        report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, frame=1)).run()
        assert ("set_frame", 1, count) in workbench.calls and report["frames"]["summed"] == count


def test_frames_that_were_asked_for_are_used_and_a_whole_series_is_not_called_its_end(tmp_path: Path) -> None:
    catalog, workbench, _calibrator = setup(tmp_path, frames=10)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, sum_frames=10)).run()
    assert ("set_frame", 1, 10) in workbench.calls
    why = decision(report, "frames")["why"]
    assert why == "as asked: all 10 frames are summed, so this is the whole series, not its final state"

    catalog, workbench, _calibrator = setup(tmp_path / "three", frames=10)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, sum_frames=3)).run()
    assert ("set_frame", 8, 3) in workbench.calls
    assert decision(report, "frames")["why"] == "as asked: the last 3 of 10 frames are summed"

    catalog, workbench, _calibrator = setup(tmp_path / "one", frames=10)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, frame=2)).run()
    assert ("set_frame", 2, 2) in workbench.calls  # a frame without a count: the default count from that frame
    assert decision(report, "frames")["why"] == (
        "the frame as asked; 2 frames are summed from it by default (sum_frames=1 or --sum 1: that frame alone)"
    )
    catalog, workbench, _calibrator = setup(tmp_path / "both", frames=10)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, frame=2, sum_frames=1)).run()
    assert ("set_frame", 2, 1) in workbench.calls and decision(report, "frames")["why"] == "as asked"

    catalog, workbench, _calibrator = setup(tmp_path / "single", frames=1)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4)).run()
    assert not any(step[0] == "set_frame" for step in workbench.calls)
    assert not any(item["what"] == "frames" for item in report["decisions"])


def test_a_calibrant_header_wavelength_is_named_but_not_taken_without_the_energy(tmp_path: Path) -> None:
    import fabio

    catalog, _workbench, calibrator = setup(tmp_path)
    tiff = tmp_path / "beamtime" / "raw" / "calib" / "AgBH_00001.tif"
    header = {"WaveLength": "1e-10", "PSize_1": "0.0001", "PSize_2": "0.0001"}
    fabio.edfimage.EdfImage(data=agbh_image().astype("int32"), header=header).write(str(tiff.with_suffix(".edf")))
    tiff.unlink()
    stopped = StandardPipeline(catalog).run()
    assert not stopped["ok"] and calibrator.calls == []
    energy = next(item for item in stopped["needs_attention"] if item["item"] == "X-ray energy")
    assert energy["option"] == "energy_kev" and "AgBH_00001.edf gives λ = 1 Å (12.4 keV)" in energy["why"]


def test_the_pipeline_names_what_only_a_person_can_answer(tmp_path: Path) -> None:
    catalog, _workbench, calibrator = setup(tmp_path)
    stopped = StandardPipeline(catalog).run()
    assert not stopped["ok"] and calibrator.calls == []
    energy = next(item for item in stopped["needs_attention"] if item["item"] == "X-ray energy")
    assert energy["option"] == "energy_kev"

    catalog, _workbench, _calibrator = setup(tmp_path / "second")
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4)).run()
    assert report["ok"]
    question = next(item for item in report["needs_attention"] if item["option"] == "incidence_deg")
    assert "0°" in question["why"]
    text = pipeline_markdown(report)
    assert text.index("Needs attention") < text.index("Geometry") and "--incidence-deg" in text
    assert "NEEDS INPUT" in text


def test_the_baseline_is_an_optional_tool_and_every_other_tool_stays_available(tmp_path: Path) -> None:
    root = tmp_path / "beamtime" / "raw"
    frame = touch(root / "film" / "film_00001_m01.nxs", "x")
    save_tiff(root / "calib" / "AgBH_00001.tif", agbh_image())
    workbench = SeriesWorkbench(frame)
    goals = AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO, instructions="alpha_i = 0.2 deg, 12.4 keV", ring_q=0.8)
    catalog = ToolCatalog(workbench, goals, RunResults(), explorer=LocalFileExplorer(), calibrator=FakeCalibrator())
    assert "run_standard_pipeline" in [tool["name"] for tool in catalog.definitions()]

    outcome = catalog.execute(call("run_standard_pipeline"))
    baseline = json.loads(outcome.content)
    assert not outcome.is_error and outcome.summary.startswith("baseline done")
    assert baseline["ok"] and besides_refraction(baseline) == [] and "tables" not in baseline
    assert decision(baseline, "requested ring")["decision"] == "q ≈ 0.8 Å⁻¹"  # the user's ring, though not among the strongest
    assert any(abs(ring["q"] - 0.8) < 0.05 for ring in baseline["rings"])
    assert catalog.results.pipeline["tables"]["peaks"]  # the full tables stay in the results
    # Its choices are defaults: the start of the series is one call away.
    assert not catalog.execute(call("set_frame", frame=1, sum=10)).is_error and workbench.calls[-1] == ("set_frame", 1, 10)
    assert not catalog.execute(call("find_peaks", curve="out_of_plane")).is_error


def test_a_declined_geometry_stops_the_baseline_without_asking_again(tmp_path: Path) -> None:
    root = tmp_path / "beamtime" / "raw"
    frame = touch(root / "film" / "film_00001_m01.nxs", "x")
    save_tiff(root / "calib" / "AgBH_00001.tif", agbh_image())
    save_tiff(root / "calib" / "AgBH_00002.tif", agbh_image(seed=4))
    confirmer = Confirmer(answer=False)
    catalog = ToolCatalog(
        SeriesWorkbench(frame), AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_CONFIRM, instructions="12.4 keV"),
        RunResults(), explorer=LocalFileExplorer(), calibrator=FakeCalibrator(), confirmer=confirmer,
    )
    baseline = json.loads(catalog.execute(call("run_standard_pipeline")).content)
    assert not baseline["ok"] and len(confirmer.questions) == 1
    assert [item["item"] for item in baseline["needs_attention"]] == ["geometry"]


def test_a_saved_poni_is_used_before_fitting_images_and_the_frames_energy_wins(tmp_path: Path) -> None:
    catalog, workbench, calibrator = setup(tmp_path)
    touch(tmp_path / "beamtime" / "processed" / "agbh.poni", POOR_AGBH)  # 1 Å = 12.4 keV, 100 mm, 100 µm
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=10.0, incidence_deg=0.2)).run()

    assert report["ok"] and calibrator.calls == []
    assert decision(report, "geometry")["decision"] == "from agbh.poni"
    values = next(item for item in workbench.calls if item[0] == "use_geometry")[1]
    assert values["distance_mm"] == pytest.approx(100.0) and values["wavelength_angstrom"] == pytest.approx(12.398419843320026 / 10.0)
    assert report["calibration_quality"]["assessment"].startswith("a saved calibration file")


@pytest.mark.parametrize("energy", [None, 10.0])
def test_energy_change_keeps_the_file_geometry_and_both_pixel_axes(tmp_path, energy):
    catalog, bench, _ = setup(tmp_path)
    text = (POOR_AGBH.replace("Distance: 0.1", "Distance: 1.00027")
            .replace('"pixel1": 0.0001,', '"pixel1": 0.000125,')
            .replace("Poni1: 0.025", "Poni1: 0.0194375").replace("Poni2: 0.02", "Poni2: 0.016025"))
    poni = touch(bench.frame.parent / "beam.poni", text)
    # This fake normally returns a hard-coded wavelength. Mirror Analyze's status for the report.
    status = bench.status

    def applied_status():
        result = status()
        if bench.geometry:
            result["geometry"] = dict(bench.geometry, wavelength_A=bench.geometry["wavelength_angstrom"],
                                      beam_center_px=[bench.geometry["beam_center_x_px"], bench.geometry["beam_center_y_px"]])
        return result

    bench.status = applied_status
    options = PipelineOptions(energy_kev=energy, incidence_deg=.2, calibration=str(poni), stop_after_geometry=True)
    report = StandardPipeline(catalog, options).run()
    assert report["ok"]
    applied = next(args for name, args, *_ in bench.calls if name == "use_geometry")
    assert applied["distance_mm"] == pytest.approx(1000.27, abs=1e-10)
    assert applied["beam_center_x_px"] == pytest.approx(160.25, abs=1e-10)
    assert applied["beam_center_y_px"] == pytest.approx(155.5, abs=1e-10)
    assert [applied["pixel_size_x_m"], applied["pixel_size_y_m"]] == pytest.approx([.0001, .000125])
    assert applied["wavelength_angstrom"] == pytest.approx(12.398419843320026 / energy if energy else 1)
    original = report["calibration"]
    assert original["wavelength_angstrom"] == pytest.approx(1)
    assert original["distance_mm"] == pytest.approx(1000.27, abs=1e-10)
    assert original["beam_center_px"] == pytest.approx([160.25, 155.5], abs=1e-10)
    assert original["pixel_size_um"] == pytest.approx([100, 125])
    if energy:
        from src.gimap.features.assistant.application import pipeline_markdown
        assert "calibration λ 1 Å, applied λ 1.239842 Å" in pipeline_markdown(report)


def test_batch_change_of_energy_preserves_pixel_axes_tilt_and_roll(tmp_path):
    catalog, bench, _ = setup(tmp_path)
    record = dict(from_file=True, source_image="beam.poni", energy_kev=12.398419843320026, wavelength_angstrom=1,
                  distance_mm=1000.27, beam_center_px=[160.25, 155.5], pixel_size_um=[100, 125],
                  sample_roll_deg=2.125, detector_tilt={"rot1_rad": .00245})
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=10, incidence_deg=.2, geometry=record,
                                                       stop_after_geometry=True)).run()
    assert report["ok"]
    assert bench.geometry["wavelength_angstrom"] == pytest.approx(1.2398419843320026)
    assert bench.geometry["incidence_deg"] == .2 and bench.geometry["sample_roll_deg"] == 2.125
    assert bench.geometry["detector_tilt"] == record["detector_tilt"]
    assert bench.geometry["pixel_size_y_m"] == pytest.approx(.000125)
    assert record["wavelength_angstrom"] == 1


@pytest.mark.parametrize("given", [10., None])
def test_desktop_does_not_inherit_the_last_energy_when_a_local_file_can_be_read(tmp_path, given):
    catalog, bench, _ = setup(tmp_path)
    path = touch(bench.frame.parent / "beam.poni", POOR_AGBH)
    status = bench.status
    previous = 1. if given else 1.2398419843320026
    note = "" if given else " (made at 12.3984 keV; the frame's 10 keV used)"
    bench.status = lambda: dict(status(), geometry=bench.geometry or dict(resolved_by="matched", wavelength_A=previous),
                                profile_source=f"automatic analysis: beam.poni{note} [{path}]")
    options = PipelineOptions(energy_kev=given, incidence_deg=.2, confirm_external_calibration=True,
                              stop_after_geometry=True)
    report = StandardPipeline(catalog, options).run()
    assert report["ok"] and bench.geometry is not None
    assert bench.geometry["wavelength_angstrom"] == pytest.approx(1.2398419843320026 if given else 1.)
    assert report["calibration"]["wavelength_angstrom"] == pytest.approx(1.)


def test_a_saved_instrument_profile_is_kept(tmp_path: Path) -> None:
    workbench = FakeWorkbench()
    catalog = ToolCatalog(workbench, AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO), RunResults())
    report = StandardPipeline(catalog).run()
    assert report["ok"] and "kept the instrument profile" in decision(report, "geometry")["decision"]
    assert not any(step["tool"] == "find_calibration_files" for step in report["steps"])
    assert besides_refraction(report) == []  # the profile has αi
    assert "the person's own calibration" in decision(report, "geometry")["why"]


def test_a_profile_made_from_a_calibration_nobody_named_is_not_called_the_persons_own(monkeypatch) -> None:
    """A profile saved earlier from the .poni beside a frame (or a search) was found, not chosen: the decision says
    so and where to replace it, instead of calling it the person's own calibration."""
    workbench = FakeWorkbench()
    status = workbench.status
    monkeypatch.setattr(workbench, "status", lambda: {**status(), "geometry": {
        **status()["geometry"], "calibration_origin": "automatic_search"}})
    catalog = ToolCatalog(workbench, AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO), RunResults())
    report = StandardPipeline(catalog).run()
    kept = decision(report, "geometry")
    assert "kept the instrument profile" in kept["decision"]
    assert "found without being named" in kept["why"] and "own calibration" not in kept["why"]


def test_the_ring_left_on_screen_is_the_strongest_one_analysed(monkeypatch) -> None:
    """Several rings are fitted in turn; I(χ) on screen ends on the ring the report leads with, not the last one."""
    import tests.assistant_fakes as fakes

    strong_first = ((0.40, 0.030, 900.0, 20.0, 900.0), *fakes.PEAKS[1:])
    monkeypatch.setattr(fakes, "PEAKS", strong_first)
    workbench = FakeWorkbench()
    catalog = ToolCatalog(workbench, AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO), RunResults())
    report = StandardPipeline(catalog).run()
    strongest = next(ring for ring in report["rings"] if ring.get("strongest_by_area"))
    assert len(report["rings"]) > 1 and strongest is not report["rings"][-1]
    assert workbench.chi_window[0] < 0.40 < workbench.chi_window[1]


def test_a_ring_that_does_not_stand_above_its_background_has_rdoc_and_no_f() -> None:
    """As Results ▸ Orientation and Batch Export: the q asked for, where no ring stands above the background, gives
    rDoC and the reason, not an f, a systematic range or a pole fit; the rings found keep theirs."""
    workbench = FakeWorkbench()
    note = "f not determined: rDoC is not above 3 times its error (no ring above the background in this frame)"

    def pole_figure(background=None, model="gaussian", chi0_deg=None, chi_max=None) -> dict:
        low, high = workbench.chi_window
        empty = low < 1.0 < high
        return {"ok": True, "model": model, "values": {"herman": 0.4, "oriented_fraction": 0.3},
                "errors": {"herman": 0.1, "oriented_fraction": 0.1}, "herman_measured": 0.35, "quality_reasons": [],
                "reduced_chi2": 1.2, "at_bound": ["fwhm_deg"] if empty else [],
                **({"systematics": {"range": [0.2, 0.5]}} if empty else {}),
                "relative_crystallinity": {"measured": 0.002, "measured_err": 0.004, "filled": 0.003},
                "ring_excess": {"sigmas": 0.5 if empty else 9.0}, "ring_not_determined": note if empty else None}

    workbench.pole_figure = pole_figure
    catalog = ToolCatalog(workbench, AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO), RunResults())
    report = StandardPipeline(catalog, PipelineOptions(ring_q=1.0)).run()
    asked = next(ring for ring in report["rings"] if ring["q_window"][0] < 1.0 < ring["q_window"][1])
    pole = asked["pole_figure"]
    assert asked["herman"] is None and asked["reason"] == note and not asked.get("texture")
    assert not pole["ok"] and "herman" not in pole and pole["herman_measured"] is None and "systematics" not in pole
    assert pole["reduced_chi2"] is None and pole["at_bound"] == [] and asked.get("herman_thick_film") is None
    assert pole["relative_crystallinity"]["measured"] == 0.002 and pole["relative_crystallinity"]["filled"] is None
    assert any(ring["herman"] is not None and ring["pole_figure"]["ok"] for ring in report["rings"] if ring is not asked)
    text = pipeline_markdown(report)
    assert note in text and "Relative crystallinity (rDoC) not determined: 0.0020 ± 0.0040 is not above 3 times" in text
    from src.gimap.shared.orientation_notes import NO_EXCESS, NO_RING
    from src.gimap.features.assistant.presentation.guided_tables import ring_summary
    from src.gimap.features.assistant.presentation.guided_words import SENTENCES

    headline, _details = ring_summary(asked)
    assert note in headline and "rDoC" in headline and "f =" not in headline
    assert note == NO_RING and NO_EXCESS in SENTENCES  # (Analyze's words, shared: translated in the panel too)


def test_set_frame_counts_from_the_end_and_never_sums_past_the_last_frame(tmp_path: Path) -> None:
    catalog, workbench, _calibrator = setup(tmp_path, frames=257)
    for arguments, expected in (
        ({"frame": -1, "sum": 10}, (248, 10)),
        ({"frame": 254, "sum": 10}, (248, 10)),
        ({"frame": 1}, (1, 1)),
        ({"frame": 0, "sum": 5000}, (1, 257)),
        ({"frame": -3}, (255, 1)),
    ):
        outcome = catalog.execute(call("set_frame", **arguments))
        assert not outcome.is_error and workbench.calls[-1] == ("set_frame", *expected), (arguments, outcome.summary)
    assert outcome.summary == "frame 255 of 257"


def test_a_batch_summary_lists_lines_every_frame_shares(tmp_path: Path) -> None:
    reports = []
    for name in ("a", "b"):
        catalog, _workbench, _calibrator = setup(tmp_path / name)
        reports.append(StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, incidence_deg=0.2)).run())
    text = batch_markdown(reports)
    assert "| film_00001_m01.nxs | completed with checks | 248–257 of 257 |" in text  # the film's αc at αi = 0.2°
    assert "Lines at the same q" in text and "0.4" in text


def test_mcp_over_stdio_answers_line_by_line() -> None:
    seen = []

    def call_tool(name, arguments):
        seen.append((name, arguments))
        return ToolOutcome(json.dumps({"echo": arguments}), "ok")

    tools = [{"name": "echo", "description": "Echo.", "input_schema": {"type": "object"}}]
    dispatcher = McpDispatcher(tools, call_tool, instructions="Use echo.")
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "echo", "arguments": {"q": "1.65 Å⁻¹"}}},
    ]
    reader = io.BytesIO(b"".join(json.dumps(item, ensure_ascii=False).encode("utf-8") + b"\n" for item in messages) + b"not json\n")
    writer = io.BytesIO()
    serve_stdio(dispatcher, reader, writer)
    answers = [json.loads(line) for line in writer.getvalue().decode("utf-8").splitlines()]
    assert [answer.get("id") for answer in answers] == [1, 2, 3, None]
    assert answers[0]["result"]["instructions"] == "Use echo." and answers[1]["result"]["tools"][0]["name"] == "echo"
    assert json.loads(answers[2]["result"]["content"][0]["text"]) == {"echo": {"q": "1.65 Å⁻¹"}}
    assert answers[3]["error"]["code"] == -32700 and seen == [("echo", {"q": "1.65 Å⁻¹"})]


def test_the_command_line_pipeline_analyses_real_images_end_to_end(tmp_path: Path) -> None:
    from src.gimap.app.headless_assistant import analyse_frames, serve_mcp_stdio

    root = tmp_path / "beamtime" / "raw"
    frame = save_tiff(root / "P3HT_film" / "P3HT_00012.tif", giwaxs_frame())
    save_tiff(root / "calib" / "AgBH_00001.tif", agbh_image())
    notes = f"Energy: {ENERGY_KEV:.4f} keV, alpha_i = 0.2 deg, pixel size 100 um"
    out = tmp_path / "out"
    # The synthetic detector reaches only about 18° of 2θ, which Auto reads as small-angle: ask for GIWAXS.
    reports = analyse_frames([str(frame)], PipelineOptions(notes=notes, technique="giwaxs"), out, saved_profiles=False)

    report = reports[0]
    assert report["ok"] and {item["item"] for item in report["needs_attention"]} == {"refraction"}
    assert decision(report, "geometry")["decision"] == "calibrated from AgBH_00001.tif"
    assert decision(report, "technique")["why"].startswith("forced")
    assert report["measurement"] == "giwaxs" and report["geometry"]["incidence_deg"] == pytest.approx(0.2)
    found = [peak["q"] for peak in report["peaks"]]
    for expected in (0.40, 0.80, 1.10):
        assert min(abs(q - expected) for q in found) < 0.02, found
    folder = out / "P3HT_00012"
    for name in ("report.md", "report.json", "radial.csv", "qmap.png"):
        assert (folder / name).is_file(), name
    assert "P3HT_00012.tif | completed with checks" in (out / "summary.md").read_text(encoding="utf-8")  # the film's αc

    # The same tools over MCP stdio, as Codex or Claude Code would call them.
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "find_peaks", "arguments": {"curve": "radial"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "open_frame", "arguments": {"path": str(frame), "notes": notes}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "run_standard_pipeline", "arguments": {"out_dir": str(tmp_path / "mcp_out"), "technique": "giwaxs"}}},
        # The baseline is a start, not the end: the other tools stay available on the same frame.
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "ring_orientation", "arguments": {"q_center": 1.1}}},
    ]
    reader = io.BytesIO(b"".join(json.dumps(item).encode("utf-8") + b"\n" for item in requests))
    writer = io.BytesIO()
    serve_mcp_stdio(saved_profiles=False, reader=reader, writer=writer)
    answers = {answer["id"]: answer for answer in map(json.loads, writer.getvalue().decode("utf-8").splitlines())}
    tools = {tool["name"]: tool for tool in answers[2]["result"]["tools"]}
    assert next(iter(tools)) == "open_frame" and "submit_report" not in tools
    assert "out_dir" in tools["run_standard_pipeline"]["inputSchema"]["properties"]
    assert answers[3]["result"]["isError"] and "open_frame" in answers[3]["result"]["content"][0]["text"]
    assert not answers[4]["result"]["isError"]
    pipeline = json.loads(answers[5]["result"]["content"][0]["text"])
    assert pipeline["ok"] and "tables" not in pipeline
    assert {item["item"] for item in pipeline["needs_attention"]} == {"refraction"}
    assert (tmp_path / "mcp_out" / "report.md").is_file() and len(pipeline["outputs"]) >= 4
    ring = json.loads(answers[6]["result"]["content"][0]["text"])
    assert not answers[6]["result"]["isError"] and ring["coverage"] > 0.5


@pytest.mark.parametrize("energy", [None, 10.0])
def test_exported_calibration_json_preserves_full_tilt_on_first_frame_and_reuse(tmp_path, energy):
    import math
    from src.gimap.features.calibration.bootstrap import create_headless_calibration
    from src.gimap.features.calibration.domain.instrument_profile import calibration_poni_text
    from src.gimap.features.calibration.domain.models import CalibrationCandidate, CalibrationResult
    from src.gimap.features.calibration.infrastructure.adapters.serialization import save_calibration

    catalog, bench, _ = setup(tmp_path)
    catalog.calibrator = create_headless_calibration()
    angles = (13.001254, -6.128374, .0123481)
    candidate = CalibrationCandidate(
        "agbh", 199.7281, 202.9514, 321.384061, matched_ring_count=6, rms_residual_px=.25,
        confidence="High", tilt_refined=True, rot1_deg=angles[0], rot2_deg=angles[1], rot3_deg=angles[2],
    )
    result = CalibrationResult(
        str(tmp_path / "standard.tif"), 12, 24, "abc", 12., 12.398419843320026 / 12., "Detector",
        75e-6, 125e-6, candidate, [candidate], "2026-01-01T00:00:00Z", metadata={"image_shape": [400, 400]},
    )
    path = bench.frame.parent / "test.gimap-calibration.json"
    save_calibration(result, path)
    options = dict(incidence_deg=.2, energy_kev=energy, stop_after_geometry=True)
    report = StandardPipeline(catalog, PipelineOptions(calibration=str(path) if energy else None, **options)).run()
    assert report["ok"], report.get("attention")
    original = report["calibration"]
    applied = bench.geometry
    assert original["rotations_deg"] == pytest.approx(angles, abs=1e-12)
    assert applied.get("detector_tilt") == pytest.approx(original["detector_tilt"], rel=1e-14)
    for i, angle in enumerate(angles, 1):
        assert applied["detector_tilt"][f"rot{i}_rad"] == pytest.approx(math.radians(angle), abs=1e-14)
    for source in (dict(geometry=original), dict(calibration=str(touch(tmp_path / "beam.poni", calibration_poni_text(result))))):
        other, frame, _ = setup(tmp_path / ("batch" if "geometry" in source else "reference"))
        check = StandardPipeline(other, PipelineOptions(**source, **options)).run()
        assert check["ok"], check.get("attention")
        for key in ("beam_center_x_px", "beam_center_y_px", "distance_mm", "wavelength_angstrom",
                    "pixel_size_x_m", "pixel_size_y_m"):
            assert frame.geometry[key] == pytest.approx(applied[key], rel=1e-12)
        for key in ("rot1_rad", "rot2_rad", "rot3_rad", "poni1_m", "poni2_m", "distance_m"):
            assert frame.geometry["detector_tilt"][key] == pytest.approx(applied["detector_tilt"][key], abs=1e-14)

    # The same path may now hold a legacy record with no rotation keys.
    candidate.tilt_refined = False
    candidate.rot1_deg = candidate.rot2_deg = candidate.rot3_deg = 0.
    save_calibration(result, path)
    assert "rot1_deg" not in json.loads(path.read_text(encoding="utf-8"))["selected_candidate"]
    catalog._tool_inspect_file(str(path))
    assert not catalog.inspected_geometry(str(path)).get("detector_tilt")


@pytest.mark.parametrize("kind", ["poni", "json", "batch", "search"])
def test_unverified_geometry_stops_before_a_fallback_or_profile_write(tmp_path, kind):
    from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS

    catalog, bench, calibrator = setup(tmp_path)
    record = dict(calibrator.calibrate("reference.tif", standard="agbh", energy_kev=12),
                  insufficient_support=True, confidence="Unverified")
    calibrator.calls.clear()
    kwargs = {}
    if kind == "batch":
        kwargs["geometry"] = record
    elif kind == "json":
        path = touch(bench.frame.parent / "test.gimap-calibration.json", '{"format":"gimap-geometry-calibration"}')
        calibrator.read_result = lambda _: record
        kwargs["calibration"] = str(path)
    else:
        path = touch(bench.frame.parent / "standard.poni", f"# {UNVERIFIED_RINGS}\n{POOR_AGBH}")
        if kind != "search":
            kwargs["calibration"] = str(path)
    report = StandardPipeline(catalog, PipelineOptions(incidence_deg=.2, **kwargs)).run()
    assert not report["ok"] and not report["failed"]
    assert any("Fewer than two rings" in item["why"] for item in report["needs_attention"])
    assert not calibrator.calls and not bench.geometry
    assert not any(c[0] == "use_geometry" for c in bench.calls)
    if kind != "batch":
        from src.gimap.features.assistant.application.models import ToolInputError
        with pytest.raises(ToolInputError, match="Unverified geometry"):
            catalog._geometry_values(dict(source="file", path=str(path)))


def test_an_open_question_without_an_option_carries_its_next_step_into_the_summary() -> None:
    """The αi a frame measures alone is a question without a command-line option: the batch summary gives its report's
    next step, for that frame only (the other frames of a growth series keep their angle)."""
    from src.gimap.features.assistant.application.pipeline_report import batch_markdown
    from src.gimap.features.assistant.application.pipeline_roll import FRAME_INCIDENCE_ITEM, UNCORROBORATED_HINT
    from tests.test_release_assistant_pipeline import ALPHA_GISAXS, _gisaxs

    values = {"rounded": "0.5", "option": "0.5", "reference": "0.4"}
    hint = UNCORROBORATED_HINT.format(**values)
    measured = {"item": FRAME_INCIDENCE_ITEM, "why": "The frame estimate αi = 0.5004 ± 0.0065° rests on the "
                "specular-like spot alone.", "option": None, "hint": hint}
    lines = batch_markdown([_gisaxs("growth_0003.tif"), _gisaxs("growth_0004.tif", needs_attention=[measured]),
                            _gisaxs("growth_0005.tif", needs_attention=[ALPHA_GISAXS])]).splitlines()
    at = lines.index(f"- **{FRAME_INCIDENCE_ITEM}** — {measured['why']}")
    assert lines[at + 1] == f"  - next step, for these frames only: {hint}"
    assert lines[at + 2] == "  - asked for: growth_0004.tif"
    asked = lines.index("- **incidence angle αi** — " + ALPHA_GISAXS["why"] + " → `--incidence-deg A`")
    assert lines[asked + 1].startswith("  - asked for:")  # an option is the next step already


def test_a_frame_estimate_too_close_to_zero_says_what_the_frame_gave() -> None:
    """A short distance makes a pixel span 0.1° of exit angle: the shadow edge of a frame at αi = 0.32° then gives
    0.30 ± 0.10°, within three errors of 0°. The decision and the αi question say so instead of "unresolved"."""
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.application.pipeline_roll import coarse_estimate, incidence_reason
    from src.gimap.features.assistant.presentation.guided_words import words

    record = {"deg": None, "error_deg": None, "method": "unavailable", "reference_deg": None,
              "reference_source": "missing", "decision": "unresolved", "specular": None, "yoneda": None,
              "horizon": {"deg": 0.2985, "error_deg": 0.0996, "position_px": [333.0, 392.0], "details": {}}}
    said = incidence_reason(record)
    assert said == ("no nominal αi. The frame estimate from the shadow edge, αi = 0.30 ± 0.10°, lies within three of "
                    "its errors of 0°: too coarse to supply αi.")
    assert coarse_estimate(dict(record, method="disagreement")) is None  # (estimates that disagree are said so)
    assert coarse_estimate(dict(record, horizon=None)) is None
    assert incidence_reason(dict(record, horizon=None)).endswith("The frame estimate is unresolved (unavailable).")
    apply_language("zh")
    try:
        assert "帧上阴影边缘给出的估计 αi = 0.30 ± 0.10°，离 0° 不到其误差的三倍" in words(coarse_estimate(record))
    finally:
        apply_language("en")

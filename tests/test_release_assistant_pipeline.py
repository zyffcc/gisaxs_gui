"""Release 0.1.0, the automatic analysis without a window: what a report says and how a batch is summed up.

A calibration nobody named is said to be found by the search, with its full path and where it lies (no
question, no other exit code); a batch summary is titled by what ran and holds the GISAXS frames' results;
the question about a missing αi is worded for the technique that ran; the fit solutions table says its units.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.gimap.features.assistant.application import (
    PipelineOptions,
    StandardPipeline,
    batch_markdown,
    fit_solutions_csv,
    found_by_search,
    pipeline_markdown,
)
from src.gimap.features.assistant.application.pipeline_geometry import INCIDENCE_MISSING, SEARCHED
from src.gimap.features.assistant.application.pipeline_report import technique_run
from tests.test_assistant_calibration import POOR_AGBH, touch
from tests.test_assistant_pipeline import setup
from tests.assistant_fakes import besides_refraction

# -- a calibration the search found (R3, R78) -------------------------------------------------------------


def _searched(report: dict) -> list[dict]:
    return [item for item in report["decisions"] if item["what"] == SEARCHED]


def _with_distance(report: dict) -> dict:
    """The report with a detector distance: the tests' workbench reports a geometry without one, and the
    Geometry section of report.md is written only for a geometry that has it."""
    return {**report, "geometry": {**report["geometry"], "distance_mm": 300.0, "beam_center_px": [512.0, 900.0]}}


def test_a_calibration_found_in_a_sibling_folder_is_said_to_be_searched_and_asks_nothing(tmp_path: Path) -> None:
    from tools import gimap_agent

    catalog, _workbench, _calibrator = setup(tmp_path)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, incidence_deg=0.2)).run()

    assert report["ok"] and besides_refraction(report) == []  # information only: nothing more is asked
    assert gimap_agent.exit_code([report]) == gimap_agent.EXIT_QUESTIONS  # but the film's αc at αi = 0.2°
    (said,) = _searched(report)
    image = tmp_path / "beamtime" / "raw" / "calib" / "AgBH_00001.tif"
    assert Path(said["decision"]).is_absolute() and Path(said["decision"]).samefile(image)  # the full path
    assert said["why"] == "sibling folder calib, seen from the frame's folder"
    # The sentences other code and tests read are as they were, the new line comes after them.
    geometry = [item for item in report["decisions"] if item["what"] == "geometry"]
    assert geometry[0]["decision"] == "calibrated from AgBH_00001.tif" and geometry[0]["why"].startswith("good")
    assert report["decisions"].index(said) > report["decisions"].index(geometry[0])
    assert found_by_search(report) is said
    text = pipeline_markdown(_with_distance(report))
    found = next(line for line in text.splitlines() if line.startswith("- found by the automatic search"))
    assert said["decision"] in found and "sibling folder calib" in found
    assert text.index("- source: AgBH_00001.tif") < text.index(found) < text.index("- quality: good")
    assert f"- **{SEARCHED}**: {said['decision']} — sibling folder calib" in text  # and among the Decisions


def test_a_calibration_file_three_folders_up_is_adopted_and_the_report_says_from_where(tmp_path: Path) -> None:
    """The case of the release audit: a ready .poni of another folder tree is used as saved; the person reads
    where it came from, and since the user test of 0.2.0 it is an open item with its path (a file adopted without
    a check against a standard image, from a folder that is not the frame's: never plain OK)."""
    catalog, _workbench, calibrator = setup(tmp_path)
    poni = touch(tmp_path / "data" / "saxs" / "agbh.poni", POOR_AGBH)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=10.0, incidence_deg=0.2)).run()

    assert report["ok"] and calibrator.calls == []
    (asked,) = besides_refraction(report)
    assert asked["item"] == SEARCHED and asked["option"] == "calibration" and "agbh.poni" in asked["why"]
    (said,) = _searched(report)
    assert Path(said["decision"]).samefile(poni)
    assert said["why"] == "folder data three levels up, subfolder data/saxs, seen from the frame's folder"
    assert report["calibration_quality"]["assessment"].startswith("a saved calibration file")
    assert "found by the automatic search, named by nobody" in pipeline_markdown(_with_distance(report))


def test_a_calibration_the_person_named_or_a_kept_profile_is_not_called_searched(tmp_path: Path) -> None:
    from src.gimap.features.assistant.application import GOALS, PERMISSION_AUTO, AnalysisGoals, RunResults, ToolCatalog
    from tests.assistant_fakes import FakeWorkbench

    catalog, _workbench, _calibrator = setup(tmp_path)
    poni = touch(tmp_path / "data" / "saxs" / "agbh.poni", POOR_AGBH)
    named = StandardPipeline(catalog, PipelineOptions(calibration=str(poni), energy_kev=10.0, incidence_deg=0.2)).run()
    assert named["ok"] and _searched(named) == [] and found_by_search(named) is None
    assert "found by the automatic search" not in pipeline_markdown(_with_distance(named))

    noted, _workbench, _calibrator = setup(tmp_path / "noted")  # named in the notes: the person's own too
    image = tmp_path / "noted" / "beamtime" / "raw" / "calib" / "AgBH_00001.tif"
    notes = f"12.4 keV, alpha_i = 0.2 deg, calibration {image}"
    by_notes = StandardPipeline(noted, PipelineOptions(notes=notes)).run()
    assert by_notes["ok"] and _searched(by_notes) == []

    kept = ToolCatalog(FakeWorkbench(), AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO), RunResults())
    profile = StandardPipeline(kept).run()
    assert profile["ok"] and _searched(profile) == []


def test_later_frames_of_a_batch_and_its_summary_say_that_the_calibration_was_searched(tmp_path: Path) -> None:
    first, _workbench, _calibrator = setup(tmp_path / "a")
    pipeline = StandardPipeline(first, PipelineOptions(energy_kev=12.4, incidence_deg=0.2))
    one = pipeline.run()
    assert pipeline.calibration["found_by_search"]["frame"] == "film_00001_m01.nxs"
    second, _workbench, calibrator = setup(tmp_path / "b")
    two = StandardPipeline(second, PipelineOptions(energy_kev=12.4, incidence_deg=0.2, geometry=pipeline.calibration)).run()

    assert two["ok"] and calibrator.calls == [] and besides_refraction(two) == []
    (again,) = _searched(two)
    assert again["decision"] == _searched(one)[0]["decision"]
    assert again["why"] == ("sibling folder calib, seen from the folder of film_00001_m01.nxs, "
                            "the frame it was searched for")
    summary = batch_markdown([one, two])
    notes = [line for line in summary.splitlines() if line.startswith("Calibration found by the automatic search")]
    assert len(notes) == 1 and again["decision"] in notes[0] and "2 frame(s)" in notes[0]
    asked = summary.split("## Open questions")[1] if "## Open questions" in summary else ""
    assert "**refraction**" in asked and SEARCHED not in asked  # said, not asked (only the film's αc is asked)


# -- the summary of a batch (R11, R77) --------------------------------------------------------------------

ALPHA_GIWAXS = {"item": "incidence angle αi", "why": INCIDENCE_MISSING["giwaxs"], "option": "incidence_deg", "hint": ""}
ALPHA_GISAXS = {"item": "incidence angle αi", "why": INCIDENCE_MISSING["gisaxs"], "option": "incidence_deg", "hint": ""}


def _giwaxs(name: str = "film.tif", **extra) -> dict:
    report = {
        "ok": True, "procedure": "giwaxs", "frame": name, "geometry": {"source": "agbh.poni"},
        "peaks": [{"q": 0.899}, {"q": 1.409, "caveat": "weak: barely above the noise"}],
        "rings": [{"q": 0.899, "herman": 0.61}], "needs_attention": [],
        "decisions": [{"what": "technique", "decision": "GIWAXS", "why": "detected"}],
    }
    return {**report, **extra}


def _gisaxs(name: str = "dots.tif", **extra) -> dict:
    report = {
        "ok": True, "procedure": "gisaxs", "frame": name, "geometry": {"source": "galaxi.poni"}, "needs_attention": [],
        "decisions": [{"what": "technique", "decision": "GISAXS", "why": "detected"}],
        "gisaxs": {
            "halves": {"side": "mean"}, "spacing": {"q": 0.0117, "distance_nm": 53.5, "kind": "shoulder"},
            "fit": {"solutions": [{"model": "sphere", "chi2": 1.31, "components": [{"R": 9.4, "D": 53.4}]}]},
        },
    }
    return {**report, **extra}


NO_GEOMETRY = {
    "ok": False, "procedure": "giwaxs", "frame": "lonely.tif", "geometry": {"source": ""},
    "decisions": [{"what": "technique", "decision": "none", "why": "no geometry"}],
    "needs_attention": [{"item": "calibration", "why": "No calibration candidate gave a good geometry.",
                         "option": "calibration", "hint": ""}],
}
UNREADABLE = {"ok": False, "frame": "missing.tif", "error": "No such file: missing.tif", "needs_attention": []}


def test_a_batch_summary_is_titled_by_the_procedure_that_ran() -> None:
    assert [technique_run(report) for report in (_giwaxs(), _gisaxs(), NO_GEOMETRY, UNREADABLE)] == [
        "giwaxs", "gisaxs", None, None]
    assert batch_markdown([_giwaxs(), _giwaxs("b.tif")]).startswith("# GIWAXS — batch\n")
    assert batch_markdown([_gisaxs(), _gisaxs("b.tif")]).startswith("# GISAXS — batch\n")
    assert batch_markdown([_giwaxs(), _gisaxs()]).startswith("# GIMaP — batch\n")
    # Nothing got a technique (no geometry, a file that cannot be read): neither GIWAXS nor GISAXS.
    nothing = batch_markdown([NO_GEOMETRY, UNREADABLE])
    assert nothing.startswith("# GIMaP — batch\n") and "peaks q" not in nothing and "##" not in nothing.split("## Open questions")[0]
    assert "| lonely.tif | needs input | — | calibration |" in nothing
    assert "| missing.tif | error: No such file: missing.tif | — | — |" in nothing
    assert "- **calibration** — No calibration candidate gave a good geometry. → `--calibration PATH`" in nothing
    # One procedure ran: the frames it did not run on are rows of its table, as before.
    one = batch_markdown([NO_GEOMETRY, _giwaxs(), UNREADABLE])
    assert one.startswith("# GIWAXS — batch\n") and "##" not in one.split("## Open questions")[0]
    assert "| lonely.tif | needs input | 1 | — | — | — | calibration |" in one
    assert "| film.tif | OK | 1 | agbh.poni | 0.899, 1.41* | 0.899: 0.61 | — |" in one
    assert batch_markdown([_gisaxs(), UNREADABLE]).startswith("# GISAXS — batch\n")


def test_a_mixed_batch_keeps_the_results_of_its_gisaxs_frames() -> None:
    reports = [_giwaxs(needs_attention=[ALPHA_GIWAXS]), _gisaxs(needs_attention=[ALPHA_GISAXS]), UNREADABLE]
    text = batch_markdown(reports)
    assert text.startswith("# GIMaP — batch\n\n3 frame(s); each has its own report.md.\n")
    giwaxs, gisaxs, rest = text.index("## GIWAXS"), text.index("## GISAXS"), text.index("## Not analysed")
    assert giwaxs < gisaxs < rest < text.index("Open questions")
    row = "| film.tif | completed | 1 | agbh.poni | 0.899, 1.41* | 0.899: 0.61 | incidence angle αi |"
    assert row in text[giwaxs:gisaxs]
    # Halves, spacing and best fit of the GISAXS frame: they were dropped from a table of GIWAXS columns.
    assert "| dots.tif | completed | mean | 53.5 (shoulder) | [1] | incidence angle αi |" in text[gisaxs:rest]
    assert "- [1] sphere R 9.4 nm, D 53.4 nm, χ²ᵣ 1.31" in text[gisaxs:rest]
    assert "| missing.tif | error: No such file: missing.tif | — | — |" in text[rest:]
    # αi is asked once for each procedure, in its words, with the flag that answers it.
    asked = [line for line in text.splitlines() if line.startswith("- **incidence angle αi**")]
    assert len(asked) == 2 and "missing wedge" in asked[0] and "exit angle αf" in asked[1]
    assert all(line.endswith("→ `--incidence-deg A`") for line in asked)


def test_many_observations_in_a_batch_row_keep_their_values_and_report_link() -> None:
    peaks = [{"q": (index + 11) / 100} for index in range(16)]
    rings = [{"q": peak["q"], "herman": 0.48} for peak in peaks]
    report = _giwaxs("film-series.tif", folder="many observations from one synthetic long exposure",
                     peaks=peaks, rings=rings)
    text = batch_markdown([report])
    row = next(line for line in text.splitlines() if line.startswith("| film-series.tif |"))
    assert len(row) < 100 and "[report.md][r1]" in row
    assert "[r1]: many%20observations%20from%20one%20synthetic%20long%20exposure/report.md" in text
    assert "[1]" in row and "- [1] " + "; ".join(f"{peak['q']}: 0.48" for peak in peaks) in text
    assert "[2]" in row and "- [2] " + ", ".join(str(peak["q"]) for peak in peaks) in text


def test_a_technique_asked_for_but_never_started_is_not_what_ran(tmp_path: Path) -> None:
    """``--technique gisaxs`` on a frame no calibration is found for: nothing ran, so neither the frame's report
    nor the summary is titled by a technique (they said GIWAXS: the procedure's name until one starts)."""
    from src.gimap.features.assistant.application import GOALS, PERMISSION_AUTO, AnalysisGoals, RunResults, ToolCatalog
    from src.gimap.features.assistant.infrastructure import LocalFileExplorer
    from tests.test_assistant_calibration import FakeCalibrator
    from tests.test_assistant_pipeline import SeriesWorkbench

    frame = touch(tmp_path / "alone" / "a" / "b" / "c" / "dots_00001_m01.nxs", "x")  # nothing for the search to find
    for technique in ("gisaxs", "giwaxs", None):
        catalog = ToolCatalog(SeriesWorkbench(frame), AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO),
                              RunResults(), explorer=LocalFileExplorer(), calibrator=FakeCalibrator())
        report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, technique=technique)).run()
        assert not report["ok"] and [item["item"] for item in report["needs_attention"]] == ["calibration"]
        assert technique_run(report) is None, technique
        text = pipeline_markdown(report)
        assert text.startswith("# GIMaP — dots_00001_m01.nxs") and "Scherrer" not in text and "The fit compares" not in text
        summary = batch_markdown([report])
        assert summary.startswith("# GIMaP — batch\n") and "peaks q" not in summary and "halves" not in summary
        assert "| dots_00001_m01.nxs | needs input | — | calibration |" in summary
    # A procedure that started and then failed (the frame changed) is still what ran.
    changed = {**NO_GEOMETRY, "failed": "The frame changed during the run", "decisions": [
        {"what": "technique", "decision": "GISAXS", "why": "forced"}], "procedure": "gisaxs"}
    assert technique_run(changed) == "gisaxs" and batch_markdown([changed]).startswith("# GISAXS — batch\n")


def test_frames_asked_the_same_thing_share_one_question_that_names_them() -> None:
    text = batch_markdown([_gisaxs(needs_attention=[ALPHA_GISAXS]), _gisaxs("b.tif", needs_attention=[ALPHA_GISAXS])])
    assert text.count("- **incidence angle αi**") == 1 and "→ `--incidence-deg A`" in text
    assert "  - asked for: dots.tif, b.tif" in text


def test_the_summary_keeps_the_open_questions_of_every_frame_and_names_the_frame() -> None:
    """Later frames used to lose theirs: one item was kept per item name and technique, whatever it said."""
    def model(count: int) -> dict:
        return {"item": "model", "why": f"{count} solutions are probable.", "option": None, "hint": ""}

    reports = [_gisaxs("a.tif", needs_attention=[model(2), ALPHA_GISAXS]), _gisaxs("b.tif", needs_attention=[model(3)]),
               _gisaxs("c.tif", needs_attention=[ALPHA_GISAXS])]
    questions = batch_markdown(reports).split("## Open questions")[1]
    lines = questions.strip().splitlines()
    assert lines[0] == "- **model** — 2 solutions are probable." and lines[1] == "  - asked for: a.tif"
    assert "- **model** — 3 solutions are probable." in lines
    assert lines[lines.index("- **model** — 3 solutions are probable.") + 1] == "  - asked for: b.tif"
    asked = lines[next(index for index, line in enumerate(lines) if line.startswith("- **incidence angle αi**")) + 1]
    assert asked == "  - asked for: a.tif, c.tif"


def test_frames_of_one_name_are_told_apart_and_linked_to_their_own_reports() -> None:
    reports = [_gisaxs("dots.tif", folder="dots_a", needs_attention=[ALPHA_GISAXS]),
               _gisaxs("dots.tif", folder="dots_b", needs_attention=[ALPHA_GISAXS]), _gisaxs("other.tif", folder="other")]
    text = batch_markdown(reports)
    rows = [line for line in text.splitlines() if line.startswith("| dots.tif") or line.startswith("| other.tif")]
    assert rows[0].startswith("| dots.tif (dots_a) |") and rows[0].endswith("| [report.md](dots_a/report.md) |")
    assert rows[1].startswith("| dots.tif (dots_b) |") and rows[1].endswith("| [report.md](dots_b/report.md) |")
    assert rows[2].startswith("| other.tif |") and rows[2].endswith("| [report.md](other/report.md) |")
    assert "| open questions | report |" in text and "  - asked for: dots.tif (dots_a), dots.tif (dots_b)" in text
    assert "report |" not in batch_markdown([_gisaxs()])  # reports without a folder of their own: the table as it was


def test_a_report_has_one_language_english_unless_asked() -> None:
    from src.gimap.features.assistant.application.report_language import HEADINGS_ZH

    report = _gisaxs(needs_attention=[ALPHA_GISAXS], mask={"applied": False, "file": None, "bad_pixels_left_out": None},
                     gisaxs={"halves": {"side": "mean", "reason": "both halves are usable"}, "spacing": None})
    english, chinese = pipeline_markdown(report), pipeline_markdown(report, language="zh")
    for title, translated in HEADINGS_ZH.items():
        assert translated not in english, title
    for title in ("Needs attention (answer, then run again)", "Geometry", "Mask", "Cuts", "Decisions", "Steps"):
        assert f"## {title}\n" in english and f"## {HEADINGS_ZH[title]}\n" in chinese and f"## {title}\n" not in chinese

    def body(text: str) -> list[str]:
        return [line for line in text.splitlines() if not line.startswith("## ")]

    assert body(english) == body(chinese)  # the same report: only the headings differ
    summary = batch_markdown([report, _giwaxs(needs_attention=[ALPHA_GISAXS]), NO_GEOMETRY])
    assert "## Open questions" in summary and "## Not analysed" in summary and "需要处理" not in summary
    assert "## 需要处理" in batch_markdown([report], language="zh")


# -- the αi question in the words of the technique (R11) ---------------------------------------------------


def test_a_giwaxs_run_asks_for_alpha_i_with_what_it_changes_for_rings(tmp_path: Path) -> None:
    catalog, _workbench, _calibrator = setup(tmp_path)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4)).run()
    (question,) = [item for item in report["needs_attention"] if item["option"] == "incidence_deg"]
    assert question["why"] == INCIDENCE_MISSING["giwaxs"] and "missing wedge" in question["why"]


@pytest.fixture(scope="module")
def galaxi():
    from src.gimap.app.headless_assistant import open_headless_session
    from tests.test_guided_gisaxs import DATA, GALAXI

    session = open_headless_session(DATA / GALAXI["frame"], saved_profiles=False)
    yield session
    session.close()


def test_a_gisaxs_run_with_no_nominal_angle_uses_the_resolved_frame_measurement(galaxi) -> None:
    from tests.test_guided_gisaxs import _geometry

    report = galaxi.run_pipeline(PipelineOptions(technique="gisaxs", geometry=_geometry(), fit=False))
    assert report["ok"] and report["procedure"] == "gisaxs"
    assert all(item["item"] != "incidence angle αi" for item in report["needs_attention"])
    estimate = report["incidence_measurement"]
    assert estimate["reference_deg"] is None and estimate["decision"] == "measured"
    assert abs(estimate["deg"] - .463) < 3 * estimate["error_deg"]
    assert report["geometry"]["incidence_deg"] == pytest.approx(estimate["deg"])
    text = pipeline_markdown(report)
    assert text.startswith("# GISAXS") and "measured angle supplies the missing incidence" in text


def test_find_geometry_words_the_question_for_what_auto_reads_the_frame_as(galaxi) -> None:
    from tests.test_guided_gisaxs import _geometry

    report = galaxi.run_pipeline(PipelineOptions(geometry=_geometry(), stop_after_geometry=True))
    assert report["ok"] and report["procedure"] == "geometry" and report["measurement"] == "gisaxs"
    (alpha,) = [item for item in report["needs_attention"] if item["item"] == "incidence angle αi"]
    assert alpha["why"] == INCIDENCE_MISSING["gisaxs"]


# -- the solutions table says what it is and its units (R79) -----------------------------------------------


def test_the_fit_solutions_table_starts_with_what_it_is_and_the_units() -> None:
    fit = {"curve": "mean of both halves up to |qy| = 0.179 Å⁻¹", "solutions": [
        {"rank": 1, "model": "sphere", "chi2": 1.31, "log_rmse": 0.15, "converged": True,
         "components": [{"type": "sphere", "R": 9.4, "sigma_R": 0.3, "D": 53.4, "sigma_D": 0.4, "weight": 1.0}]},
        {"rank": 2, "model": "cylinder", "chi2": 1.6, "log_rmse": 0.2, "converged": False,
         "components": [{"type": "cylinder", "R": 6.1, "sigma_R": 0.2, "h": 12.0, "sigma_h": 0.1, "weight": 1.0}]},
    ]}
    headed = fit_solutions_csv(fit, "GIMaP v9 (command line)\ninput: a.tif sha256 0f").splitlines()
    assert headed[:2] == ["# GIMaP v9 (command line)", "# input: a.tif sha256 0f"]  # the lines of the curve tables first
    assert headed[2:] == fit_solutions_csv(fit).splitlines()
    lines = fit_solutions_csv(fit).splitlines()
    assert lines[0] == "# GISAXS fit solutions [mean of both halves up to |qy| = 0.179 Å⁻¹]: one line per component of each solution"
    assert lines[1].startswith("# units: R, h, D in nm; sigma_R, sigma_h, sigma_D are relative widths")
    assert not lines[2].startswith("#") and len(lines) == 5
    # A reader that skips the comment lines gets the same table as before.
    rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
    assert [row["model"] for row in rows] == ["sphere", "cylinder"] and set(rows[0]) >= {"R", "D", "sigma_R", "h", "chi2"}
    assert float(rows[0]["R"]) == 9.4 and rows[0]["h"] == "" and float(rows[1]["h"]) == 12.0
    assert fit_solutions_csv({"curve": "a\nb", "solutions": []}).splitlines()[0].startswith("# GISAXS fit solutions [a b]")


# -- the command line, on real images ---------------------------------------------------------------------


def test_the_command_line_distinguishes_the_calibration_notice_from_poor_pole_fits(tmp_path: Path, capsys) -> None:
    from tests.test_assistant_calibration import ENERGY_KEV, agbh_image, giwaxs_frame, save_tiff
    from tools import gimap_agent

    root = tmp_path / "beamtime" / "raw"
    frame = save_tiff(root / "P3HT_film" / "P3HT_00012.tif", giwaxs_frame())
    image = save_tiff(root / "calib" / "AgBH_00001.tif", agbh_image())
    notes = f"Energy: {ENERGY_KEV:.4f} keV, alpha_i = 0.2 deg, pixel size 100 um"
    out = tmp_path / "out"
    code = gimap_agent.main(["auto", str(frame), "--technique", "giwaxs", "--notes", notes, "--out", str(out),
                             "--no-saved-profiles", "--quiet"])
    printed = capsys.readouterr().out

    import json
    record = json.loads((out / "P3HT_00012" / "report.json").read_text(encoding="utf-8"))
    assert {item["item"] for item in record["needs_attention"]} == {"refraction"}
    assert code == gimap_agent.EXIT_QUESTIONS
    assert printed.startswith("# GIWAXS — batch") and "P3HT_00012.tif | completed with checks" in printed
    note = next(line for line in printed.splitlines() if line.startswith("Calibration found by the automatic search"))
    assert str(image) in note and "sibling folder calib, seen from the frame's folder" in note and "1 frame(s)" in note
    assert "Open questions" in printed
    report = (out / "P3HT_00012" / "report.md").read_text(encoding="utf-8")
    found = next(line for line in report.splitlines() if line.startswith("- found by the automatic search"))
    assert f"`{image}`" in found and "(sibling folder calib, seen from the frame's folder)" in found
    assert report.index("- source: AgBH_00001.tif") < report.index(found) < report.index("- quality: good")
    assert "Status: **COMPLETED WITH CHECKS**" in report and "## Checks of the results" in report  # with the αc
    assert f"- **{SEARCHED}**: {image} — sibling folder calib" in report
    assert note in (out / "summary.md").read_text(encoding="utf-8")
    assert not (root / "P3HT_film" / "gimap_analysis").exists() and not (root / "calib" / "gimap_analysis").exists()

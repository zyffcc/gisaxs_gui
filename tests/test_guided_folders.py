"""The automatic analysis's calibration and αi answers follow the folder of the frame (synthetic data).

One calibration saved twice (a GIMaP .json and a .poni with the same geometry) is one choice; a calibration chosen
for a folder holds for its other frames; another folder offers it preselected instead of using it unseen; an αi
answer carried into another folder is marked until it is confirmed.
"""

import shutil
from pathlib import Path

import pytest
from PyQt5.QtWidgets import QComboBox

from src.gimap.features.assistant.application import PipelineOptions, StandardPipeline
from src.gimap.features.assistant.bootstrap import create_guided_analysis
from src.gimap.features.calibration.bootstrap import create_headless_calibration
from src.gimap.features.calibration.domain.instrument_profile import calibration_poni_text
from src.gimap.features.calibration.infrastructure.adapters.serialization import load_calibration
from tests.test_assistant_gui import (
    AnalyzePage, AppContext, InMemoryInstrumentProfileRepository, InMemorySessionRepository,
    InMemorySettingsRepository, InMemoryUserPreferencesRepository, _app, _wait, _write_frame,
    create_analyze_view_model,
)
from tests.test_assistant_pipeline import POOR_AGBH, setup, touch
from tests.test_changed_json_calibration import _record
from tests.test_guided_start import _attach


def _pair(folder: Path, *, poni_distance: str = "") -> tuple[Path, Path]:
    """A GIMaP calibration .json and the .poni Export PONI writes from it (``poni_distance``: another distance)."""
    record = _record(folder)
    text = calibration_poni_text(load_calibration(record))
    if poni_distance:
        line = next(row for row in text.splitlines() if row.startswith("Distance:"))
        text = text.replace(line, f"Distance: {poni_distance}")
    poni = folder / "test.poni"
    poni.write_text(text, encoding="utf-8")
    return record, poni


def test_json_and_poni_of_one_calibration_are_one_choice_and_the_json_is_used(tmp_path):
    catalog, bench, calibrator = setup(tmp_path)
    catalog.calibrator = create_headless_calibration()
    record, poni = _pair(bench.frame.parent)
    options = PipelineOptions(energy_kev=12, incidence_deg=.2, confirm_external_calibration=True,
                              stop_after_geometry=True)
    report = StandardPipeline(catalog, options).run()
    assert report["ok"] and report["geometry"]["source"] == record.name
    assert not any(item.get("candidates") for item in report["needs_attention"])
    said = next(item for item in report["decisions"] if "same geometry" in item["decision"])
    assert record.name in said["decision"] and poni.name in said["decision"]


def test_json_and_poni_with_different_geometries_need_a_choice(tmp_path):
    catalog, bench, _ = setup(tmp_path)
    catalog.calibrator = create_headless_calibration()
    record, poni = _pair(bench.frame.parent, poni_distance="0.13")
    options = PipelineOptions(energy_kev=12, incidence_deg=.2, confirm_external_calibration=True,
                              stop_after_geometry=True)
    report = StandardPipeline(catalog, options).run()
    assert not report["ok"] and bench.geometry is None
    point = next(item for item in report["needs_attention"] if item.get("candidate_reason") == "multiple_local")
    assert {Path(path).name for path in point["candidates"]} == {record.name, poni.name}
    assert not any("same geometry" in item["decision"] for item in report["decisions"])


def test_identical_copies_count_once_on_the_command_line_too(tmp_path):
    catalog, bench, _ = setup(tmp_path)
    touch(bench.frame.parent / "beam.poni", POOR_AGBH)
    touch(bench.frame.parent / "copy" / "beam.poni", POOR_AGBH)
    for confirm in (True, False):
        report = StandardPipeline(catalog, PipelineOptions(
            energy_kev=10, incidence_deg=.2, confirm_external_calibration=confirm, stop_after_geometry=True)).run()
        assert report["ok"] and not any(item.get("candidates") for item in report["needs_attention"])


@pytest.fixture
def folders(tmp_path):
    """raw/a/{one,two}.tif and raw/b/three.tif; the calibration lies in calib/, outside every frame's folder."""
    _app()
    (tmp_path / "raw" / "a").mkdir(parents=True)
    one = _write_frame(tmp_path / "raw" / "a" / "one.tif")
    two = Path(shutil.copy(one, one.parent / "two.tif"))
    (tmp_path / "raw" / "b").mkdir()
    three = Path(shutil.copy(one, tmp_path / "raw" / "b" / "three.tif"))
    calibration = touch(tmp_path / "calib" / "beam.poni", POOR_AGBH)
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(),
                         instrument_profiles=InMemoryInstrumentProfileRepository([]))
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.pending_calibration = guided.pending_calibration
    page.fileChanging.connect(guided.file_changing)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    page.set_mode_choice("giwaxs")
    page.add_paths([one, two, three])
    assert page.tasks.wait(60)
    yield page, guided, (one, two, three), calibration
    page.dispose()
    page.close()


def _geometry(guided):
    guided.find_geometry()
    _wait(lambda: not guided._busy())
    return guided.report


def _show(page, path):
    page.show_frame(page.view_model.state.files.index(path), 0)
    assert page.tasks.wait(60)
    _wait(lambda: page.view_model.state.analysis is not None and page.view_model.state.analysis.path == path)


def test_a_calibration_chosen_for_a_folder_holds_there_and_is_preselected_elsewhere(folders):
    page, guided, (one, two, three), calibration = folders
    chosen = str(calibration.resolve())
    first = _geometry(guided)
    assert not first["ok"]
    point = next(item for item in first["needs_attention"] if item.get("candidates"))
    assert chosen in point["candidates"]
    box = guided.questions.findChild(QComboBox, "guidedCandidates")
    assert box.currentData() == ""  # nothing preselected for the first folder
    box.setCurrentIndex(box.findData(chosen))
    box.activated.emit(box.currentIndex())
    guided._answers["incidence_deg"] = "0.2"
    assert _geometry(guided)["ok"] and not guided.pending_calibration()

    _show(page, two)  # the same folder: its calibration holds, nothing is asked
    assert guided.options().calibration == chosen and not guided.pending_calibration()
    assert guided.carried_angle() is None and guided.confirm_angle.isHidden()
    again = _geometry(guided)
    assert again["ok"] and not any(item.get("option") == "calibration" for item in again["needs_attention"])

    _show(page, three)  # another folder: never used unseen, offered with one click
    assert guided.options().calibration is None
    assert guided.carried_angle() == ("0.2", "a")
    assert "carried over" in guided.input_summary.text() and not guided.confirm_angle.isHidden()
    stopped = _geometry(guided)
    assert not stopped["ok"] and not any(step["tool"] == "use_geometry" for step in stopped["steps"])
    assert any("carried over" in item["decision"] for item in stopped["decisions"])
    box = guided.questions.findChild(QComboBox, "guidedCandidates")
    assert box.currentData() == chosen and guided.question_fields["calibration"].text() == chosen
    assert "folder a" in guided.questions.suggestion_label.text() and not guided.questions.suggestion_label.isHidden()
    guided.questions.again_button.click()
    _wait(lambda: not guided._busy())
    assert guided.report["ok"] and guided.report["geometry"]["source"] == calibration.name

    guided.confirm_angle.click()  # αi confirmed for this folder: the mark goes
    assert guided.carried_angle() is None and guided.confirm_angle.isHidden()
    assert "carried over" not in guided.input_summary.text()

    _show(page, one)  # back in the first folder: its own choice, still without a question
    assert guided.options().calibration == chosen and not guided.pending_calibration()


def test_a_new_alpha_in_analyze_replaces_the_carried_answer(folders, monkeypatch):
    page, guided, (one, two, three), calibration = folders
    guided._answers["incidence_deg"] = "0.2"
    guided._angle_answered()
    _show(page, three)
    assert guided.carried_angle() == ("0.2", "a")
    status = guided._status()
    monkeypatch.setattr(guided, "_status", lambda: dict(status, incidence_override=.35))
    assert guided.carried_angle() is None and "incidence_deg" not in guided._answers
    assert guided.options().incidence_deg is None  # Analyze's 0.35° is used, not the old answer

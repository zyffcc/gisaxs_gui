"""Different experiments must not silently inherit the angle of the currently displayed frame."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest

from tests.test_assistant_gui import (
    AnalyzePage, AppContext, InMemoryInstrumentProfileRepository, InMemorySessionRepository,
    InMemorySettingsRepository, InMemoryUserPreferencesRepository, _app, _write_frame, create_analyze_view_model,
)
from tests.test_assistant_pipeline import POOR_AGBH, touch
from tests.test_batch_flow import BatchChoices, _close, _through_the_dialog, _wait


@pytest.fixture
def runs(tmp_path):
    _app()
    first, second = tmp_path / "east", tmp_path / "west"
    first.mkdir()
    second.mkdir()
    image = _write_frame(first / "one.tif")
    other = Path(shutil.copy(image, second / "two.tif"))
    touch(first / "beam.poni", POOR_AGBH)
    touch(second / "beam.poni", POOR_AGBH.replace("Distance: 0.1", "Distance: 0.13"))
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(),
                         instrument_profiles=InMemoryInstrumentProfileRepository([]))
    page = AnalyzePage(create_analyze_view_model(context))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([image, other])
        assert page.tasks.wait(60)
        yield page, first, second
    finally:
        _close(page)


@pytest.mark.parametrize("index", [0, 1])
def test_mixed_folder_angles_in_dialog_and_saved_records(runs, monkeypatch, tmp_path, index):
    page, first, second = runs
    page.show_frame(index, 0)
    assert page.tasks.wait(60)
    page.incidence_spin.setValue(.321)
    page.commit_pending_incidence()
    assert page.tasks.wait(60)
    page.incidence_lock_check.setChecked(True)
    assert page.tasks.wait(60)
    page.build_series_map()
    assert not page.batch_running() and page._series_map is None
    assert "Different folders" in page.series_info_label.text()
    out = tmp_path / "out"
    page.run_batch(out, BatchChoices(per_frame=True))
    assert not out.exists() and not page.batch_running()

    def fill(dialog):
        dialog.destination_edit.setText(str(out))
        assert "0.321" not in dialog.settings_label.text()
        assert dialog.choices().per_frame and not dialog.choices().tables
        fields = dialog.angle_fields
        # The αi set by hand is offered for each folder, to be confirmed or changed there.
        assert set(fields) == {first, second} and all(field.text() == "0.321" for field in fields.values())
        assert dialog.export_button.isEnabled()
        fields[first].setText("0,16")
        for invalid in ("", "-1", "10.1", "0.1234", "nan", "1e-2", "0."):
            fields[second].setText(invalid)
            assert not dialog.export_button.isEnabled()
            dialog.accept()
            assert not dialog.result()
        fields[second].setText(".075")
        assert dialog.export_button.isEnabled()

    _through_the_dialog(monkeypatch, fill)
    page.batch_export_dialog()
    _wait(page)
    assert page._series_map is None
    assert page.view_model.state.incidence_deg == .321
    batch = json.loads(next(out.rglob("*_batch.json")).read_bytes())
    assert len(batch["frame_conditions"]) == 2 and not batch["failed"]
    shown = page.batch_panel.detail_label.text()
    assert "Batch 2/2" in shown and "0.321" not in shown
    assert "east × 1 · αi 0.16° (entered)" in shown and "west × 1 · αi 0.075° (entered)" in shown
    for row in batch["frame_conditions"]:
        folder = Path(row["source_file"]).parent
        assert row["incidence_deg"] == {first: .16, second: .075}[folder]
        assert row["poni_sha256"][:10] in shown
        assert row["incidence_source"] == "entered"
        assert row["poni_sha256"] == sha256((folder / "beam.poni").read_bytes()).hexdigest()
    outputs = [json.loads(p.read_bytes()) for p in out.rglob("*_analysis.json")]
    assert len(outputs) == 2
    for row in outputs:
        folder = Path(row["source_file"]).parent
        assert row["geometry"]["incidence_deg"] == {first: .16, second: .075}[folder]


def test_folders_with_their_own_calibration_and_header_angles_need_no_panel(runs, tmp_path, monkeypatch):
    page, first, second = runs
    out = tmp_path / "out"

    def fill(dialog):
        dialog.destination_edit.setText(str(out))
        assert not dialog.angle_fields and not hasattr(dialog, "angle_defaults")
        assert dialog.export_button.isEnabled()

    _through_the_dialog(monkeypatch, fill)
    # the frames' headers give αi (these synthetic frames have none: without it Batch Export would wait for αi)
    monkeypatch.setattr(type(page.view_model.state.analysis), "incidence_preview", property(lambda _analysis: False))
    page.batch_export_dialog()
    _wait(page)
    batch = json.loads(next(out.rglob("*_batch.json")).read_bytes())
    assert len(batch["frame_conditions"]) == 2 and not batch["failed"]
    for row in batch["frame_conditions"]:
        folder = Path(row["source_file"]).parent
        assert row["distance_mm"] == pytest.approx({first: 100, second: 130}[folder])
        assert row["poni_sha256"] == sha256((folder / "beam.poni").read_bytes()).hexdigest()


def test_files_of_one_calibration_in_a_folder_count_as_one(runs, tmp_path):
    from src.gimap.features.analyze.application.batch_geometry import folder_calibrations

    page, first, second = runs
    shutil.copy(second / "beam.poni", second / "copy.poni")  # the same bytes
    touch(first / "again.poni", (first / "beam.poni").read_text(encoding="utf-8") + "\n# written again\n")  # the same geometry
    preview = folder_calibrations(page.view_model.state.files)
    assert not preview[first].choices and not preview[second].choices
    assert preview[first].selected and preview[second].selected
    assert preview[second].distance_mm == pytest.approx(130)
    touch(second / "other.poni", POOR_AGBH)  # another calibration: the person chooses
    assert len(folder_calibrations(page.view_model.state.files)[second].choices) == 3


def test_same_calibration_without_angle_override_allows_split_series(runs):
    page, first, second = runs
    shutil.copy(first / "beam.poni", second / "beam.poni")
    page.build_series_map()
    _wait(page)
    assert page._series_map.rows == 2


def test_worker_rechecks_bytes_after_batch_starts(runs, tmp_path):
    from src.gimap.features.analyze.application.batch_geometry import folder_calibrations

    page, first, second = runs
    model = page.view_model
    requests = model.batch_requests()
    run = model.start_batch(tmp_path / "out", BatchChoices(tables=False, per_frame=True), "trial")
    run.folder_sources = folder_calibrations(model.state.files)
    job = model.frame_job(0, requests[0], run)
    assert job.request.path.parent == first
    (first / "beam.poni").write_text(POOR_AGBH + chr(10), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the batch preview"):
        model.run_job(job)
    assert not list(run.destination.rglob("*.csv"))
    assert not list(run.destination.rglob("*analysis.json"))


def test_cross_folder_rendering_and_detector_only_exports(runs, tmp_path):
    page, first, second = runs
    page.incidence_spin.setValue(.27)
    page.commit_pending_incidence()
    assert page.tasks.wait(60)
    with page.view_model.only_frames(2, 2):
        page.run_batch(tmp_path / "unused", BatchChoices(tables=False), map_only=True, live_key="radial")
        assert not page.batch_running()
    page.run_batch(tmp_path / "copies", BatchChoices(tables=False, frames=True))
    _wait(page)
    assert len(page._batch_run.frames) == 2 and page._series_map is None


def test_partial_run_shows_only_written_conditions_and_identifies_failure(runs, monkeypatch, tmp_path):
    page, first, second = runs
    model = page.view_model
    target = tmp_path / "out"
    original = model.frame_job

    def change_after_preview(index, request, run, number=None):
        job = original(index, request, run, number)
        if request.path.parent == second:
            (second / "beam.poni").write_text(POOR_AGBH + chr(10), encoding="utf-8")
        return job

    def fill(dialog):
        dialog.destination_edit.setText(str(target))
        dialog.angle_fields[first].setText("0.18")
        dialog.angle_fields[second].setText("0.27")

    page.incidence_spin.setValue(.2)  # an αi set by hand: each folder's is asked for
    page.commit_pending_incidence()
    assert page.tasks.wait(60)
    monkeypatch.setattr(model, "frame_job", change_after_preview)
    _through_the_dialog(monkeypatch, fill)
    page.batch_export_dialog()
    _wait(page)
    record = json.loads(next(target.rglob("*_batch.json")).read_bytes())
    shown = page.batch_panel.detail_label.text()
    assert "Batch 1/2" in shown and "east × 1 · αi 0.18°" in shown and "west" not in shown
    assert "two.tif" in page.batch_panel.failed_label.text()
    assert len(record["frame_conditions"]) == 1 and len(record["failed"]) == 1
    assert "does not match the batch preview" in record["failed"][0]["why"]
    assert not list(target.rglob("two*"))


@pytest.mark.parametrize("both", [True, False])
def test_several_ponis_require_a_choice_even_with_a_filename_match(runs, monkeypatch, tmp_path, both):
    page, first, second = runs
    chosen = second / "beam.poni"
    touch(second / "two.poni", POOR_AGBH)
    if not both:
        page.clear_files()
        page.add_paths([second / "two.tif"])
        assert page.tasks.wait(60)
    out = tmp_path / "out"

    def fill(dialog):
        dialog.destination_edit.setText(str(out))
        assert not dialog.export_button.isEnabled()
        assert set(dialog.calibration_fields) == {second}
        if both:
            dialog.angle_fields[first].setText("0.12")
        dialog.angle_fields[second].setText("0.23")
        dialog.accept()
        assert not dialog.result()
        field = dialog.calibration_fields[second]
        assert field.currentIndex() == 0
        index = next(i for i in range(field.count()) if chosen.name in field.itemText(i))
        assert "130" in field.itemText(index)
        field.setCurrentIndex(index)
        assert dialog.export_button.isEnabled()

    _through_the_dialog(monkeypatch, fill)
    page.batch_export_dialog()
    _wait(page)
    batch = json.loads(next(out.rglob("*_batch.json")).read_bytes())
    assert len(batch["frame_conditions"]) == (2 if both else 1)
    assert not batch["failed"]
    for row in batch["frame_conditions"]:
        folder = Path(row["source_file"]).parent
        assert row["incidence_deg"] == {first: .12, second: .23}[folder]
        assert row["distance_mm"] == pytest.approx({first: 100, second: 130}[folder])
        assert row["poni_sha256"] == sha256((folder / "beam.poni").read_bytes()).hexdigest()
    shown = page.batch_panel.detail_label.text()
    assert "130 mm" in shown and chosen.name in shown
    record = json.loads(next(out.rglob("*two_analysis.json")).read_text(encoding="utf-8"))
    assert record["geometry"]["distance_m"] == pytest.approx(.13)
    assert record["geometry"]["incidence_deg"] == pytest.approx(.23)


def test_no_implicit_choice_for_multi_poni_programmatic_batch(runs, tmp_path):
    page, _, second = runs
    touch(second / "two.poni", POOR_AGBH)
    out = tmp_path / "out"
    page.run_batch(out, BatchChoices(per_frame=True))
    _wait(page)
    assert not out.exists()
    page.run_batch(out, BatchChoices(tables=False, frames=True))
    _wait(page)
    assert len(page._batch_run.frames) == 2


def test_selected_poni_is_checked_even_if_a_different_profile_is_active(runs, tmp_path):
    import os
    from dataclasses import replace
    from src.gimap.features.analyze.application.batch_geometry import folder_calibrations, confirmed_folders

    page, first, second = runs
    chosen = second / "beam.poni"
    default = touch(second / "two.poni", POOR_AGBH)
    model = page.view_model
    requests = model.batch_requests()
    preview = folder_calibrations(model.state.files)
    choice = next(item for item in preview[second].choices if item.path == chosen)
    assert confirmed_folders(preview, preview, {}) is None
    run = model.start_batch(tmp_path / "out", BatchChoices(tables=False, per_frame=True), "trial")
    run.folder_sources = confirmed_folders(preview, preview, {second: choice})
    job = model.frame_job(1, replace(requests[1], profile_name="old"), run)
    stamp = chosen.stat()
    chosen.write_bytes(chosen.read_bytes().replace(b"0.13", b"0.14"))
    os.utime(chosen, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert stamp.st_size == chosen.stat().st_size
    current = folder_calibrations(model.state.files)
    assert confirmed_folders(preview, current, {second: choice}) is None
    with pytest.raises(ValueError, match="does not match the batch preview"):
        model.run_job(job)
    assert default.exists() and not list(run.destination.rglob("*.csv"))


def test_retargeted_batch_link_with_identical_contents_is_not_the_same_source(runs, tmp_path):
    from src.gimap.features.analyze.application.batch_geometry import folder_calibrations, confirmed_folders

    page, _, folder = runs
    original = folder / "beam.poni"
    target = Path(shutil.copy(original, folder / "duplicate.poni"))
    link = folder / "a.poni"
    try:
        link.symlink_to(original)
    except OSError:
        pytest.skip("symlinks unavailable")
    model = page.view_model
    preview = folder_calibrations(model.state.files)
    assert not preview[folder].choices and preview[folder].path == link  # identical contents: one calibration
    assert confirmed_folders(preview, preview, {}) == preview
    run = model.start_batch(tmp_path / "out", BatchChoices(tables=False, per_frame=True), "trial")
    run.folder_sources = preview
    job = model.frame_job(1, model.batch_requests()[1], run)
    link.unlink()
    link.symlink_to(target)
    with pytest.raises(ValueError, match="does not match the batch preview"):
        model.run_job(job)
    assert not list(run.destination.rglob("*.csv"))

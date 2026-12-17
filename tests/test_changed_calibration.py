import hashlib
import os

import pytest
from PyQt5.QtWidgets import QFileDialog

from src.gimap.features.assistant.application import PipelineOptions, StandardPipeline
from src.gimap.shared.file_digest import captured_file
from tests.test_assistant_pipeline import POOR_AGBH, setup, touch


@pytest.mark.parametrize("how", ["replaced", "missing", "same", "explicit", "replay", "manual_offline"])
def test_desktop_keeps_a_saved_automatic_profile_without_rereading_its_file(tmp_path, how):
    """The profile an earlier run saved is the person's geometry: a later run keeps it as saved, whatever became of
    the calibration file since (a file given explicitly is applied again)."""
    catalog, bench, calibrator = setup(tmp_path)
    path = touch(bench.frame.parent / "beam.poni", POOR_AGBH)
    ref = captured_file(path, path.read_bytes())
    original = path.stat()
    if how in ("missing", "manual_offline"):
        path.unlink()
    elif how != "same":
        path.write_text(POOR_AGBH.replace("Distance: 0.1", "Distance: 0.2"), encoding="utf-8")
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        assert path.stat().st_size == original.st_size
        assert hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]
    status = bench.status
    bench.status = lambda: dict(status(), geometry=bench.geometry or dict(
        resolved_by="chosen", wavelength_A=1., distance_mm=100., incidence_deg=.2, poni_reference=ref),
        profile_source="manual" if how == "manual_offline" else f"automatic analysis: beam.poni [{path}]")
    options = PipelineOptions(incidence_deg=.2, confirm_external_calibration=True, stop_after_geometry=True,
                              calibration=str(path) if how == "explicit" else None)
    report = StandardPipeline(catalog, options, recorded_calibration=how == "replay").run()
    assert report["ok"] and not calibrator.calls
    assert not any(item.get("option") == "calibration" for item in report["needs_attention"])
    if how == "explicit":
        assert bench.geometry is not None and report["geometry"]["distance_mm"] == pytest.approx(200)
    else:
        assert bench.geometry is None


def test_a_pending_choice_marks_the_previous_distance_and_does_not_offer_ready_curves(tmp_path, monkeypatch):
    from src.gimap.features.assistant.bootstrap import create_guided_analysis
    from tests.test_analyze_workspace import _context, _page, _done
    from tests.test_assistant_gui import _write_frame
    from tests.test_guided_start import _attach

    frame = _write_frame(tmp_path / "frame.tif")
    cal = touch(tmp_path / "beam.poni", POOR_AGBH)
    context = _context()
    page = _page(context)
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.pending_calibration = guided.pending_calibration
    guided.inputsChanged.connect(page.results_prompt.inputs_changed)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([frame])
        _done(page)
        assert page.view_model.state.analysis.geometry is not None
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(cal), ""))
        guided.choose_file.click()
        assert page._cannot_export_curves()
        assert page.step_rail.state("geometry") == "warn"
        assert "Previous geometry" in page.step_rail.detail("geometry")
        assert "Check calibration" in page.results_panel_empty.title_label.text()
        assert "previous geometry" in guided.input_summary.text()
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: ("", ""))
        guided.choose_file.click()
        assert guided.pending_calibration() and page._cannot_export_curves()

        from src.gimap.features.analyze.application.batch_export import BatchChoices
        listed = []
        monkeypatch.setattr(page.view_model, "batch_requests", lambda: listed.append(True) or ())
        page.run_batch(tmp_path / "curves", BatchChoices())
        assert not listed
        page.run_batch(tmp_path / "detector", BatchChoices(tables=False, frames=True))
        assert listed == [True]
    finally:
        page.dispose()
        page.close()


def test_shape_and_record_use_the_bytes_inspected_even_during_replacement(tmp_path, monkeypatch):
    from src.gimap.features.assistant.application.run_record import input_files

    catalog, bench, _ = setup(tmp_path)
    path = touch(bench.frame.parent / "a.poni", POOR_AGBH)
    expected = captured_file(path, path.read_bytes())
    original = catalog.explorer.read_poni_source

    def replace_after_inspection(name):
        answer = original(name)
        path.write_text('# {"max_shape": [17, 91]}\n' + POOR_AGBH.replace("Distance: 0.1", "Distance: 0.2"), encoding="utf-8")
        return answer

    monkeypatch.setattr(catalog.explorer, "read_poni_source", replace_after_inspection)
    options = PipelineOptions(incidence_deg=.2, confirm_external_calibration=True, stop_after_geometry=True,
                              calibration=str(path))
    report = StandardPipeline(catalog, options).run()
    assert report["ok"] and report["calibration"]["distance_mm"] == pytest.approx(100)
    assert input_files(report, None)["calibration"] == expected


def test_retargeting_a_symlink_after_inspection_does_not_change_the_record(tmp_path):
    from src.gimap.features.assistant.application.run_record import input_files

    catalog, bench, _ = setup(tmp_path)
    root = bench.frame.parent
    source = touch(root / "source.poni", POOR_AGBH)
    replacement = touch(root / "replacement.poni", POOR_AGBH.replace("Distance: 0.1", "Distance: 0.2"))
    link = root / "beam.poni"
    try:
        link.symlink_to(source)
    except OSError:
        pytest.skip("symlinks unavailable")
    options = PipelineOptions(incidence_deg=.2, confirm_external_calibration=True, stop_after_geometry=True,
                              calibration=str(link))
    report = StandardPipeline(catalog, options).run()
    assert report["ok"] and report["calibration"]["distance_mm"] == pytest.approx(100)
    link.unlink()
    link.symlink_to(replacement)
    from src.gimap.features.assistant.application.automatic_recipe import automatic_recipe

    expected = captured_file(source, source.read_bytes())
    state = dict(inputs={}, summed_files=[], import_selections={}, frame_index=1, settings={}, indexing={})
    recipe = automatic_recipe(report, options, state, state)
    assert recipe["inputs"][str(link)] == expected
    assert input_files(report, None)["calibration"] == expected

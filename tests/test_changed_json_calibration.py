"""A GIMaP calibration JSON chosen in the automatic analysis: applied as read once (geometry and SHA-256)."""
import hashlib
import json
import math
import os

import pytest
from PyQt5.QtWidgets import QFileDialog

from src.gimap.features.assistant.application import PipelineOptions, StandardPipeline
from src.gimap.features.assistant.application.run_record import input_files
from src.gimap.features.assistant.bootstrap import create_guided_analysis
from src.gimap.features.calibration.bootstrap import create_headless_calibration
from src.gimap.features.calibration.domain.models import CalibrationCandidate, CalibrationResult
from src.gimap.features.calibration.infrastructure.adapters.serialization import save_calibration
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.file_digest import captured_file
from tests.test_analyze_workspace import _context, _page, _done
from tests.test_assistant_gui import _write_frame, _wait
from tests.test_assistant_pipeline import setup
from tests.test_guided_start import _attach


def _record(folder):
    candidate = CalibrationCandidate("agbh", 199.5, 199.5, 125.75, matched_ring_count=6,
                                     rms_residual_px=.25, confidence="High", tilt_refined=True, rot1_deg=7.25)
    result = CalibrationResult(
        str(folder / "standard.tif"), 12, 24, "abc", 12., 12.398419843320026 / 12., "Detector",
        100e-6, 100e-6, candidate, [candidate], "2026-01-01T00:00:00Z", metadata={"image_shape": [400, 400]},
    )
    path = folder / "test.gimap-calibration.json"
    save_calibration(result, path)
    return path


def _change(path, old=b"125.75", new=b"155.75"):
    before = path.stat()
    data = path.read_bytes()
    assert old in data
    path.write_bytes(data.replace(old, new))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size


@pytest.mark.parametrize("when", ["choose", "saved", "link", "unverified"])
def test_selected_json_on_transmission_run(tmp_path, monkeypatch, when):
    """A GIMaP calibration chosen in the Results step is applied with its tilt (transmission: only the geometry);
    one whose rings were not verified is refused."""
    frame = _write_frame(tmp_path / "frame.tif")
    path = _record(tmp_path)
    if when == "link":
        link = tmp_path / "chosen.json"
        try:
            link.symlink_to(path)
        except OSError:
            pytest.skip("symlinks unavailable")
        path = link
    elif when == "unverified":
        from src.gimap.features.calibration.domain.models import INSUFFICIENT_ARCS
        data = json.loads(path.read_bytes())
        data["selected_candidate"]["warnings"] = [INSUFFICIENT_ARCS]
        path.write_text(json.dumps(data), encoding="utf-8")
    context = _context(InMemoryInstrumentProfileRepository([]))
    page = _page(context)
    guided = create_guided_analysis(context, automation=page.automation, calibrator=create_headless_calibration(), parent=page)
    _attach(page, guided)
    page.pending_calibration = guided.pending_calibration
    page.transmission_details = lambda: guided.has_transmission_report()
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))

    def run():
        assert page.run_automatic()
        _wait(lambda: not guided._busy())
        assert page.tasks.wait(30)
        return guided.report

    try:
        page.set_mode_choice("transmission")
        page.add_paths([frame])
        _done(page)
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
        if when == "saved":
            guided.find_geometry()
            _wait(lambda: not guided._busy())
            assert guided.report["ok"] and not guided.options().calibration
            report = guided.report
        else:
            guided.choose_file.click()
            assert guided.pending_calibration() and page._cannot_export_curves()
            report = run()
        if when == "unverified":
            assert not report["ok"] and not any(s["tool"] == "use_geometry" for s in report["steps"])
            assert page._cannot_export_curves()
            return
        assert report["ok"] and not guided.pending_calibration() and not page._cannot_export_curves()
        assert page.step_rail.state("geometry") == "ok", page.step_rail.detail("geometry")  # not “Run again”
        assert "αi" not in page.step_rail.detail("geometry")  # SAXS has no incidence angle
        assert page.view_model.state.mode == "transmission" and not report["peaks"]
        assert not any(item.get("option") == "incidence_deg" for item in report["needs_attention"])
        if when == "choose":
            from src.gimap.features.assistant.presentation.guided_inputs import applied_inputs, check_angle
            assert not check_angle(report) and "Radial q does not require" in applied_inputs(report)
        used = page.view_model.state.analysis.geometry
        assert used.beam_center_x_px == pytest.approx(200)
        assert used.beam_center_y_px == pytest.approx(200)
        assert used.rot1_rad == pytest.approx(math.radians(7.25))
        assert report["geometry"]["distance_mm"] == pytest.approx(125.75)
        assert input_files(report, None)["calibration"] == captured_file(path, path.read_bytes())
        out = tmp_path / "out"
        page.export_curves(out)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest in (out / "frame_radial.csv").read_text(encoding="utf-8")
        assert digest in (out / "frame_analysis.json").read_text(encoding="utf-8")
    finally:
        page.dispose()
        page.close()


def test_calibration_geometry_and_digest_come_from_same_read(tmp_path, monkeypatch):
    catalog, bench, _ = setup(tmp_path)
    catalog.calibrator = create_headless_calibration()
    path = _record(bench.frame.parent)
    expected = captured_file(path, path.read_bytes())
    original = catalog.explorer.read_poni_source
    seen = []

    def replace(name):
        text, ref = original(name)
        seen.append(ref)
        _change(path)
        return text, ref

    monkeypatch.setattr(catalog.explorer, "read_poni_source", replace)
    options = PipelineOptions(incidence_deg=.2, confirm_external_calibration=True, stop_after_geometry=True,
                              calibration=str(path))
    report = StandardPipeline(catalog, options).run()
    assert seen == [expected]
    assert report["ok"] and report["calibration"]["distance_mm"] == pytest.approx(125.75)
    assert input_files(report, None)["calibration"] == expected


def test_tilt_record_explains_the_applied_rotations_in_chinese():
    from src.gimap.app.presentation.i18n import apply_language, current_language
    from src.gimap.features.assistant.application.pipeline_geometry import tilt_used_entry
    from src.gimap.features.assistant.presentation.guided_words import words

    previous = current_language()
    try:
        apply_language("zh")
        _, item = tilt_used_entry({"geometry": {"rotations_deg": [7.25, 0, 0], "tilt_deg": 7.25}})
        assert words(item["decision"]) == "7.25°，已计入几何"
        assert "7.25, 0, 0°）已计入几何" in words(item["why"])
    finally:
        apply_language(previous)

"""An integrated curve can have too few usable points to attempt peak finding."""

import numpy as np
import pytest
from PIL import Image

from src.gimap.app.headless_assistant import open_headless_session
from src.gimap.features.assistant.application import PipelineOptions, pipeline_markdown
from src.gimap.features.assistant.presentation.guided_report import report_html
from src.gimap.features.assistant.presentation.guided_results import automatic_outcome
from src.gimap.features.assistant.presentation.guided_text import run_status
from src.gimap.shared.profiles import Profile


@pytest.fixture
def exposure(tmp_path):
    y, x = np.indices((10, 10))
    radius = np.hypot(x - 4.5, y - 4.5)
    frame, poni = tmp_path / "frame.tif", tmp_path / "detector.poni"
    Image.fromarray(np.uint16(15 + np.rint(75 * np.exp(-((radius - 3.5) / .65)**2)))).save(frame)
    poni.write_text("""poni_version: 2.1
Detector: Detector
Detector_config: {"pixel1": 0.0002, "pixel2": 0.0002, "max_shape": [10, 10], "orientation": 3}
Distance: 0.002
Poni1: 0.001
Poni2: 0.001
Rot1: 0.0
Rot2: 0.0
Rot3: 0.0
Wavelength: 1e-10
""", encoding="utf-8")
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        yield session, PipelineOptions(calibration=str(poni), incidence_deg=.075, keep_incidence=True, technique="giwaxs")
    finally:
        session.close()


def _check_unavailable(report, message):
    """Too few points is a result, said in the report (exit 0); a broken search fails the frame (exit 1)."""
    from tools.gimap_agent import EXIT_DONE, EXIT_FAILED, exit_code

    failed = message == "Peak search failed"
    assert report["ok"] and not report["peaks"] and not report["rings"]
    assert any(item["item"] == "peak search" for item in report["needs_attention"]) == failed
    assert (report["failed"] == message) if failed else not report["failed"]
    assert exit_code([report]) == (EXIT_FAILED if failed else EXIT_DONE)
    assert any(item["what"] == "peaks" and item["decision"] == ("failed" if failed else "skipped")
               for item in report["decisions"])
    state, line = automatic_outcome(report)
    assert report["peak_search"]["peak_count"] is None
    assert state == "warn" and message in line and message in run_status(report, 0)
    html = report_html(report, pipeline_markdown(report), curve=b"curve")
    assert message in html and "Check fit warnings" not in html
    for wrong in ("0 peaks", "No peak found", "no peaks on radial", "0 of 0"):
        assert wrong not in line and wrong not in html


def test_a_visible_ring_with_five_points_cannot_be_searched(exposure):
    session, options = exposure
    report = session.run_pipeline(options)
    search = report["peak_search"]
    assert search["points"] == 5 and search["radial_bins"] == 100
    _check_unavailable(report, "Peak search skipped")
    assert search["status"] == "insufficient_points" and search["min_points"] == 12
    assert "5 of 12" in automatic_outcome(report)[1]
    assert report["steps"][-1]["summary"].startswith("Peak search skipped")


@pytest.mark.parametrize("count", [0, 11, 12, 100])
def test_count_only_usable_points(exposure, monkeypatch, count):
    session, options = exposure
    x = np.arange(100) * .01
    profile = Profile.of(x, np.full_like(x, 42), pixels=np.arange(len(x)) < count)
    monkeypatch.setattr(session.catalog, "_profile", lambda key: (None, profile))
    report = session.run_pipeline(options)
    search = report["peak_search"]
    assert search["points"] == count and not report["peaks"]
    if count < 12:
        _check_unavailable(report, "Peak search skipped")
    else:
        assert search["status"] == "completed" and not report["needs_attention"]
        assert search["peak_count"] == 0
        assert "No peaks detected" in automatic_outcome(report)[1]
        assert "0 of 0" not in pipeline_markdown(report)


def test_failed_rerun_cannot_reuse_previous_search(exposure, monkeypatch):
    session, options = exposure
    x = np.arange(200) * .01
    profile = Profile.of(x, 10 + 500 * np.exp(-((x - 1) / .03)**2))
    monkeypatch.setattr(session.catalog, "_profile", lambda key: (None, profile))
    assert session.run_pipeline(options)["peaks"]

    def broken(key):
        raise ValueError("unavailable radial data")

    monkeypatch.setattr(session.catalog, "_profile", broken)
    report = session.run_pipeline(options)
    _check_unavailable(report, "Peak search failed")
    assert report["peak_search"]["status"] == "failed"
    assert report["steps"][-1]["error"]
    assert "radial" not in report["tables"]["peaks"]


def test_missing_search_does_not_make_peaks_appear_or_disappear():
    from src.gimap.features.assistant.application import series_changes, series_markdown

    skipped = {"ok": True, "peak_search": {"status": "insufficient_points", "points": 5, "min_points": 12}}
    measured = {"ok": True, "peaks": [{"q": 1.0, "fwhm": 0.02}]}
    for start, end in [(skipped, measured), (measured, skipped)]:
        assert series_changes(start, end) == []
        assert "Cannot compare peaks" in series_markdown(start, end)


def test_tool_counts_only_the_finite_bins_in_the_requested_interval(exposure, monkeypatch):
    session, _options = exposure
    x = np.arange(100) * .01
    y = np.full_like(x, 42)
    y[4] = np.nan
    profile = Profile.of(x, y)
    monkeypatch.setattr(session.catalog, "_profile", lambda key: (None, profile))
    result = session.call("find_peaks", {"curve": "radial", "q_min": .01, "q_max": .12})
    assert not result.is_error and "11 of 12" in result.summary
    assert result.data["status"] == "insufficient_points"
    assert result.data["peak_count"] is None

"""A calibration chosen for the run, then replaced in Analyze: the next run must not put the file back.

After a run used the file chosen with Choose calibration…, a geometry the person applies in Analyze (Calibrate…,
Load .poni…, another profile) withdraws that answer for the folder, the bar names the geometry in use, and the line
under Run says what happened. A beam centre a run refines does not count as another geometry."""

from __future__ import annotations

from types import SimpleNamespace


def _status(profile, path, origin="chosen"):
    return {"path": "/data/agbh_0001.edf", "geometry": {"instrument_profile": profile, "calibration_origin": origin,
                                                       "poni_reference": {"path": path}, "distance_mm": 1583.3}}


def test_a_geometry_applied_in_analyze_withdraws_the_runs_calibration(qt_application, monkeypatch) -> None:
    from src.gimap.features.assistant.presentation.guided_analysis import GuidedAnalysis

    status = {"now": _status("Pilatus1M 981×1043", "/data/beamline_geometry.poni")}
    automation = SimpleNamespace(status=lambda: status["now"])
    guided = GuidedAnalysis(lambda: automation)
    try:
        guided._shown_path = "/data/agbh_0001.edf"
        guided._answers["calibration"] = "/data/beamline_geometry.poni"
        guided._choice_applied("/data/beamline_geometry.poni")
        guided._refresh_inputs()
        assert guided._answer("calibration") == "/data/beamline_geometry.poni"  # the same geometry: kept
        status["now"]["geometry"]["distance_mm"] = 1583.4  # (a centre or distance refined: the same profile)
        guided._refresh_inputs()
        assert guided._answer("calibration") == "/data/beamline_geometry.poni"
        status["now"] = _status("Pilatus 1M 981×1043", "/data/agbh_0001.gimap-calibration.json", "calibrated")
        guided._refresh_inputs()
        assert not guided._answer("calibration") and "Selected" not in guided.input_summary.text()
        assert guided._saying() == ("The geometry set in Analyze (Pilatus 1M 981×1043) replaces "
                                    "beamline_geometry.poni, the calibration chosen for the run: the next run uses "
                                    "it. Choose calibration… to use the file again.")
        assert guided.options().calibration is None
    finally:
        guided.deleteLater()

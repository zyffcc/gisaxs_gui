"""The automatic analysis says what it is doing, can be stopped between steps, and keeps what it found."""

from __future__ import annotations

import threading
from pathlib import Path

from src.gimap.features.assistant.application import PipelineOptions, StandardPipeline, step_text
from tests.test_assistant_pipeline import setup


def test_a_stop_ends_the_run_before_the_next_step_and_keeps_the_report(tmp_path: Path) -> None:
    catalog, _workbench, _calibrator = setup(tmp_path, notes="P03 GIWAXS, alpha_i = 0.2 deg")
    stop, events = threading.Event(), []

    def seen(event: dict) -> None:
        events.append(event)
        if event["state"] == "done" and event["tool"] == "calibrate_geometry":
            stop.set()  # pressed while the (slow) geometry fit was running: it finishes, nothing after it starts

    report = StandardPipeline(
        catalog, PipelineOptions(energy_kev=12.4, notes="P03 GIWAXS, alpha_i = 0.2 deg"), stop=stop, events=seen,
    ).run()
    tools = [step["tool"] for step in report["steps"]]
    assert report["stopped"] and report["stopped"] not in tools and not report["ok"]
    assert "stopped_during" not in report  # (the next step had not begun)
    assert tools[-1] == "calibrate_geometry" and "find_peaks" not in tools
    assert report["tables"]["calibrations"]  # what was found (the fitted geometry) is kept in the report
    assert any(item["what"] == "stopped" for item in report["decisions"])
    starts = [event for event in events if event["state"] == "start"]
    assert len(starts) == len(tools) and all("seconds" in event for event in events if event["state"] == "done")
    full = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4)).run()
    assert full["stopped"] is None


def test_step_texts_are_sentences() -> None:
    assert step_text("ring_orientation", {"q_center": 1.2345}) == "Orientation of the ring at q = 1.234 Å⁻¹"
    assert step_text("ring_orientation") == "Orientation of the ring"
    assert step_text("unknown_tool") == "Unknown tool"


def test_the_panel_follows_the_run_and_offers_to_keep_or_discard(tmp_path: Path) -> None:
    from src.gimap.features.assistant.presentation.guided_progress import GuidedProgressPanel
    from tests.test_analyze_workspace import _app

    _app()
    panel = GuidedProgressPanel()
    panel.start("Working…")
    assert not panel.isHidden() and panel.stop_button.isEnabled()
    panel.step({"state": "start", "tool": "get_status", "arguments": {}})
    panel.step({"state": "done", "tool": "get_status", "seconds": 0.2})
    panel.step({"state": "start", "tool": "calibrate_geometry", "arguments": {}})
    assert "Fitting the geometry" in panel.now_label.text()
    assert "✓" in panel.phases_label.text() and "Geometry" in panel.phases_label.text()
    stops = []
    panel.stopRequested.connect(lambda: stops.append(1))
    panel.stop_button.click()
    assert stops and not panel.stop_button.isEnabled()
    assert panel.now_label.text().startswith("Stopping “Fitting the geometry")  # a long step that asks for Stop
    assert "at its next round" in panel.now_label.text()
    panel.step({"state": "done", "tool": "calibrate_geometry", "seconds": 30.0})
    panel.finish({"stopped": "set_frame", "steps": []})
    assert "Stopped after 2 steps, before: " in panel.now_label.text() and not panel.after_row.isHidden()
    panel.finish({"stopped": "calibrate_geometry", "stopped_during": True, "steps": []})  # cut short, not unbegun
    assert "Stopped after 2 steps, during: Fitting the geometry" in panel.now_label.text()
    discarded = []
    panel.discardRequested.connect(lambda: discarded.append(1))
    panel.discard_button.click()
    assert discarded


def test_a_finished_run_counts_the_steps_of_its_list() -> None:
    """Several tools make one step of the list under Steps: the count beside the time is that of the list."""
    from src.gimap.features.assistant.presentation.guided_progress import GuidedProgressPanel
    from tests.test_analyze_workspace import _app

    _app()
    panel = GuidedProgressPanel()
    panel.start("Working…")
    for tool in ("get_status", "set_frame", "calibrate_geometry", "calibrate_geometry"):
        panel.step({"state": "start", "tool": tool, "arguments": {}})
        panel.step({"state": "done", "tool": tool, "seconds": 0.1})
    panel.finish({"ok": True, "steps": []})
    ticked = panel.phases_label.text().count("✓")
    assert ticked < 4 and panel.elapsed_label.text().startswith(f"{ticked} steps · ")


def test_a_step_cut_short_by_stop_ends_the_run_as_stopped_not_failed(tmp_path: Path) -> None:
    """A long step asks for Stop while it runs (the fit of a GISAXS cut, the geometry fit) and ends with an error:
    that is the stop, not a failure of the step."""
    catalog, _workbench, _calibrator = setup(tmp_path, notes="P03 GIWAXS, alpha_i = 0.2 deg")
    stop = threading.Event()
    execute = catalog.execute

    def cut_short(call):
        if call.name == "calibrate_geometry":
            stop.set()
            raise_outcome = execute(type(call)(call.id, "no_such_tool", {}))  # an error outcome, as a cancelled fit gives
            return raise_outcome
        return execute(call)

    catalog.execute = cut_short
    report = StandardPipeline(
        catalog, PipelineOptions(energy_kev=12.4, notes="P03 GIWAXS, alpha_i = 0.2 deg"), stop=stop).run()
    assert report["stopped"] == "calibrate_geometry" and not report["failed"] and report["stopped_during"]
    assert "calibrate_geometry" not in [step["tool"] for step in report["steps"]]
    assert any(item["what"] == "stopped" and item["decision"] == "during calibrate_geometry"
               for item in report["decisions"])  # (it had begun: during, not before)


def test_the_panel_says_what_the_fit_of_a_cut_is_doing() -> None:
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.presentation.guided_progress import GuidedProgressPanel
    from tests.test_analyze_workspace import _app

    _app()
    panel = GuidedProgressPanel()
    try:
        panel.start("Working…")
        panel.fit_progress({"stage": "refinement", "done": 0, "total": 6})  # no step under way: nothing to say
        panel.step({"state": "start", "tool": "fit_horizontal_cut", "arguments": {}})
        assert "Fitting the suggested models" not in panel.now_label.text()
        panel.fit_progress({"stage": "refinement", "done": 2, "total": 6})
        line = panel.now_label.text()
        assert line.startswith("Now: Predicting the particles of the horizontal cut")
        assert line.endswith("\nFitting the suggested models: composition 3 of 6")
        panel.fit_progress({"best": "sphere (S) + upright cylinder", "chi2": 1.2345})
        assert panel.now_label.text().endswith("\nLeading model so far: sphere (S) + upright cylinder")
        panel.fit_progress({"stage": "sampling", "done": 4, "total": 4})
        assert "68 % intervals of the solutions: solution 4 of 4\nLeading model so far" in panel.now_label.text()
        apply_language("zh")
        try:
            panel._show_now()
            assert "计算各个解的 68 % 区间：第 4 / 4 个解" in panel.now_label.text()
            assert "目前领先的模型：sphere (S) + upright cylinder" in panel.now_label.text()
        finally:
            apply_language(DEFAULT_LANGUAGE)
        panel.stop_button.click()  # Stop says that the fit ends at its next round, not the stage
        assert panel.now_label.text().startswith("Stopping “Predicting the particles")
        panel.step({"state": "done", "tool": "fit_horizontal_cut", "seconds": 70.0})
        panel.step({"state": "start", "tool": "get_status", "arguments": {}})
        assert "Leading model so far" not in panel.now_label.text()  # the next step starts afresh
    finally:
        panel.deleteLater()

"""The automatic analysis's progress bar moves during the fit of a GISAXS cut, by the fit's stages and the
composition or solution under way, and never back: a fit of minutes no longer holds it at one place."""

from __future__ import annotations


def test_the_bar_moves_within_the_fit_and_never_back():
    from src.gimap.features.assistant.presentation.guided_progress import GuidedProgressPanel
    from tests.test_analyze_workspace import _app

    _app()
    panel = GuidedProgressPanel()
    try:
        panel.start("Working…")
        panel.step({"state": "start", "tool": "get_status", "arguments": {}})
        panel.step({"state": "done", "tool": "get_status", "seconds": 0.2})
        panel.step({"state": "start", "tool": "fit_horizontal_cut", "arguments": {}})
        values = [panel.bar.value()]
        for info in ({"stage": "proposals", "done": 0, "total": 3}, {"stage": "refinement", "done": 1, "total": 3},
                     {"stage": "refinement", "done": 2, "total": 3}, {"best": "sphere (S)"},
                     {"stage": "sampling", "done": 0, "total": 2}, {"stage": "proposals", "done": 0, "total": 3}):
            panel.fit_progress(info)
            values.append(panel.bar.value())
        assert values == sorted(values) and values[-1] > values[0]  # forward, and only forward
        assert values[-1] < panel.bar.maximum()
        panel.step({"state": "done", "tool": "fit_horizontal_cut", "seconds": 120.0})
        assert panel.bar.value() >= values[-1]  # (the step's end does not set it back)
        panel.finish({"ok": True, "steps": []})
        assert panel.bar.value() == panel.bar.maximum()
    finally:
        panel.deleteLater()

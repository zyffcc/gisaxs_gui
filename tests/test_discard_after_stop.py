"""Discard after Stop: the complete results the stopped run replaced come back while Analyze's inputs are still
theirs; when the stopped run changed them (or there were none), the Results tab is empty, as before."""

from types import SimpleNamespace

from src.gimap.features.assistant.presentation.guided_analysis import RESTORED, GuidedAnalysis


def _guided(inputs_now):
    said, shown = [], []
    guided = SimpleNamespace(
        _reports={}, _snapshots={}, _replaced=None, _expired=False, _frames_elsewhere=False,
        _snapshot=lambda: inputs_now, _sync_actions=lambda: None, _say=lambda text: said.append(text()),
        _restore=lambda report, start: setattr(guided, "report", report) or shown.append(report),  # (its file's)
        progress_panel=SimpleNamespace(dismiss=lambda: None), results=SimpleNamespace(hide=lambda: shown.append(None)))
    guided._bring_back = lambda before: GuidedAnalysis._bring_back(guided, before)
    return guided, said, shown


def test_discard_after_stop_shows_the_results_from_before_the_run_again():
    complete = {"ok": True, "frame": "/data/film_0001.tif", "needs_attention": []}
    stopped = {"ok": False, "stopped": "fit_crystal_orientation", "frame": "/data/film_0001.tif"}
    guided, said, shown = _guided(("inputs",))
    guided.report, guided._before_run = stopped, (complete, None, ("inputs",))
    GuidedAnalysis.discard(guided)
    assert guided.report is complete and shown == [complete] and said == [RESTORED]
    assert list(guided._reports.values()) == [(complete, None)] and guided._before_run is None


def test_inputs_the_stopped_run_changed_leave_the_results_tab_empty():
    complete = {"ok": True, "frame": "/data/film_0001.tif"}
    stopped = {"ok": False, "stopped": "fit_crystal_orientation", "frame": "/data/film_0001.tif"}
    guided, said, shown = _guided(("other inputs",))
    guided.report, guided._before_run = stopped, (complete, None, ("inputs",))
    GuidedAnalysis.discard(guided)
    assert guided.report is None and shown == [None] and said != [RESTORED]
    guided, said, shown = _guided(("inputs",))  # results of another frame: not shown for this one
    guided.report, guided._before_run = stopped, (dict(complete, frame="/data/film_0002.tif"), None, ("inputs",))
    GuidedAnalysis.discard(guided)
    assert guided.report is None and shown == [None]

"""Frame changes in a single stack must not give an old AI report new provenance."""
import threading

import h5py
import numpy as np
import pytest
from PIL import Image
from PyQt5.QtWidgets import QApplication, QFileDialog

from src.gimap.features.assistant.application import AnalysisGoals, PERMISSION_AUTO, PERMISSION_PREVIEW
from tests.assistant_fakes import ScriptedLlm, call, report, turn
from tests.test_assistant_gui import _controller, _services, _wait, analyze


@pytest.fixture
def stack(analyze, tmp_path):
    window, page, context = analyze
    first = np.asarray(Image.open(page.view_model.current_path))
    path = tmp_path / "stack_giwaxs.nxs"
    with h5py.File(path, "w") as f:
        f.create_dataset("entry/instrument/detector/data", data=np.stack([first, first * 2]))
    page.add_paths([path])
    page.show_frame(page.view_model.state.files.index(path), 0)
    assert page.tasks.wait(30)
    assert page.automation().status()["frame"] == 1
    assert page.automation().status()["frames"] == 2

    def begin(*extra, permission=PERMISSION_AUTO):
        client = ScriptedLlm([turn(call("find_peaks", curve="radial")), *extra,
                              turn(report(("peaks", "done"), summary="First interpretation."))])
        ctl = _controller(window, page, context, _services(tmp_path, client))
        assert ctl.run(AnalysisGoals(goals=("peaks",), permission=permission))
        return ctl, client
    yield page, begin


def test_manual_switch_invalidates_immediately_and_blocks_export_and_follow_up(stack, monkeypatch):
    page, begin = stack
    ctl, client = begin()
    _wait(lambda: ctl.outcome is not None)
    panel = ctl.panel
    assert "First interpretation" in panel.report_view.toPlainText()
    assert "Frame 1" in panel.task_label.text()
    assert "Frame 1" in ctl.report_document(ctl.outcome)
    panel.copy_button.click()
    assert "Frame 1" in QApplication.clipboard().text()
    page.show_frame(page.view_model.state.current_index, 1)
    assert not panel.follow_button.isEnabled() and not panel.copy_button.isEnabled()
    assert not panel.save_button.isEnabled() and not panel.new_frame.action_button.isHidden()
    assert "Frame 2" in panel.new_frame.title_label.text()
    assert panel.new_frame.action_button.isEnabled()
    assert "First interpretation" not in panel.report_view.toPlainText()
    assert "out of date" in panel.state_label.text().lower()
    assert page.tasks.wait(30)
    assert page.automation().status()["frame"] == 2
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: pytest.fail("stale export"))
    assert ctl.save_report() is None
    assert not ctl.follow_up("Please check the peaks")
    assert len(client.requests) == 2
    client.turns.extend([turn(call("find_peaks", curve="radial")), turn(report(("peaks", "done")))])
    assert ctl.run(AnalysisGoals(goals=("peaks",), permission=PERMISSION_AUTO))
    _wait(lambda: ctl.outcome is not None)
    assert "Frame 2" in panel.task_label.text()


@pytest.mark.parametrize("change", ["set_frame", "set_radial_bins"])
def test_tool_change_requires_fresh_evidence(stack, change):
    page, begin = stack
    args = {"frame": 2} if change == "set_frame" else {"bins": 640}
    ctl, _ = begin(turn(call(change, **args)))
    _wait(lambda: ctl.outcome is not None)
    assert all(step.ok for step in ctl.outcome.steps)
    assert not ctl.outcome.results.peak_searches
    assert "Missing calculation" in ctl.panel.report_view.toPlainText()
    assert "First interpretation" not in ctl.report_document(ctl.outcome)
    if change == "set_frame":
        assert "Frame 2" in ctl.panel.task_label.text()


@pytest.mark.parametrize("preview", [True, False])
def test_new_search_is_bound_to_second_frame_even_when_preview_restores_first(stack, preview):
    page, begin = stack
    ctl, _ = begin(turn(call("set_frame", frame=2)), turn(call("find_peaks", curve="radial")),
                   permission=PERMISSION_PREVIEW if preview else PERMISSION_AUTO)
    _wait(lambda: ctl.outcome is not None)
    assert ctl.outcome.results.peak_searches["radial"].peaks
    assert ctl.outcome.results.status["frame"] == 2
    assert "Frame 2" in ctl.panel.task_label.text()
    assert page.automation().status()["frame"] == (1 if preview else 2)
    assert ctl.panel.follow_button.isEnabled() != preview
    assert ("First interpretation" in ctl.panel.report_view.toPlainText()) != preview
    if preview:
        assert ctl.panel.operations.cards and not ctl.panel.save_button.isEnabled()


def test_manual_switch_while_waiting_for_report_cannot_restore_old_tables(stack):
    page, begin = stack
    waiting, go = threading.Event(), threading.Event()

    def delayed(messages):
        waiting.set()
        assert go.wait(15)
        return turn(report(("peaks", "done"), summary="Delayed interpretation."))

    ctl, _ = begin(delayed)
    try:
        _wait(waiting.is_set)
        page.show_frame(page.view_model.state.current_index, 1)
        assert page.tasks.wait(30)
    finally:
        go.set()
    _wait(lambda: ctl.outcome is not None)
    assert "out of date" in ctl.panel.state_label.text().lower()
    assert "Delayed interpretation" not in ctl.panel.report_view.toPlainText()
    assert not ctl.panel.save_button.isEnabled()


def test_orientation_records_its_own_window_without_discarding_the_radial_search(stack):
    page, begin = stack
    ctl, _ = begin(turn(call("ring_orientation", q_center=0.40)))
    _wait(lambda: ctl.outcome is not None)
    data = ctl.outcome.results
    assert data.status["giwaxs"]["chi_q_window"] == page.automation().status()["giwaxs"]["chi_q_window"]
    assert data.rings and data.peak_searches["radial"].peaks and ctl.panel.save_button.isEnabled()


def test_change_during_save_dialog_invalidates_export(stack, monkeypatch, tmp_path):
    page, begin = stack
    ctl, _ = begin()
    _wait(lambda: ctl.outcome is not None)
    target = tmp_path / "invalid.html"

    def change(*args):
        page.view_model.set_sum_count(2)
        page.run_analysis()
        return str(target), "HTML"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", change)
    assert ctl.save_report() is None and not target.exists()
    assert page.tasks.wait(30)

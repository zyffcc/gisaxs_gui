"""An optimizer can stop successfully while missing the data by many standard deviations."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
from PyQt5.QtWidgets import QApplication
from PyQt5.QtTest import QTest

from src.gimap.features.fitting.application.fit_quality import POOR_FIT, UNFINISHED_FIT, caution
from tests.test_fit_page import _curve_file, _page, _wait


@pytest.mark.parametrize("weight,choice,value,expected", [
    ("sigma", "file", 10., ""), ("sigma", "file", 10.01, POOR_FIT),
    ("relative", "file", 41., ""), ("sigma", "relative", 41., ""),
    ("sigma", "poisson", 41., ""), ("relative", "none", 41., ""),
])
def test_high_scatter_has_a_noise_scale_only_for_file_sigma(weight, choice, value, expected):
    result = SimpleNamespace(stopped=False, converged=True, weighting=weight,
                             model=SimpleNamespace(weighting=choice), chi2_reduced=value)
    assert caution(result) == expected
    result.converged = False
    assert caution(result) == UNFINISHED_FIT


def test_converged_poor_fit_keeps_caution_in_report_record_and_reopen(tmp_path):
    p = _page()
    try:
        p.open_curve(_curve_file(tmp_path))
        p.run_fit("local")
        _wait(p)
        original = p.session.result
        p.session.result = replace(original, converged=True, start_kept=False, chi2_reduced=33.)
        p._model_changed()
        assert p.step_rail.state("fit") == p.step_rail.state("results") == "warn"
        assert "poor fit" in p.step_rail.detail("fit")
        assert POOR_FIT in p.quality_label.text() and "well above" not in p.warnings_label.text()
        # what to do next is said under it, with one click to Predict parameters where the network is there
        line, action = p.poor_fit_next(p.session.result)
        assert line in p.quality_label.text()
        if p.predict_available():
            assert line.startswith("Next: Predict parameters") and action[0] == "Predict Parameters"
        else:
            assert line.startswith("Next: check the model") and action is None
        assert p.poor_fit_next(replace(p.session.result, method="predict"))[0].startswith("Next: check the model")
        p.session.predict_run = {"stopped": False, "network": "flow_v1"}  # Predict ran on this curve: a Refine of
        assert p.poor_fit_next(p.session.result)[0].startswith("Next: check the model")  # its proposal asks no rerun
        p.session.predict_run = {"stopped": True, "finished": 3, "total": 40}  # stopped early: still worth a full run
        assert p.poor_fit_next(p.session.result)[1] == (action if p.predict_available() else None)
        p.session.predict_run = None
        other = _page()
        try:
            assert other.apply_project_state(json.loads(json.dumps(p.project_state()))) == []
            assert POOR_FIT in other.quality_label.text() and other.step_rail.state("fit") == "warn"
            other.set_range((.2, 1.))
            assert "Changed after the fit" in other.quality_label.text()
            assert POOR_FIT not in other._report_text("markdown")
        finally:
            other.dispose()
        p.show_uncertainty()
        assert POOR_FIT in p.uncertainty_summary.text()
        for fmt in ("markdown", "html", "text"):
            assert POOR_FIT in p._report_text(fmt)
        p.uncertainty_dialog.close()
        record = tmp_path / "fit.json"
        p.export_data_dialog(record.with_suffix(".csv"))
        saved = json.loads(record.read_text(encoding="utf-8"))["fit"]
        assert saved["converged"] and saved["quality_warning"] == POOR_FIT
        p.session.clear_curve()
        assert p.open_curve_file(record)
        assert POOR_FIT in p.quality_label.text()
        assert p.open_curve(_curve_file(tmp_path, name="other.dat"))
        p.show_uncertainty()
        assert POOR_FIT not in p.quality_label.text() + p.uncertainty_summary.text()
    finally:
        p.uncertainty_dialog.close()
        p.dispose()


def test_reopen_report_already_visible_behind_main_window(tmp_path):
    p = _page()
    try:
        p.open_curve(_curve_file(tmp_path))
        d = p.uncertainty_dialog
        p.uncertainty_button.click()
        QTest.qWait(20)
        p.uncertainty_tabs.setCurrentIndex(1)
        for action in (p.activateWindow, d.showMinimized, d.close):
            action()
            p.activateWindow()
            QTest.qWait(30)
            p.uncertainty_button.click()
            QTest.qWait(40)
            assert d.isVisible() and not d.isMinimized() and QApplication.activeWindow() is d
            assert p.uncertainty_tabs.currentIndex() == 1
    finally:
        p.uncertainty_dialog.close()
        p.dispose()

def test_scrolling_the_results_cannot_replace_the_refinement_with_a_prediction(tmp_path):
    from PyQt5.QtCore import QPointF, QPoint, Qt
    from PyQt5.QtGui import QWheelEvent
    from PyQt5.QtWidgets import QScrollArea
    from tests.test_fit_results_kept import _predicted

    page = _predicted(tmp_path)
    try:
        page.run_fit("local")
        _wait(page)
        page.resize(1024, 640)
        QTest.qWait(100)
        combo = page.solution_selector
        before = page.session.result
        assert before is not None and combo.currentData() is None and combo.count() > 1
        container = combo.parentWidget()
        while container is not None and not isinstance(container, QScrollArea):
            container = container.parentWidget()
        bar = container.verticalScrollBar()
        bar.setValue(0)
        assert bar.maximum() > 0
        combo.setFocus()
        center = combo.rect().center()
        event = QWheelEvent(QPointF(center), QPointF(combo.mapToGlobal(center)), QPoint(), QPoint(0, -360),
                            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(combo, event)
        assert page.session.result is before and combo.currentData() is None
        assert bar.value() > 0
        QTest.keyClick(combo, Qt.Key_Down)
        assert page.session.result is None and combo.currentData() == 0
    finally:
        page.dispose()

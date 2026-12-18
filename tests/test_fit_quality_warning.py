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
        # Predict ran on this curve (its record as Predict writes it): a Refine of its proposal asks no rerun
        p.session.predict_run = {"stopped": False, "network": "flow_v1", "seconds": 4.0, "reproduction": {"kind": "x"}}
        assert p.poor_fit_next(p.session.result)[0].startswith("Next: check the model")
        p.session.predict_run = {"reproduction": {"kind": "x"}}  # a solution of Analyze's: Predict here is worth it
        assert p.poor_fit_next(p.session.result)[1] == (action if p.predict_available() else None)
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


def _fitted_with_ripple(ripple: float, noise: float = 0.002, *, bump: float = 0.0):
    """The truth with a slow ripple of ``ripple`` (a fraction of I), a narrow bump of ``bump`` (a fraction of I, over
    three points) and σ = ``noise`` of I, fitted from the truth."""
    import numpy as np

    from src.gimap.features.fitting.application.single_fit import evaluate
    from src.gimap.features.fitting.domain.fit_engine import FitData, fit
    from tests.test_fit_page import Q_NM, _truth

    exact = evaluate(_truth(), Q_NM)
    sigma = noise * exact
    shape = 1.0 + ripple * np.sin(2 * np.pi * Q_NM / 0.6)
    middle = Q_NM.size // 2
    shape[middle - 1:middle + 2] += bump
    measured = exact * shape + np.random.default_rng(5).normal(0.0, sigma)
    return fit(_truth(), FitData.prepare(Q_NM, measured, sigma), method="local")


def test_very_precise_data_that_the_model_follows_within_one_percent_are_not_a_misfit():
    """Precise data show small effects (binning, q resolution) beyond their noise: that is no reason not to quote a fit
    that follows the curve within 1 % of the intensity, only a reason to read its ± as the noise's alone."""
    from src.gimap.features.fitting.application.fit_quality import (
        PRECISE_DATA, SYSTEMATIC_FIT, precise_data, precision_note,
    )

    close = _fitted_with_ripple(0.004)
    assert close.systematic > 1.0 and close.systematic_relative < 0.01  # beyond the noise, within 1 % of I
    assert caution(close) == "" and 0.1 < precise_data(close) < 1.0
    assert precision_note(close) == PRECISE_DATA.format(percent=f"{precise_data(close):.2g}")
    far = _fitted_with_ripple(0.04, noise=0.02)  # a model 4 % off the curve, 2 σ: χ²ᵣ below POOR_CHI2
    assert caution(far) == SYSTEMATIC_FIT and precision_note(far) == ""
    unknown = replace(close, point_relative=float("nan"))  # a result saved before the relative measure
    assert caution(unknown) == SYSTEMATIC_FIT and precision_note(unknown) == ""


def test_high_counts_with_a_model_within_one_percent_are_not_a_poor_fit_but_a_missed_peak_is():
    """With σ of 0.05 % of I, a smooth 0.5 % deviation gives χ²ᵣ far above 10 though the model follows the curve;
    a narrow bump the model misses is a poor fit, though an 11-point mean would average it below 1 %."""
    from src.gimap.features.fitting.application.fit_quality import POOR_CHI2, POOR_FIT, precise_data

    smooth = _fitted_with_ripple(0.005, noise=0.0005)
    assert smooth.chi2_reduced > POOR_CHI2 and caution(smooth) == "" and 0.1 < precise_data(smooth) < 1.0
    peak = _fitted_with_ripple(0.003, noise=0.0005, bump=0.05)  # 5 % over three points: 100 σ
    assert peak.chi2_reduced > POOR_CHI2 and peak.point_relative > 0.01
    assert caution(peak) == POOR_FIT and precise_data(peak) != precise_data(peak)  # NaN


def test_the_precision_note_is_shown_under_the_quality_and_in_the_record(tmp_path):
    from src.gimap.features.fitting.application.fit_quality import precision_note
    from src.gimap.features.fitting.presentation.single.solution_texts import precise_data_text

    p = _page()
    try:
        p.open_curve(_curve_file(tmp_path))
        p.run_fit("local")
        _wait(p)
        p.session.result = replace(p.session.result, converged=True, start_kept=False, chi2_reduced=2.0,
                                   systematic=1.2, systematic_relative=0.005, point_relative=0.0)
        p._model_changed()
        assert p.step_rail.state("fit") == "ok"
        assert precise_data_text(p.session.result) in p.quality_label.text() and "⚠" not in p.quality_label.text()
        assert precision_note(p.session.result) in p._report_text("markdown")
    finally:
        p.dispose()

"""First run of Single analysis, through the same buttons as a person opening a file."""
import json

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QFileDialog

from src.gimap.app.presentation.i18n import apply_language
from src.gimap.app.presentation.components.toast import visible_toasts
from src.gimap.app.project import _close_curve
from src.gimap.features.fitting.application.curve_units import CHOSEN, FROM_FILE
from tests.test_fit_page import Q_NM, _curve_file, _page, _predicting, _wait
from tests.test_handover import _fit_input
from tests.test_wave2b_fitting_drops import _drop, _mime


@pytest.fixture
def page():
    shown = _page()
    shown.resize(1090, 680)
    QApplication.processEvents()
    try:
        yield shown
    finally:
        apply_language("en")
        shown.dispose()
        shown.close()


def click(button):
    assert button.isVisible() and button.isEnabled()
    QTest.mouseClick(button, Qt.LeftButton)
    QApplication.processEvents()


def test_single_file_open_confirm_refine_save_and_reopen(page, tmp_path, monkeypatch):
    assert page.step_rail.state("model") == "pending"
    assert page.open_hint.isVisible() and not page.range_min_spin.isVisible()
    path = _curve_file(tmp_path, name="sphere.dat")
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(path)], ""))
    click(page.open_curve_step_button)
    assert page.unit_panel.isVisible() and not page.plot.isVisible()
    assert "0.008" in page.raw_q_label.text()
    assert not page.fit_button.isEnabled() and not page.export_button.isEnabled()
    assert page.project_state()["curve"] is None
    page.run_fit()
    assert not page.fit_running() and page.session.result is None
    assert page.export_data_dialog(tmp_path / "bad.csv") is None
    assert not (tmp_path / "bad.csv").exists()
    click(page.use_angstrom)
    assert page.step_rail.current() == "model" and page.plot.isVisible()
    assert page.session.curve.unit_from == CHOSEN and not visible_toasts(page)
    np.testing.assert_allclose(page.session.curve.q, Q_NM)
    click(page.fit_button)
    _wait(page)
    assert page.session.result_is_current() and page.step_rail.current() == "results"
    target = tmp_path / "result.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    click(page.export_data_step_button)
    record = target.with_suffix(".json")
    assert json.loads(record.read_text(encoding="utf-8"))["curve"]["q_unit_from"] == CHOSEN
    fitted_model = page.session.model
    saved = json.loads(json.dumps(page.project_state()))
    _close_curve(page)
    assert page.apply_project_state(saved) == []
    assert page.session.result_is_current() and page.session.curve.unit_from == CHOSEN
    assert page.session.model == fitted_model
    assert page.open_curve_file(record)
    assert page.session.curve.unit_from == CHOSEN
    np.testing.assert_allclose(page.session.curve.q, Q_NM)


def test_drop_keeps_the_clean_half_during_unit_review_and_in_saved_fit(page, tmp_path):
    a = _curve_file(tmp_path, signed=True, name="first.dat")
    b = _curve_file(tmp_path, signed=True, name="second.dat")
    raw = np.loadtxt(b)
    raw[raw[:, 0] < 0, 1] *= 100
    np.savetxt(b, raw)
    assert page.open_curve(a, "positive")
    prior = page.session
    assert _drop(page, _mime(b))
    assert page.reviewing_unit() and page.session.side == "positive"
    click(page.unit_cancel)
    assert page.session is prior and page.session.side == "positive"
    assert _drop(page, _mime(b))
    click(page.use_angstrom)
    assert page.side_combo.currentData() == "positive"
    clean = raw[raw[:, 0] > 0]
    np.testing.assert_array_equal(page._data().intensity, clean[:, 1])
    page.set_method("local")
    click(page.fit_button)
    _wait(page)
    assert page.session.result_is_current() and "q > 0 half" in page.quality_label.text()
    target = tmp_path / "clean.csv"
    page.export_data_dialog(target)
    # (the # lines, then the column names: comments="#" skips the former once the names line is skipped)
    names_line = next(i for i, line in enumerate(target.read_text(encoding="utf-8").splitlines())
                      if not line.startswith("#"))
    np.testing.assert_allclose(np.loadtxt(target, delimiter=",", skiprows=names_line + 1)[:, 1:4], clean)
    record = target.with_suffix(".json")
    assert json.loads(record.read_text(encoding="utf-8"))["points"]["halves_used"] == "positive"
    page.set_side("negative")
    assert page.session.result is None
    assert page.open_curve_file(record)
    assert page.session.side == "positive"
    np.testing.assert_array_equal(page._data().intensity, clean[:, 1])
    assert page.open_curve(a, "negative") and page.session.side == "negative"


def test_drag_unit_choice_is_asked_once_per_folder_and_can_be_corrected(page, tmp_path):
    path = _curve_file(tmp_path)
    assert _drop(page, _mime(path))
    apply_language("zh", [page])
    page.refresh_language()
    assert "文件没有注明单位" in page.raw_q_label.text()
    click(page.use_nm)
    assert page.unit_setting() == "angstrom"
    np.testing.assert_allclose(page.session.curve.q, Q_NM / 10)
    page.show_step("curve")
    assert "为当前曲线手动选择" in page.curve_info.text()
    click(page.change_unit_button)  # asks again, though the folder has a unit
    assert page.reviewing_unit()
    click(page.use_angstrom)
    np.testing.assert_allclose(page.session.curve.q, Q_NM)
    # the next file of the folder opens in the unit chosen there, marked as chosen
    assert _drop(page, _mime(_curve_file(tmp_path, name="other.dat")))
    assert not page.reviewing_unit() and page.session.curve.name == "other.dat"
    page.show_step("curve")
    assert page.session.curve.unit_from == CHOSEN and page.change_unit_button.isVisible()
    np.testing.assert_allclose(page.session.curve.q, Q_NM)
    assert page.folder_unit(tmp_path / "third.dat") == "angstrom"
    # a file of another folder asks
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert _drop(page, _mime(_curve_file(elsewhere, name="far.dat")))
    assert page.reviewing_unit()
    click(page.unit_cancel)
    assert page.session.curve.name == "other.dat" and not page.reviewing_unit()


def test_cancel_restores_previous_results_and_new_sample_cannot_borrow_a_unit(page, tmp_path):
    jobs = _predicting(page, [6.0])
    assert page.open_curve_file(_fit_input(tmp_path / "cut_fit_input.dat"))
    assert page.session.curve.unit_from == FROM_FILE and not page.reviewing_unit()
    click(page.fit_button)
    _wait(page)
    before = page.session
    assert before.solutions and before.solutions_are_current()
    plain = _curve_file(tmp_path, signed=True, name="unknown.dat")
    assert page.open_curve_file(plain)
    page.run_fit("predict")
    QTest.keyClick(page, Qt.Key_Return, Qt.ControlModifier)
    assert len(jobs.payloads) == 1 and not page.fit_running()
    assert page.project_state()["curve"]["path"] == before.curve.path
    click(page.unit_cancel)
    assert page.session is before and page.step_rail.current() == "results"
    assert "Still showing cut_fit_input.dat" in page.status_label.text()
    assert page.session.solutions_are_current()
    assert page.open_curve_file(plain)
    click(page.use_nm)
    assert not page.session.solutions and page.step_rail.current() == "fit"
    assert page.unit_setting() == "angstrom"
    assert page.open_curve_file(_fit_input(tmp_path / "new_fit_input.dat"))
    assert not page.reviewing_unit() and page.session.curve.unit_from == FROM_FILE


def test_confirming_a_preview_does_not_read_another_files_numbers(page, tmp_path):
    path = _curve_file(tmp_path)
    assert page.open_curve_file(path)
    original = page.session.curve.source["sha256"]
    path.write_text("0.3 6\n0.4 5\n0.5 4\n", encoding="utf-8")
    click(page.use_nm)
    assert page.session.curve.source["sha256"] == original
    np.testing.assert_allclose(page.session.curve.q, Q_NM / 10)


def test_opening_a_new_project_discards_the_incomplete_preview(page, tmp_path):
    assert page.open_curve_file(_curve_file(tmp_path))
    _close_curve(page)
    page.apply_project_state({})
    assert page.session.curve is None and not page.reviewing_unit()
    assert page.open_curve_step_button.isVisible() and not page.fit_button.isEnabled()


def test_open_curve_with_several_files_opens_them_as_a_batch(page, tmp_path, monkeypatch):
    """As for several dropped files: Open Curve… with more than one curve file goes to the import preview."""
    paths = [str(_curve_file(tmp_path, name=f"sample_{index}.dat")) for index in range(2)]
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: (paths, ""))
    asked = []
    page.importCurvesRequested.connect(asked.append)
    click(page.open_curve_step_button)
    assert asked == [paths] and page.session.curve is None
    from PyQt5.QtWidgets import QWidget
    assert page.findChild(QWidget, "fitImportCurvesButton") is None  # no button of its own: in Open Curve's menu
    assert "Import Curves…" in [action.text() for action in page.open_button.menu().actions()]

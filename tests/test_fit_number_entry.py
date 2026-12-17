from __future__ import annotations

import json

import pytest
from PyQt5.QtCore import QLocale, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from tests.test_fit_page import _curve_file, _page, _wait

TAIL = ("globals", "res_amplitude")


def _manual(tmp_path):
    page = _page()
    page.open_curve(_curve_file(tmp_path))
    page.set_method("local")
    page.set_model(page.session.model.with_parameter(TAIL, value=2816.5315, free=True))
    page.show_step("model")
    QApplication.processEvents()
    return page


@pytest.mark.parametrize("inactive", [False, True])
def test_replace_decimal_then_fix_tail_without_enter_and_reopen(tmp_path, inactive):
    page = _manual(tmp_path)
    try:
        row = page.model_editor.row(TAIL)
        spin = row.value
        editor = spin.lineEdit()
        QTest.mouseClick(editor, Qt.LeftButton)
        assert editor.selectedText() == "2816.5315"
        QTest.mouseDClick(editor, Qt.LeftButton)
        QTest.mouseRelease(editor, Qt.LeftButton)
        assert editor.selectedText() == "2816.5315"
        if inactive:
            QApplication.setActiveWindow(None)
            assert not spin.hasFocus()
            spin.selectAll()
        QTest.keyClicks(spin, "0")
        row.free.click()  # a button can fire without taking focus
        p = page.session.model.get(TAIL)
        if inactive:
            QApplication.setActiveWindow(page)
        assert (p.value, p.free) == (0, False)
        page.run_fit()
        _wait(page)
        assert page.session.result_is_current()
        saved = json.loads(json.dumps(page.project_state()))
    finally:
        page.dispose()
    other = _page()
    try:
        assert not other.apply_project_state(saved)
        p = other.session.model.get(TAIL)
        assert (p.value, p.free) == (0, False)
        assert other.session.result_is_current()
    finally:
        other.dispose()


@pytest.mark.parametrize("language,typed", [("de_DE", "1.234"), ("de_DE", "1,234"), ("en_US", "1.234e0")])
def test_fit_uses_uncommitted_decimal_not_thousands(tmp_path, language, typed):
    page = _manual(tmp_path)
    try:
        row = page.model_editor.row(TAIL)
        row.free.setChecked(False)
        s = row.value
        s.setLocale(QLocale(language))
        s.setFocus()
        s.selectAll()
        QTest.keyClicks(s, typed)
        page.run_fit()
        _wait(page)
        assert page.session.result_is_current()
        assert page.session.model.get(TAIL).value == 1.234
    finally:
        page.dispose()


def test_no_fit_from_bad_separator_or_exponent_even_after_losing_focus(tmp_path):
    page = _manual(tmp_path)
    try:
        page.show_ranges_check.setChecked(True)
        s = page.model_editor.row((0, "R")).lower
        s.setLocale(QLocale("en_US"))
        original = s.value()
        for text in ("0,463", "1,234.5", "1.234,5", "4..7", "1e", "inf", "NaN"):
            s.setFocus()
            s.selectAll()
            QTest.keyClicks(s, text)
            assert not s.hasAcceptableInput(), s.text()
            QTest.keyClick(s, Qt.Key_Return)
            page.fit_button.setFocus()
            page.show_ranges_check.setChecked(False)
            page.run_fit()
            assert not page.fit_running() and s.value() == original
            assert text in s.text() and s.isVisibleTo(page)
            QTest.keyClick(s, Qt.Key_Escape)
            assert s.hasAcceptableInput()
        page.show_step("curve")
        s = page.range_min_spin
        s.setFocus()
        s.selectAll()
        QTest.keyClicks(s, "1.234e-1")
        QTest.keyClick(s, Qt.Key_Return)
        assert page.session.q_range[0] == pytest.approx(.1234)
    finally:
        page.dispose()


def test_invalid_single_edit_cannot_start_series_or_joint(tmp_path, monkeypatch):
    from tests.test_fit_series import _pages
    from src.gimap.features.fitting.presentation.single.joint_fit_dialog import JointFitDialog

    page, series = _pages()
    dialog = JointFitDialog(page, page.view_model, page)
    try:
        page.open_curve(_curve_file(tmp_path))
        page.show_step("model")
        s = page.model_editor.row(TAIL).value
        s.selectAll()
        QTest.keyClicks(s, "1.2.3")
        warnings = []
        monkeypatch.setattr(series, "_status", lambda text, level: warnings.append(level))
        monkeypatch.setattr(dialog, "_say", lambda text, level: warnings.append(level))
        dialog.specs = [object()]
        series.start()
        dialog.run()
        assert warnings == ["warning", "warning"]
        assert not series.running and not dialog.tasks.is_busy()
    finally:
        dialog.specs = []
        dialog.joint_dialog.close()
        series.dispose()
        page.dispose()


def test_incomplete_edit_does_not_follow_undo_or_another_curve(tmp_path):
    page = _manual(tmp_path)
    try:
        path = (0, "R")
        page.set_model(page.session.model.with_values({path: 7.65}))

        def unfinished():
            field = page.model_editor.row(("globals", "background")).value
            field.setFocus()
            field.selectAll()
            QTest.keyClicks(field, "1e-")
            assert not page.commit_fit_inputs()

        unfinished()
        page.undo()
        assert page.commit_fit_inputs()
        unfinished()
        page.redo()
        assert page.commit_fit_inputs()
        assert page.session.model.get(path).value == 7.65
        unfinished()
        assert page.open_curve(_curve_file(tmp_path, name="next.dat"))
        assert page.commit_fit_inputs()
        assert page.session.model.get(path).value == 7.65
        assert "Starting model from sample_fit_input.dat" in page.curve_chip.text()
        assert not page.session.result_is_current()
        assert page.open_curve(_curve_file(tmp_path, name="last.dat"))
        assert "Starting model from sample_fit_input.dat" in page.curve_chip.text()
        page.run_fit()
        _wait(page)
        assert page.session.result_is_current() and "Starting model from" not in page.curve_chip.text()
    finally:
        page.dispose()


@pytest.mark.parametrize("second_edit", [False, True])
def test_preparing_a_model_before_data_keeps_unconfirmed_edits(tmp_path, second_edit):
    from src.gimap.features.fitting.domain.fit_model import model_from_dict

    page = _page()
    try:
        page.show_step("model")
        QApplication.processEvents()
        QApplication.setActiveWindow(None)  # a modal can leave the window without focus
        radius = page.model_editor.row((0, "R")).value
        radius.selectAll()
        QTest.keyClicks(radius, "7.65")
        if second_edit:
            width = page.model_editor.row((0, "sigma_R"))
            width.value.selectAll()
            QTest.keyClicks(width.value, "0")
            width.free.click()
            assert radius.text() == "7.65"
        out = tmp_path / "model.json"
        assert page.save_model_dialog(str(out))
        record = json.loads(out.read_text(encoding="utf-8"))
        model = model_from_dict(record)
        assert model.get((0, "R")).value == 7.65
        if second_edit:
            spread = model.get((0, "sigma_R"))
            assert spread.value == 0.0 and not spread.free
        assert record["record_type"] == "model_preset" and record["displayed_model_state"] == "unfitted"
        assert not record.get("fit") and not record.get("errors")
    finally:
        QApplication.setActiveWindow(page)
        page.dispose()


def test_save_cannot_silently_use_a_previous_value_under_an_incomplete_edit(tmp_path):
    page = _manual(tmp_path)
    try:
        field = page.model_editor.row(TAIL).value
        field.selectAll()
        QTest.keyClicks(field, "1e-")
        for method, name in [(page.save_model_dialog, "model.json"), (page.export_plot_dialog, "plot.png"),
                             (page.export_data_dialog, "curve.csv")]:
            assert method(str(tmp_path / name)) is None
            assert not (tmp_path / name).exists()
            assert "Check the number" in page.status_label.text()
    finally:
        page.dispose()


@pytest.mark.parametrize("text", ["7.65", "1e-"])
def test_structure_toggle_cannot_drop_a_pending_radius_after_a_modal(text):
    from PyQt5.QtWidgets import QCheckBox

    page = _page()
    try:
        page.show_step("model")
        QApplication.processEvents()
        QApplication.setActiveWindow(None)
        radius = page.model_editor.row((0, "R")).value
        radius.selectAll()
        QTest.keyClicks(radius, text)
        factor = page.model_editor.findChild(QCheckBox, "fitStructure_0")
        before = factor.isChecked()
        factor.click()
        if text == "7.65":
            assert page.session.model.get((0, "R")).value == 7.65
            assert page.session.model.components[0].structure != before
        else:
            assert page.session.model.components[0].structure == factor.isChecked() == before
            assert not page.commit_fit_inputs()
            assert radius.text() == text
    finally:
        QApplication.setActiveWindow(page)
        page.dispose()

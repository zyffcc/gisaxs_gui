"""Follow the incidence-angle prompt on the public GISAXS example."""

import gc
from pathlib import Path

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest

from src.gimap.app.presentation.i18n import apply_language
from src.gimap.features.assistant.presentation import GuidedAnalysis
from tests.test_analyze_workspace import _context, _done, _page


@pytest.mark.parametrize(("language", "hint"), [("en", "αi field above the image"), ("zh", "图像上方的 αi 框")])
def test_the_zero_angle_message_points_to_the_editable_field(language, hint, tmp_path):
    frame = Path(__file__).parent / "data/external/gisaxs_galaxi/galaxi_data.tif"
    page = _page(_context())
    try:
        apply_language(language, [page])
        page.show()
        page.add_paths([str(frame)])
        _done(page)
        assert hint in page.status_text()
        guided = GuidedAnalysis(page.automation, parent=page)
        guided._shown_path = str(frame)
        page.incidencePending.connect(guided.set_angle_pending)
        # Exercise the spin box after Qt has been left to own its internal editor.
        gc.collect()
        editor = page.incidence_spin.lineEdit()
        QTest.mouseClick(editor, Qt.LeftButton)
        page.incidence_spin.selectAll()
        QTest.keyClicks(page.incidence_spin, "0.463")
        missing = "缺少 αi · 按 0° 计算" if language == "zh" else "αi missing · 0° used"
        # said beside the αi field and in the Geometry step until αi is given (no question box)
        assert not page.incidence_note_label.isHidden() and page.incidence_note_label.text() == missing
        assert missing in page.step_rail.detail("geometry") and page.step_rail.state("geometry") == "warn"
        warning = "尚未生效" if language == "zh" else "not applied"
        assert warning in guided.input_summary.text()
        assert page.view_model.state.analysis.geometry.incidence_deg == 0
        saves = []
        page.keep_export_folder(tmp_path)  # (not next to the public frame in the repository)
        page._send_to_fitting = lambda *_: saves.append("fit")
        page.view_model.write_fit_input = lambda *_: saves.append("written")
        page.export_current()
        page.send_to_fitting()
        assert not saves and warning in page.status_text()
        QTest.keyClick(editor, Qt.Key_Return)
        assert warning not in guided.input_summary.text()
        _done(page)
        assert page.view_model.state.analysis.geometry.incidence_deg == pytest.approx(0.463)
        assert hint not in page.status_text()
        assert page.incidence_note_label.isHidden() and missing not in page.step_rail.detail("geometry")
        page.export_current()
        assert not saves and list(tmp_path.glob("*_analysis.json"))
        page.incidence_spin.selectAll()
        QTest.keyClicks(editor, "0.457")
        assert warning in guided.input_summary.text()
        page.commit_pending_incidence()
        _done(page)
        assert warning not in guided.input_summary.text()
        assert page.view_model.state.analysis.geometry.incidence_deg == pytest.approx(0.457)
    finally:
        page.dispose()
        page.close()
        apply_language("en")


@pytest.mark.parametrize("locale", ["en_US", "de_DE"])
def test_angle_draft_survives_focus_loss_and_never_runs_the_old_value(locale, tmp_path):
    from PyQt5.QtCore import QLocale
    from PyQt5.QtWidgets import QApplication

    page = _page(_context())
    try:
        page.show()
        page.add_paths([str(Path(__file__).parent / "data/external/gisaxs_galaxi/galaxi_data.tif")])
        _done(page)
        guided = GuidedAnalysis(page.automation, parent=page)
        guided._shown_path = str(page.view_model.state.analysis.path)
        page.incidencePending.connect(guided.set_angle_pending)
        guided.preparingRun.connect(page.commit_pending_incidence)
        runs = []
        guided._launch = lambda *_: runs.append(page.view_model.state.incidence_deg)
        spin = page.incidence_spin
        spin.setLocale(QLocale(locale))
        spin.setValue(.075)
        _done(page)
        page.activateWindow()
        QApplication.processEvents()
        editor = spin.lineEdit()
        QTest.mouseDClick(editor, Qt.LeftButton)
        assert editor.selectedText() == spin.cleanText()
        QTest.keyClicks(spin, "0,46,3")
        assert guided._angle_pending == "invalid"
        QTest.keyClick(spin, Qt.Key_Escape)
        assert not guided._angle_pending and spin.value() == .075 and spin.hasAcceptableInput()
        for text in ("-", "0,", "1.", "0.0045", "1.5e-2", "1,23.4", "11", "1,,2"):
            spin.setFocus()
            spin.selectAll()
            QTest.keyClicks(spin, text)
            assert not spin.hasAcceptableInput(), spin.text()
            old_ticket = page._analysis_ticket
            QTest.keyClick(spin, Qt.Key_F5)
            assert page._analysis_ticket is old_ticket
            QTest.keyClick(spin, Qt.Key_Return)
            page.mode_combo.setFocus()
            QApplication.processEvents()
            gc.collect()
            guided.run()
            assert not runs and guided._angle_pending == "invalid", (text, spin.text())
            assert page.export_curves(tmp_path / "output") is None
            assert not (tmp_path / "output").exists()
            assert page.view_model.state.incidence_deg == .075
        spin.setFocus()
        spin.selectAll()
        QTest.keyClick(spin, Qt.Key_Backspace)
        assert spin.hasAcceptableInput(), spin.text()  # a deleted value: no angle given, as Back to Profile αi
        QTest.keyClick(spin, Qt.Key_Return)
        _done(page)
        assert page.view_model.state.incidence_deg is None and not guided._angle_pending
        page.reset_incidence()
        _done(page)
        assert not guided._angle_pending and spin.hasAcceptableInput()
        for text, value in (("0,463", .463), ("1.5", 1.5), ("0,075", .075)):
            spin.setFocus()
            spin.selectAll()
            QTest.keyClicks(spin, text)
            assert spin.hasAcceptableInput(), spin.text()
            guided.run()
            _done(page)
            assert runs.pop() == value
            assert not guided._angle_pending
            assert page.view_model.state.analysis.geometry.incidence_deg == value
    finally:
        page.dispose()
        page.close()


def test_first_click_replaces_the_angle_but_a_second_click_moves_the_caret():
    from PyQt5.QtCore import QPoint
    from PyQt5.QtWidgets import QApplication

    page = _page(_context())
    try:
        page.show()
        page.activateWindow()
        page.add_paths([str(Path(__file__).parent / "data/external/gisaxs_galaxi/galaxi_data.tif")])
        _done(page)
        spin = page.incidence_spin
        editor = spin.lineEdit()
        for value in (0., .075):
            spin.setValue(value)
            _done(page)
            page.mode_combo.setFocus()
            QApplication.processEvents()
            pos = QPoint(editor.width() // 2, editor.height() // 2)
            QTest.mouseClick(editor, Qt.LeftButton, pos=pos)
            assert editor.selectedText() == spin.cleanText()
            QTest.mouseClick(editor, Qt.LeftButton, pos=pos)
            assert not editor.hasSelectedText()
            page.mode_combo.setFocus()
            QTest.mouseClick(editor, Qt.LeftButton, pos=pos)
            QTest.keyClicks(spin, "0.463")
            QTest.keyClick(spin, Qt.Key_Return)
            _done(page)
            assert spin.value() == pytest.approx(.463)
            assert page.view_model.state.analysis.geometry.incidence_deg == pytest.approx(.463)
    finally:
        page.dispose()
        page.close()

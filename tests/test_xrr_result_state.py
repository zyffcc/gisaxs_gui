"""XRR settings, displayed points and export must describe the same extraction."""

from dataclasses import replace

from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtTest import QTest

from tests.test_xrr_series_record import _dispose
from tests.test_xrr_presentation import FakeViewModel, SlowViewModel, XrrExtractionResult, XrrSeriesDialog, _point, _settle


def test_changes_clear_old_points_but_display_options_do_not(qt_application):
    vm = FakeViewModel()
    dialog = XrrSeriesDialog(view_model=vm, app_context=object())
    try:
        for change in (
            lambda: dialog.energy_spin.setValue(11.25),
            lambda: dialog.center_x_spin.setValue(47.65),
            lambda: dialog.rot2_spin.setValue(0.1),
            lambda: dialog.direction_combo.setCurrentIndex(1),
            lambda: dialog.theta_step_spin.setValue(0.025),
            lambda: dialog.radius_spin.setValue(0),
            lambda: dialog.aggregation_combo.setCurrentIndex(1),
            lambda: dialog.source_picker.set_path("synthetic.nxs"),
        ):
            vm.state.result = XrrExtractionResult((_point(1),))
            dialog._last_roi_center = (47.65, 84.35)
            dialog._on_extraction_finished(vm.state.result)
            dialog.log_y_check.toggle()
            assert dialog.export_button.isEnabled() and dialog.results_table.rowCount() == 1
            change()
            assert not dialog.export_button.isEnabled()
            assert vm.state.result is None and not dialog.results_table.rowCount()
            assert dialog._last_roi_center is None
            assert not dialog.plotter.curve_axis.lines
            assert dialog.job_status.message_label.text()
    finally:
        _dispose(dialog)


def test_full_qz_and_double_click_replace_at_small_size(qt_application):
    dialog = XrrSeriesDialog(view_model=FakeViewModel(), app_context=object())
    try:
        dialog.resize(960, 600)
        dialog.show()
        dialog.preview_tabs.setCurrentIndex(1)
        dialog._render_result(XrrExtractionResult((replace(_point(1), qz_inv_angstrom=0.0021227661),)))
        qt_application.processEvents()
        table = dialog.results_table
        assert table.columnWidth(2) >= table.fontMetrics().horizontalAdvance(table.item(0, 2).text())
        spin = dialog.center_x_spin
        spin.setValue(48)
        editor = spin.lineEdit()
        QTest.mouseDClick(editor, Qt.LeftButton, pos=QPoint(6, editor.height() // 2))
        assert editor.selectedText() == editor.text()
        QTest.keyClicks(spin, "47.65")
        QTest.keyClick(spin, Qt.Key_Tab)
        assert spin.value() == 47.65
    finally:
        _dispose(dialog)


def test_export_waits_for_extraction_and_keeps_stopped_points(qt_application, tmp_path):
    vm = SlowViewModel()
    dialog = XrrSeriesDialog(view_model=vm, app_context=object())
    try:
        dialog.source_picker.set_path(str(tmp_path))
        dialog._run_extraction()
        assert not dialog.controls.isEnabled() and not dialog.radius_spin.isEnabled()
        vm.state.result = XrrExtractionResult((_point(1),))
        dialog._render_result(vm.state.result)
        assert not dialog.export_button.isEnabled() and dialog.results_table.rowCount() == 1
        dialog._cancel_extraction()
        assert vm.cancelled.is_set()
        vm.release.set()
        for _ in range(50):
            _settle(qt_application, .02)
            if dialog._extract_thread is None:
                break
        assert dialog.controls.isEnabled() and dialog.radius_spin.isEnabled()
        assert dialog.export_button.isEnabled()
        dialog.theta_start_spin.setValue(.5)
        assert not dialog.export_button.isEnabled()
    finally:
        vm.release.set()
        _dispose(dialog)

def test_log_plot_breaks_at_nonpositive_values_and_keeps_real_data(qt_application):
    import numpy as np

    vm = FakeViewModel()
    dialog = XrrSeriesDialog(view_model=vm, app_context=object())
    try:
        values = (120., 0., -12.75, 2.25, None)
        vm.state.result = XrrExtractionResult(tuple(replace(_point(i), intensity=v)
                                                    for i, v in enumerate(values)))
        dialog._redraw_curve()
        axis = dialog.plotter.curve_axis
        assert axis.get_yscale() == "log"
        np.testing.assert_equal(axis.lines[0].get_ydata(), [120., np.nan, np.nan, 2.25, np.nan])
        assert axis.lines[0].get_marker() == "o"
        assert not dialog.log_note.isHidden() and "2" in dialog.log_note.text()
        assert dialog.results_table.item(2, 3).text() == "-12.75"
        dialog.log_y_check.setChecked(False)
        assert dialog.log_note.isHidden()
        assert axis.get_yscale() == "linear"
        np.testing.assert_equal(axis.lines[0].get_ydata(), [120., 0., -12.75, 2.25, np.nan])
    finally:
        _dispose(dialog)


def test_no_positive_points_explains_empty_log_plot_and_can_switch_back(qt_application):
    vm = FakeViewModel()
    dialog = XrrSeriesDialog(view_model=vm, app_context=object())
    try:
        vm.state.result = XrrExtractionResult(tuple(replace(_point(i), intensity=v)
                                                    for i, v in enumerate((0., -2., None))))
        dialog._redraw_curve()
        panel = dialog.curve_panel
        assert panel.plot_stack.currentWidget() is panel.empty_state
        assert "No positive" in panel.empty_state.title_label.text()
        assert "Log intensity" in panel.empty_state.message_label.text()
        assert dialog.export_button.isEnabled() and dialog.results_table.rowCount() == 3
        dialog.log_y_check.setChecked(False)
        assert panel.plot_stack.currentWidget() is dialog.plotter.curve_canvas
        assert dialog.plotter.curve_axis.get_yscale() == "linear"
        dialog.log_y_check.setChecked(True)
        dialog._invalidate_points()
        assert panel.empty_state.title_label.text() == "No XRR points"
        assert dialog.log_note.isHidden()
    finally:
        _dispose(dialog)


def test_analyze_handoff_previews_supported_series_only_in_an_empty_window(qt_application, tmp_path, monkeypatch):
    from src.gimap.app.menus import ApplicationMenus
    from types import SimpleNamespace

    vm = FakeViewModel()
    dialog = XrrSeriesDialog(view_model=vm, app_context=object())
    inspections = []
    monkeypatch.setattr(dialog, "_inspect_series", lambda: inspections.append(dialog.source_picker.path()))
    monkeypatch.setattr("src.gimap.app.menus._xrr_series_dialog", lambda parent: dialog)
    menus = object.__new__(ApplicationMenus)
    menus.tools = SimpleNamespace(show=lambda key, factory: factory(None))
    try:
        path = tmp_path / "synthetic.NXS"
        path.touch()
        menus.current_detector_file = lambda: str(path)
        for unsupported in ("missing.nxs", "unrelated.tif"):
            if unsupported.endswith("tif"):
                (tmp_path / unsupported).touch()
            dialog.offer_analyze_series(str(tmp_path / unsupported))
        assert not inspections
        monkeypatch.setattr(dialog, "_busy", lambda: True)
        menus.open_xrr_extractor()
        assert not inspections
        monkeypatch.setattr(dialog, "_busy", lambda: False)
        menus.open_xrr_extractor()
        assert inspections == [str(path)] and not dialog.export_button.isEnabled()
        other = tmp_path / "later.cbf"
        other.touch()
        vm.state.result = XrrExtractionResult((_point(1),))
        dialog._redraw_curve()
        dialog.offer_analyze_series(str(other))
        assert inspections == [str(path)] and dialog.source_picker.path() == str(path)
        assert dialog.export_button.isEnabled()
    finally:
        _dispose(dialog)

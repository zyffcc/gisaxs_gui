"""The same scan name can occur in two saved results, including two folders named 'out'."""
import hashlib

import pytest
from PyQt5.QtCore import QPoint
from PyQt5.QtWidgets import QStackedWidget, QVBoxLayout, QWidget

from src.gimap.app.presentation.i18n import apply_language, current_language
from src.gimap.app.presentation.page_scroll import scroll_pages
from tests.sputter_client_fixtures import write_at_time, write_result
from tests.test_sputter_main_screen import _close, _page, _settle


@pytest.mark.parametrize("language", ["en", "zh"])
def test_open_two_results_without_scrolling_sideways(tmp_path, language):
    before = current_language()
    apply_language(language)
    host = QWidget()
    host.resize(840, 612)
    stack = QStackedWidget(host)
    QVBoxLayout(host).addWidget(stack)
    host.layout().setContentsMargins(0, 0, 0, 0)
    page = _page(tmp_path)
    stack.addWidget(page)
    scroll = scroll_pages(stack)
    try:
        host.show()
        for parent, time in (("one", 3.), ("two", 5.)):
            folder = write_result(tmp_path / parent / "out", scan="one_long_internal_scan_code")
            write_at_time(folder, time, 8)
            assert page.open_client_result(folder)
            page.select_window(next(i for i, win in enumerate(page.client_result.windows) if win.time_s == time))
            _settle(seconds=.22)
            viewport = scroll.viewport()
            assert scroll.horizontalScrollBar().maximum() == 0
            for widget in (page.analyze_button, page.export_button, page.at_time_button, page.entry_control,
                           page.window_report_note, page.deviation_value, page.image_switch, page.analyze_status):
                assert widget.isVisible()
                assert widget.mapTo(viewport, widget.rect().bottomRight()).x() < viewport.width()
                assert widget.width() >= widget.minimumSizeHint().width()
            digest = hashlib.sha256((folder / "main/at_time.json").read_bytes()).hexdigest()
            assert page.client_result.source_sha256 == digest
            assert digest[:10] in page.result_source.text() and "out" in page.result_source.text()
            assert str(folder) in page.result_source.toolTip()
            page.image_switch.button(0).click()
            _settle(seconds=.15)
            assert page.patterns.canvas.height() >= 220
            assert (page.line_hint.mapTo(page, QPoint()).y() + page.line_hint.height()
                    <= page.entry_control.mapTo(page, QPoint()).y())
            page.image_switch.button(1).click()
            _settle(seconds=.15)
            assert page.real_space.canvas.height() <= page.pattern_host.height()
            assert (page.pattern_host.mapTo(page, QPoint()).y() + page.pattern_host.height()
                    <= page.entry_control.mapTo(page, QPoint()).y())
            note = page.window_report_note
            assert note.height() >= note.heightForWidth(note.width())
            host.resize(1260, 900)
            _settle(seconds=.12)
            assert note.height() >= note.heightForWidth(note.width())
            host.resize(840, 612)
            _settle(seconds=.12)
            assert scroll.horizontalScrollBar().maximum() == 0
    finally:
        _close(page)
        host.close()
        apply_language(before)

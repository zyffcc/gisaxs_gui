"""The frames of a part of the run handed on from the Series map: the frames in view built with every frame or
batch-exported, a map of a part of the list with All frames, and Batch Export… of the Series tab taking the frames of
its options. Frames are synthetic."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from PyQt5.QtWidgets import QDialog

from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog
from src.gimap.features.analyze.presentation.bindings import series_range
from tests.test_series_monitor import FRAMES, _build, _page


@pytest.fixture
def page(tmp_path: Path):
    page = _page(tmp_path)
    yield page
    page.dispose()
    time.sleep(0.05)


def _zoom(page, low: float, high: float) -> None:
    from tests.test_analyze_workspace import _app

    page.series_map_view.view_box.setYRange(low, high, padding=0)
    _app().processEvents()
    page._series_show_range()  # (what the timer does once the zoom rests)


def test_the_frames_in_view_are_built_with_every_frame_and_all_frames_come_back(page) -> None:
    from tests.test_series_map import _wait

    _build(page)
    label = page.series_range_label
    assert label.isHidden()  # (the whole map in view, every frame)
    page.series_step_spin.setValue(2)  # (Keep 1 in 2: the link builds every frame all the same)
    _zoom(page, 2.0, 5.0)
    assert not label.isHidden()
    assert label.text() == ('Frames 3–5 in view: <a href="build">build them with every frame</a> · '
                            '<a href="batch">Batch Export them…</a>')
    page._series_range_link("build")
    _wait(page, lambda: page._series_map is not None and page._series_map.rows == 3 and not page.batch_running())
    page._series_show_range()
    assert page._series_map.numbers == (3, 4, 5)
    assert (page.series_first_spin.value(), page.series_last_spin.value()) == (3, 5)
    assert page.series_step_spin.value() == 1
    assert label.text() == 'Frames 3–5 of the list only. <a href="all">All frames</a>'
    page._series_range_link("all")
    _wait(page, lambda: page._series_map is not None and page._series_map.rows == FRAMES and not page.batch_running())
    page._series_show_range()
    assert (page.series_first_spin.value(), page.series_last_spin.value()) == (1, 0) and label.isHidden()


def test_batch_export_takes_the_frames_in_view_or_those_of_the_series_options(page, monkeypatch) -> None:
    opened = []
    monkeypatch.setattr(BatchExportDialog, "exec_", lambda dialog: opened.append(
        (dialog.frames_label.text(), len(page.view_model.batch_requests()))) or QDialog.Rejected)
    _build(page)
    _zoom(page, 4.0, 7.0)
    page._series_range_link("batch")
    assert opened == [("Frames 5–7 of the list (3 frames)", 3)]
    assert len(page.view_model.batch_requests()) == FRAMES  # (the range ends with the dialog)
    # Batch Export… of the Series tab: every frame, or those of Options ▸ Frames.
    page.series_batch_button.setEnabled(True)
    page.series_batch_button.click()
    assert opened[-1] == (f"{FRAMES} frames from {FRAMES} files", FRAMES)
    page._series_set_range(2, 0)
    page.series_batch_button.click()
    assert opened[-1] == (f"Frames 2–{FRAMES} of the list ({FRAMES - 1} frames)", FRAMES - 1)


def test_the_range_texts_have_chinese() -> None:
    from src.gimap.app.presentation.i18n.zh_series_map import SERIES_MAP_ZH
    from src.gimap.features.analyze.presentation.bindings import batch_export

    for text in (series_range.RANGE_VIEW, series_range.RANGE_SET, series_range.RANGE_SET_FROM, batch_export.BATCH_RANGE,
                 batch_export.BATCH_RANGE_FRAMES):
        assert text in SERIES_MAP_ZH, text

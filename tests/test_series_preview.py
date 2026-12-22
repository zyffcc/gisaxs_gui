"""A long run previewed first in the Series tab: Build Map keeps 1 in n rows, says so above the map, in the stages and
in the exports, and builds every frame on request; a monitor of the log matched to the preview is matched again to
every frame. The thresholds are lowered for the synthetic frames."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.application.series_map import series_header
from src.gimap.features.analyze.presentation.bindings import series_preview
from src.gimap.features.analyze.presentation.bindings.series_preview import preview_every
from tests.test_series_monitor import CURRENT, FRAMES, _areas, _build, _choose, _fio, _page


def test_a_long_run_is_previewed_unless_its_step_is_chosen_or_it_is_watched() -> None:
    assert (series_preview.PREVIEW_ABOVE, series_preview.PREVIEW_ROWS) == (300, 200)
    assert preview_every(2000, 1, watched=False, every_frame=False) == 10
    assert preview_every(301, 1, watched=False, every_frame=False) == 2
    assert preview_every(300, 1, watched=False, every_frame=False) == 1
    assert preview_every(2000, 3, watched=False, every_frame=False) == 1  # (a Keep 1 in 3 chosen stays)
    assert preview_every(2000, 1, watched=True, every_frame=False) == 1
    assert preview_every(2000, 1, watched=False, every_frame=True) == 1


@pytest.fixture
def page(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(series_preview, "PREVIEW_ABOVE", 6)
    monkeypatch.setattr(series_preview, "PREVIEW_ROWS", 4)  # (8 frames: 1 in 2, 4 rows)
    page = _page(tmp_path)
    yield page
    page.dispose()
    time.sleep(0.05)


def test_build_map_previews_a_long_run_and_builds_every_frame_on_request(page, tmp_path: Path) -> None:
    from src.gimap.app.presentation.i18n import apply_language

    page._series_show_info()
    assert page.series_sampling_note.text() == ("Build Map first previews this long run: 1 in 2 frames (4 of 8); "
                                                 "then Build with every frame, above the map, takes them all.")
    _build(page, rows=4)
    series = page._series_map
    assert series.numbers == (1, 3, 5, 7) and page.series_step_spin.value() == 1
    label = page.series_preview_label
    assert not label.isHidden()
    assert label.text() == 'Preview of a long run: 1 in 2 frames (4 of 8). <a href="all">Build with every frame</a>'
    assert series.built_with["preview"] == {"every": 2, "rows": 4, "of": 8, "first": 1, "last": 0}
    header = series_header(series)
    assert "preview: 1 in 2 frames of a long run kept (4 of 8), not every one" in header
    assert page._series_preview_stages().startswith("Found on 1 in 2 frames: a brief state may show as an odd frame")
    written = page.export_series_csv(tmp_path / "map.csv")
    assert written is not None and page.status_text() == "Saved map.csv (a preview: 1 in 2 frames)"
    apply_language("zh")
    try:
        page._series_show_preview()
        assert label.text().startswith("长序列的预览：每 2 帧取 1 帧（8 帧中的 4 帧）。")
    finally:
        apply_language("en")
    # Build with every frame: all eight rows; no preview any more, nor at the next Build Map of the same list.
    page._series_preview_link("all")
    _build_done(page, 8)
    assert page._series_map.numbers == tuple(range(1, FRAMES + 1)) and label.isHidden()
    assert page._series_map.built_with.get("preview") is None
    _build(page, rows=FRAMES)
    assert page._series_map.rows == FRAMES
    # A longer list is previewed again.
    page._series_list_grew()
    assert page._series_every_frame is False


def _build_done(page, rows: int) -> None:
    from tests.test_analyze_workspace import _app
    from tests.test_series_map import _wait

    _wait(page, lambda: page._series_map is not None and page._series_map.rows == rows and not page.batch_running())
    _app().processEvents()


def test_a_monitor_matched_to_a_preview_is_matched_again_to_every_frame(page, tmp_path: Path) -> None:
    from tests.test_series_map import _wait

    _build(page, rows=4)
    assert page.load_series_log(_fio(tmp_path / "scan_00012.fio"))
    _choose(page, "petra_beamcurrent")
    _wait(page, lambda: page._series_map is not None and page._series_map.rows == 4 and not page.batch_running())
    assert "Matched to the frames of the preview" in page.series_monitor_label.text()
    # Every frame: built undivided, the monitor matched to all eight and the map built again, flat.
    page._series_preview_link("all")
    _wait(page, lambda: (page._series_map is not None and page._series_map.rows == FRAMES and not page.batch_running()
                         and page._series_monitor_table() is not None
                         and page._series_monitor_table().matched == FRAMES), 120)
    _wait(page, lambda: not page.batch_running() and page._series_monitor_pending is None)
    after = _areas(page)
    assert after.max() / after.min() < 1.01
    assert page.series_monitor_label.text().startswith(
        f"Every frame divided by petra_beamcurrent over its median {np.median(CURRENT):.6g}: 8 of 8 frames")
    assert "preview" not in page.series_monitor_label.text()


def test_a_held_monitor_is_not_built_again_after_stop(page, tmp_path: Path) -> None:
    from tests.test_analyze_workspace import _app

    _build(page, rows=4)
    page._series_monitor_pending = "petra_beamcurrent"  # (held for frames that were being built)
    page._batch_stopping = True  # (Stop before every frame was reduced)
    try:
        page._series_preview_finished()
        _app().processEvents()
        assert page._series_monitor_pending is None and not page.batch_running()
        assert page.status_text() == ("Stopped: the map is not divided by petra_beamcurrent. Choose it again under "
                                      "Monitor once the frames are built.")
    finally:
        page._batch_stopping = False
    # Clear, or another log, forgets a held monitor.
    page._series_monitor_pending = "petra_beamcurrent"
    page._series_log_replaced()
    assert page._series_monitor_pending is None


def test_the_preview_texts_have_chinese() -> None:
    from src.gimap.app.presentation.i18n.zh_series_map import SERIES_MAP_ZH

    for text in (series_preview.PREVIEW_LINE, series_preview.PREVIEW_LINE_SUMS, series_preview.PREVIEW_NEXT,
                 series_preview.PREVIEW_NEXT_SUMS, series_preview.PREVIEW_STAGES, series_preview.PREVIEW_STAGES_SHORT,
                 series_preview.PREVIEW_MONITOR, series_preview.PREVIEW_MONITOR_AGAIN,
                 series_preview.PREVIEW_MONITOR_HELD, series_preview.PREVIEW_MONITOR_STOPPED,
                 series_preview.PREVIEW_SAVED):
        assert text in SERIES_MAP_ZH, text

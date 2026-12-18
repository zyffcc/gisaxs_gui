"""A beamline scan file (.fio, .spec) is the run's log, never a frame: opened or dropped with the frames or alone, it
becomes the log of the Series tab; one beside the frames is offered there; Normalisation ▸ Monitor M leads to the
monitor of the log. Frames and logs are synthetic."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.gimap.features.analyze.application.series_quantity import scan_file_beside
from tests.test_series_monitor import FRAMES, _fio, _page


def test_the_scan_file_beside_the_frames_is_the_only_one_or_the_one_named_as_they_are(tmp_path: Path) -> None:
    frames = [tmp_path / f"film_{row:03d}.edf" for row in range(3)]
    for frame in frames:
        frame.write_bytes(b"")
    assert scan_file_beside(frames) is None
    (tmp_path / "scan_00031.fio").write_text("", encoding="utf-8")
    assert scan_file_beside(frames) == tmp_path / "scan_00031.fio"
    (tmp_path / "align_00030.fio").write_text("", encoding="utf-8")
    assert scan_file_beside(frames) is None  # (two, neither named as the frames: none is guessed)
    (tmp_path / "film.spec").write_text("", encoding="utf-8")
    assert scan_file_beside(frames) == tmp_path / "film.spec"
    other = tmp_path / "other"
    other.mkdir()
    assert scan_file_beside([*frames, other / "film_009.edf"]) is None  # (frames of two folders)


@pytest.fixture
def page(tmp_path: Path):
    page = _page(tmp_path)
    yield page
    page.dispose()
    time.sleep(0.05)


def _toasts(page) -> list[str]:
    from src.gimap.app.presentation.components.toast import visible_toasts

    return [toast.text() for toast in visible_toasts(page.window())]


def test_a_scan_file_opened_is_the_runs_log_and_not_a_frame(page, tmp_path: Path, monkeypatch) -> None:
    asked = []
    monkeypatch.setattr(type(page), "ask_replace_or_add", lambda self, paths: asked.append(paths) or None)
    log = _fio(tmp_path / "scan_00031.fio")
    assert page.import_paths([str(log)]) is False  # (no frame to list: no question)
    assert not asked and len(page.view_model.state.files) == FRAMES
    assert page._series_log is not None and page._series_log_path == log
    assert any(text.startswith("scan_00031.fio is the run's log") for text in _toasts(page))
    # Two at once: none is taken, and they are said not to be frames.
    page.clear_series_log()
    second = _fio(tmp_path / "scan_00032.fio")
    page.import_paths([str(log), str(second)])
    assert page._series_log is None and not asked
    assert any(text.startswith("2 scan files were opened: they are not frames.") for text in _toasts(page))


def test_a_scan_file_beside_the_frames_is_offered_and_taken(page, tmp_path: Path) -> None:
    page._series_beside_kept = (None, None)  # (the folder was looked into before the file was written)
    _fio(tmp_path / "scan_00031.fio")
    page._series_say_log()
    assert page.series_log_label.text() == ('No log file. scan_00031.fio lies beside the frames: <a href="use">use it '
                                            "as the run's log</a>")
    page.series_log_label.linkActivated.emit("use")
    assert page._series_log_path == tmp_path / "scan_00031.fio"


def test_the_monitor_of_the_normalisation_leads_to_the_log_of_the_run(page, tmp_path: Path) -> None:
    from tests.test_analyze_workspace import _app

    page._series_beside_kept = (None, None)
    _fio(tmp_path / "scan_00031.fio")
    page._fill_monitors({})
    combo = page.monitor_combo
    index = combo.findData("log-choose")
    assert index == combo.count() - 1 and combo.itemText(index) == "From the run's log (Series)…"
    combo.setCurrentIndex(index)
    combo.activated.emit(index)
    _app().processEvents()
    assert combo.currentData() == "off"  # (the item leads away: nothing is divided until a column is chosen)
    assert page.view_model.state.corrections.normalisation.monitor == "off"
    assert page._series_log_path == tmp_path / "scan_00031.fio"
    assert page.series_options.toggle_button.isChecked()
    assert any(text.startswith("Choose the monitor under Divide frames by") for text in _toasts(page))

"""The peak window of a Series map that holds the peak in some frames only: the frames where it holds none are named
(a peak that moved through the window, or one not there yet); not when it holds the peak in every frame, nor when it
holds none at all. A window chosen by hand stays when the map is built again. Maps are synthetic."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.domain.series_map import SeriesMap, rows_without_peak, track_peak

X = np.linspace(-0.05, 0.05, 201)


def _map(centres, heights=None, seed=0) -> SeriesMap:
    """Rows of a sloping background plus a Gaussian peak at ``centres[row]`` (NaN: none), with counting noise."""
    rng = np.random.default_rng(seed)
    heights = [400.0] * len(centres) if heights is None else heights
    rows = []
    for centre, height in zip(centres, heights):
        level = 200.0 + 3000.0 * np.abs(X)
        if np.isfinite(centre):
            level = level + height * np.exp(-0.5 * ((X - centre) / 0.0015) ** 2)
        rows.append(rng.poisson(level).astype(float))
    return SeriesMap(X, np.vstack(rows), tuple(f"f{n}" for n in range(len(centres))), "qy (Å⁻¹)", "horizontal")


def test_a_peak_that_moves_into_the_window_names_the_frames_before() -> None:
    centres = [0.012 + 0.0002 * row + (0.008 if row >= 25 else 0.0) for row in range(40)]  # jumps at row 25
    series = _map(centres)
    track = track_peak(series, 0.02, 0.03)
    missed = rows_without_peak(series, track)
    assert missed == tuple(range(25))
    # The same window over the whole path: no frame is named.
    assert rows_without_peak(series, track_peak(series, 0.008, 0.03)) == ()


def test_a_peak_in_every_frame_or_in_none_names_no_frame() -> None:
    series = _map([0.02] * 30)
    assert rows_without_peak(series, track_peak(series, 0.015, 0.025)) == ()
    flat = _map([np.nan] * 30)
    assert rows_without_peak(flat, track_peak(flat, 0.015, 0.025)) == ()  # (nothing to compare with)


def test_a_peak_that_grows_from_nothing_names_the_frames_before_it_and_frames_without_beam_are_left_out() -> None:
    heights = [0.0 if row < 10 else 40.0 * (row - 9) for row in range(30)]
    series = _map([0.02] * 30, heights)
    missed = rows_without_peak(series, track_peak(series, 0.015, 0.025))
    assert missed and set(missed) <= set(range(12)) and set(range(10)) <= set(missed)
    assert not set(range(10)) & set(rows_without_peak(series, track_peak(series, 0.015, 0.025), skip=range(10)))


def test_a_window_chosen_by_hand_stays_when_the_map_is_drawn_again(tmp_path: Path) -> None:
    from tests.test_series_monitor import _build, _page

    page = _page(tmp_path)
    try:
        _build(page)
        x = page._series_map.x
        low, high = float(x[10]), float(x[30])
        page._series_pick_q(low, high)
        # As the first drawing of a map being built again does (no map on screen yet: nothing to keep but the choice).
        page._show_series_map(keep_view=False, keep_q=False)
        assert page._series_q == (low, high) and page._series_q_chosen
        # A window partly beyond the map is cut to it.
        page._series_pick_q(float(x[5]), float(x[-1]) + 1.0)
        page._show_series_map(keep_view=False, keep_q=False)
        assert page._series_q == (pytest.approx(float(x[5])), pytest.approx(float(np.nanmax(x))))
    finally:
        page.dispose()
        time.sleep(0.05)


def test_the_window_texts_have_chinese() -> None:
    from src.gimap.app.presentation.i18n.zh_series_map import SERIES_MAP_ZH
    from src.gimap.features.analyze.presentation.series_texts import PEAK_MISSED

    assert PEAK_MISSED in SERIES_MAP_ZH


def test_return_in_the_lower_edge_goes_on_to_the_upper_edge_and_swapped_edges_are_said(tmp_path: Path) -> None:
    """Typing the lower edge and pressing Return does not close the dialog with the upper edge of the window before
    (a trace of the wrong peak); edges in the wrong order are named, and OK waits for them."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QDialogButtonBox

    from src.gimap.features.analyze.presentation.bindings.series_pick import PeakWindowDialog
    from tests.test_series_monitor import _build, _page

    page = _page(tmp_path)
    try:
        _build(page)
        x = page._series_map.x
        dialog = PeakWindowDialog(page._series_map, (float(x[30]), float(x[50])), page)
        dialog.show()
        accepted = []
        dialog.accepted.connect(lambda: accepted.append(True))
        dialog.low_edit.setFocus()
        dialog.low_edit.selectAll()
        QTest.keyClicks(dialog.low_edit, repr(float(x[5])))
        QTest.keyClick(dialog.low_edit, Qt.Key_Return)
        assert not accepted and dialog.isVisible() and dialog.focusWidget() is dialog.high_edit
        QTest.keyClicks(dialog.high_edit, repr(float(x[2])))  # (selected: replaced) below the lower edge
        ok = dialog.buttons.button(QDialogButtonBox.Ok)
        assert not ok.isEnabled() and "must be above the lower edge" in dialog.feedback.text()
        assert dialog.feedback.property("gimapRole") == "warning"
        QTest.keyClick(dialog.high_edit, Qt.Key_Return)
        assert not accepted
        dialog.high_edit.setText(repr(float(x[20])))
        assert ok.isEnabled() and dialog.feedback.property("gimapRole") is None
        QTest.keyClick(dialog.high_edit, Qt.Key_Return)
        assert accepted and dialog.bounds == (float(x[5]), float(x[20]))
        dialog.deleteLater()
        from PyQt5.QtCore import QCoreApplication, QEvent

        from src.gimap.app.presentation.i18n import apply_language

        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        try:  # a language switch after the dialog is gone reaches no deleted field
            apply_language("zh")
        finally:
            apply_language("en")
    finally:
        page.dispose()
        time.sleep(0.05)


def test_return_in_a_field_of_the_fit_and_phases_windows_presses_no_button() -> None:
    """A dialog makes its first push button the default when it opens: Return in an edge of Fit Peaks in a Window
    would press Find Peaks (and replace the peaks), Return in a cell length of Phases would press Add from CIF…."""
    from PyQt5.QtWidgets import QDialog, QLineEdit, QPushButton, QVBoxLayout

    from src.gimap.app.presentation.components import return_enters_fields
    from tests.test_analyze_workspace import _app

    _app()
    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    field = QLineEdit(dialog)
    pressed = []
    for name in ("Find Peaks", "Clear"):
        button = QPushButton(name, dialog)
        button.clicked.connect(lambda _=False, name=name: pressed.append(name))
        layout.addWidget(button)
    layout.addWidget(field)
    return_enters_fields(dialog)
    dialog.show()
    field.setFocus()
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    QTest.keyClick(field, Qt.Key_Return)
    assert pressed == [] and not any(button.isDefault() for button in dialog.findChildren(QPushButton))
    dialog.close()
    dialog.deleteLater()


def test_the_peak_table_leaves_the_position_of_a_frame_without_a_peak_blank_and_gives_the_time(tmp_path: Path) -> None:
    """The trace leaves out the centroid of noise in frames whose window holds no peak; the exported table does the
    same (its area and height stay: near zero, they show when the peak comes), and it carries each frame's time."""
    from dataclasses import replace

    from src.gimap.features.analyze.application.series_map import NO_PEAK_NOTE, export_series_track
    from src.gimap.features.analyze.infrastructure.adapters.csv_export import CsvCurveWriter

    centres = [0.012 + 0.0002 * row + (0.008 if row >= 25 else 0.0) for row in range(40)]
    series = replace(_map(centres), times=np.arange(40) * 0.5, time_from="frame_period")
    track = track_peak(series, 0.02, 0.03)
    missed = rows_without_peak(series, track)
    lines = export_series_track(CsvCurveWriter(), series, track, tmp_path / "peaks.csv", no_peak=missed).read_text(
        encoding="utf-8").splitlines()
    assert f"# {NO_PEAK_NOTE}" in lines
    table = [line.split(",") for line in lines if not line.startswith("#")]
    assert table[0][:7] == ["frame", "time (s)", "file", "position", "fwhm", "area", "height"]
    assert table[1][:3] == ["1", "0", "f0"] and table[1][3:5] == ["", ""] and table[1][5] and table[1][6]
    assert table[30][1] == "14.5" and float(table[30][3]) == pytest.approx(centres[29], abs=0.001)

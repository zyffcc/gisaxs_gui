"""Frames pinned on the Series frame plot: their curves stay beside the frame picked, named by the frame axis, offset
on request, marked on the map in their colours, and written as one table of the measured values."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from tests.test_series_names import NAME_PREFIX, ROWS, _app, _build, page  # noqa: F401  (the fixture)


def _names(page) -> list[str]:  # noqa: F811
    return [str(name) for name, *_ in page.series_profile_plot._source]


def test_pinned_frames_stay_named_by_the_frame_axis_and_export_as_one_table(page, tmp_path: Path) -> None:  # noqa: F811
    _build(page)
    page._series_pick_row(1.5, by_hand=True)
    page.series_pin_button.click()
    assert page.series_pin_button.isChecked() and page.series_pinned_rows() == [1]
    page._series_pick_row(4.5, by_hand=True)
    assert not page.series_pin_button.isChecked() and page.series_shown_rows() == [1, 4]
    assert _names(page) == ["frame 2", "frame 5"]
    combo = page.series_axis_combo  # the frame axis chosen afterwards: the names follow it
    combo.setCurrentIndex(combo.findData(f"{NAME_PREFIX}Temperature (°C)"))
    page._series_axis_chosen()
    _app().processEvents()
    assert _names(page) == ["frame 2 · 50 °C", "frame 5 · 110 °C"]
    assert len(page._series_pin_items) == 1  # the pinned row on the map; the row picked has its band
    page._series_frame_export_texts()
    assert page.series_export_profile_data_action.text() == "Shown Curves as Table…"
    target = page.export_series_frame_table(tmp_path / "pinned.csv")
    lines = target.read_text(encoding="utf-8").splitlines()
    rows = [row for row in csv.reader(lines) if row and not row[0].startswith("#")]
    assert rows[0][1:] == ["intensity frame 2", "intensity frame 5"] and len(rows) - 1 == page._series_map.x.size
    series = page._series_map
    measured = [float(value) if value else np.nan for value in (row[2] for row in rows[1:])]
    np.testing.assert_allclose(measured, series.profile(4), rtol=1e-6, equal_nan=True)  # as measured, no offset
    assert sum(line.startswith("# frame") or "film_T" in line for line in lines if line.startswith("#")) >= 2
    assert target.with_suffix(".json").exists()


def test_offset_curves_are_shifted_listed_from_the_top_and_copied_as_measured(page) -> None:  # noqa: F811
    from PyQt5.QtWidgets import QApplication

    _build(page)
    page._series_pick_row(0.5, by_hand=True)
    page.series_pin_button.click()
    page._series_pick_row(2.5, by_hand=True)
    page.series_offset_action.setChecked(True)
    plot, series = page.series_profile_plot, page._series_map
    log = plot.log_check.isChecked()
    names = _names(page)  # the top curve (the later frame, shifted) first, as the stack reads
    assert names[1] == "frame 1" and names[0].startswith("frame 3 (")
    if log:
        assert names[0] == "frame 3 (× 10)"
        np.testing.assert_allclose(plot._source[0][2], 10.0 * series.profile(2), equal_nan=True)
    else:
        assert names[0].startswith("frame 3 (+ ")
    plot.copy_data()  # the measured values, not the shifted ones
    lines = QApplication.clipboard().text().splitlines()
    assert "×" not in lines[0] and "(+" not in lines[0]
    copied = [float(cells.split("\t")[3]) if cells.split("\t")[3] else np.nan for cells in lines[1:]]
    np.testing.assert_allclose(copied, series.profile(2), rtol=1e-6, equal_nan=True)
    plot.log_check.setChecked(not log)  # the other axis: the other way of shifting
    assert ("(× 10)" in _names(page)[0]) == (not log)
    page.series_offset_action.setChecked(False)
    assert _names(page) == ["frame 1", "frame 3"] and plot.copy_source is None


def test_pins_have_a_limit_and_pin_every_frame_only_a_short_map(page, monkeypatch) -> None:  # noqa: F811
    from src.gimap.features.analyze.presentation.bindings import series_pins

    _build(page)
    page._series_pin_menu()
    assert ROWS <= series_pins.MAX_PINS and page.series_pin_all_action.isEnabled()
    page.pin_every_series_frame()
    assert page.series_pinned_rows() == list(range(ROWS)) and len(_names(page)) == ROWS
    page.clear_series_pins()
    assert page.series_pinned_rows() == [] and len(_names(page)) == 1 and page._series_pin_items == []
    monkeypatch.setattr(series_pins, "MAX_PINS", 2)
    page._series_pin_menu()
    assert not page.series_pin_all_action.isEnabled() and "this map has 6" in page.series_pin_all_action.toolTip()
    said = []
    monkeypatch.setattr(page, "_status", lambda text, level="info": said.append((str(text), level)))
    for row in range(3):
        page._series_pick_row(row + 0.5, by_hand=True)
        page.series_pin_button.click()
    assert page.series_pinned_rows() == [0, 1] and said[-1] == ("Up to 2 frames can be pinned: unpin one first.", "warning")
    assert not page.series_pin_button.isChecked()


def test_the_pins_follow_their_frames_into_a_map_built_again_and_go_with_the_list(page) -> None:  # noqa: F811
    _build(page)
    page._series_pick_row(3.5, by_hand=True)
    page.series_pin_button.click()
    page._series_pick_row(0.5, by_hand=True)
    assert len(page._series_pin_items) == 1
    page.series_build_button.click()  # the same frames again
    _build(page)
    assert page.series_pinned_rows() == [3]
    page._series_pick_row(0.5, by_hand=True)
    page.series_offset_action.setChecked(True)
    assert page.series_profile_plot.copy_source is not None
    page.clear_files()
    assert page._series_pins == [] and page._series_pin_items == [] and page.series_profile_plot.copy_source is None


@pytest.mark.parametrize("log", [True, False])
def test_offsets_keep_neighbours_apart(log: bool) -> None:
    from src.gimap.features.analyze.presentation.bindings.series_pins import offset_curves

    curves = [np.array([1.0, 5.0, 2.0]), np.array([2.0, 9.0, np.nan]), np.array([0.5, 3.0, 1.0])]
    shifted = offset_curves(curves, log=log)
    assert [said == "" for _values, said in shifted] == [True, False, False]
    if log:
        assert [said for _values, said in offset_curves([curves[0]] * 5, log=True)][1:] == [
            " (× 10)", " (× 100)", " (× 10³)", " (× 10⁴)"]
    for (low, _), (high, _) in zip(shifted, shifted[1:]):
        assert np.nanmin(high) >= np.nanmin(low)

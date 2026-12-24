"""Every length of a GISAXS frame in nm (invented cuts): Fit Peaks in a Window gives 2π/q in nm in its table, its
saved table and a batch row, and the trend reads that column; a GIWAXS frame keeps d in Å."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests.test_peak_window_dialog import _fit, page  # noqa: F401  (the Analyze page fixture)

QY = np.linspace(-0.2, 0.2, 801)


def _cut(centre: float = 0.06, *, small_angle: bool = True):
    from src.gimap.features.analyze.application.peak_window import WindowCurve

    q = np.abs(QY)
    intensity = 2000 * np.exp(-q / 0.012) + 300 * np.exp(-0.5 * ((q - centre) / 0.006) ** 2) + 10
    return WindowCurve("horizontal", "Horizontal cut I(qy)", QY, intensity, np.sqrt(intensity), "film.tif",
                       lateral=True, small_angle=small_angle)


def _setup():
    from src.gimap.features.analyze.application.peak_window import WindowSetup

    return WindowSetup(window=(0.035, 0.1), seeds=(0.06,))


def test_a_gisaxs_window_fit_gives_two_pi_over_q_in_nm_in_its_tables() -> None:
    from src.gimap.features.analyze.application.peak_window import fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_batch import window_row
    from src.gimap.features.analyze.application.peak_window_table import table_columns, table_rows

    result = fit_peaks_in_window(_cut(), _setup())
    assert result.small_angle and result.rows
    columns = table_columns(result)
    assert "2pi/q (nm)" in columns and "d (A)" not in columns
    row = dict(zip(columns, table_rows(result)[0]))
    assert row["2pi/q (nm)"] == pytest.approx(2 * math.pi / 0.06 / 10, rel=0.02)  # 10.5 nm, not 105
    assert row["2pi/q err (nm)"] == pytest.approx(result.rows[0].d_err / 10)
    batch = window_row("a", _setup(), result, small_angle=True)
    assert batch["peak 1 2pi/q (nm)"] == pytest.approx(row["2pi/q (nm)"]) and "peak 1 d (A)" not in batch
    assert "nm" in result.record()["units"]


def test_a_frame_that_is_not_gisaxs_keeps_d_in_angstrom() -> None:
    from src.gimap.features.analyze.application.peak_window import fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_batch import window_row
    from src.gimap.features.analyze.application.peak_window_table import table_columns

    result = fit_peaks_in_window(_cut(small_angle=False), _setup())
    assert not result.small_angle and "d (A)" in table_columns(result)
    assert window_row("a", _setup(), result)["peak 1 d (A)"] == pytest.approx(2 * math.pi / 0.06, rel=0.02)


def test_the_trend_reads_the_length_in_nm_and_its_change() -> None:
    from src.gimap.features.analyze.application.fit_trend import (
        change_key, peak_name, spacing_unit, trend_keys, trend_values,
    )

    rows = [{"peak 1 q (1/A)": q, "peak 1 q err": 0.0005, "peak 1 2pi/q (nm)": 2 * math.pi / q / 10,
             "peak 1 2pi/q err": 2 * math.pi / q / 10 * 0.0005 / q} for q in (0.060, 0.058, 0.056)]
    keys = trend_keys(list(rows[0]))
    assert change_key("peak 1 2pi/q (nm)") in keys and peak_name("peak 1 2pi/q (nm)") == "peak 1"
    assert spacing_unit("peak 1 2pi/q (nm)") == "nm" and spacing_unit("peak 1 d (A)") == "A"
    values = trend_values(rows, "peak 1 2pi/q (nm)")
    assert values.errors is not None and values.errors[0] == pytest.approx(rows[0]["peak 1 2pi/q err"])
    change = trend_values(rows, change_key("peak 1 2pi/q (nm)"))
    assert change.values[-1] == pytest.approx(100 * (0.060 / 0.056 - 1), rel=1e-6)


def test_the_dialog_heads_the_column_two_pi_over_q_in_nm_on_a_gisaxs_cut(page) -> None:  # noqa: F811
    dialog = page.peak_window_dialog()
    dialog.load([_cut()], ("a.tif", 0))
    dialog._set_window(0.035, 0.1)
    dialog._window_typed()
    dialog.find_peaks()
    _fit(page, dialog)
    assert dialog.peak_table.horizontalHeaderItem(2).text() == "2π/q (nm)"
    shown = dialog.peak_table.item(0, 2).text()
    assert shown.startswith("10.") or shown.startswith("10,"), shown  # 2π/0.06 Å⁻¹ = 10.5 nm
    dialog.load([_cut(small_angle=False)], ("b.tif", 0))
    assert dialog.peak_table.horizontalHeaderItem(2).text() == "d (Å)"


def test_the_series_trace_of_a_gisaxs_frame_gives_two_pi_over_q_in_nm(tmp_path, monkeypatch):
    from src.gimap.features.analyze.presentation.bindings import series_pick
    from tests.test_series_monitor import _build, _page

    page = _page(tmp_path)
    try:
        _build(page)
        combo = page.series_trace_combo
        combo.setCurrentIndex(combo.findData("spacing"))
        d = np.array(page.series_trace_plot._source[0][2], dtype=float)
        assert combo.itemText(combo.findData("spacing")) == "Peak spacing d (Å)"
        monkeypatch.setattr(series_pick, "small_angle_now", lambda _page: True)  # the frame on screen: GISAXS
        page._series_draw_trace()
        np.testing.assert_allclose(page.series_trace_plot._source[0][2], d / 10.0)
        assert combo.itemText(combo.findData("spacing")) == "Peak length 2π/q (nm)"
        assert page.series_trace_plot.plot.getAxis("left").labelText.startswith("2π/q")
        written = page.export_series_trace_table(tmp_path / "length.csv").read_text(encoding="utf-8")
        assert "2 pi / q (nm) of the centroid" in written
    finally:
        page.dispose()

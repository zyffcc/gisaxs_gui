"""Fit Peaks in a Window on a series of GISAXS cuts (invented curves): another frame keeps the window and finds its
own starting peaks; a broad correlation peak that fills the window gets a starting peak; its note speaks of distances
between particles, not of crystallites."""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_peak_window_dialog import page  # noqa: F401  (the Analyze page fixture)

QY = np.linspace(-0.2, 0.2, 801)


def _cut(centre: float, width: float = 0.006, height: float = 300.0):
    from src.gimap.features.analyze.application.peak_window import WindowCurve

    q = np.abs(QY)
    intensity = 2000 * np.exp(-q / 0.012) + height * np.exp(-0.5 * ((q - centre) / width) ** 2) + 10
    return WindowCurve("horizontal", "Horizontal cut I(qy)", QY, intensity, np.sqrt(intensity), "film.tif",
                       lateral=True)


def test_another_frame_keeps_the_window_and_finds_its_own_starting_peak(page) -> None:  # noqa: F811
    from src.gimap.features.analyze.presentation.peak_window_dialog import NONE_FOUND

    dialog = page.peak_window_dialog()
    dialog.load([_cut(0.06)], ("a.tif", 0))
    dialog._set_window(0.035, 0.1)
    dialog._window_typed()
    dialog.find_peaks()
    assert dialog._seeds == pytest.approx([0.06], abs=0.002)
    dialog._seeds = [0.058, 0.07]  # starting peaks set by hand …
    dialog.load([_cut(0.06)], ("a.tif", 0))  # … stay when the same frame is reduced again (a mask, a correction)
    assert dialog._seeds == [0.058, 0.07]
    dialog.load([_cut(0.075)], ("a.tif", 1))  # the peak moved
    assert dialog._window() == pytest.approx((0.035, 0.1), abs=1e-6)
    assert dialog._seeds == pytest.approx([0.075], abs=0.002)
    dialog.load([_cut(0.075, height=0.0)], ("a.tif", 2))  # no peak in this frame: no starting peak
    assert dialog._seeds == [] and dialog.feedback.text() == NONE_FOUND


def test_a_broad_peak_that_fills_the_window_gets_a_starting_peak_and_reads_as_a_correlation_peak() -> None:
    from src.gimap.features.analyze.application.peak_window_seeds import seed_search
    from src.gimap.shared.crystallite_size import LATERAL_HALO, scherrer_size

    curve = _cut(0.13, width=0.016)
    found = seed_search(curve, (0.095, 0.17))
    assert found.seeds == pytest.approx((0.13,), abs=0.004) and found.broad == ()  # (no halo on a qy cut)
    assert seed_search(_cut(0.13, height=0.0), (0.095, 0.17)).seeds == ()  # a falling tail alone: none
    note = scherrer_size(0.13, 0.038, lateral=True).reason
    assert note == LATERAL_HALO.format(fwhm="0.038", share="29%", length="17")
    assert "crystal" not in note and "amorphous" not in note
    assert "amorphous or liquid-like order" in scherrer_size(0.13, 0.038).reason  # (a radial curve: as before)


def test_a_broad_peak_of_a_qy_cut_says_how_far_it_moves_with_the_window() -> None:
    from src.gimap.features.analyze.application.peak_window import WindowSetup, fit_peaks_in_window

    curve = _cut(0.13, width=0.016)
    result = fit_peaks_in_window(curve, WindowSetup((0.095, 0.17), (0.13,)))
    row = result.rows[0]
    assert result.fit.ok and row.window_spread is not None and row.window_spread > row.fit_q_err > 0
    assert "how far q moves with each window edge 5 % in or out" in row.note  # (more than the fit's error)
    assert row.q_err == pytest.approx(np.hypot(row.fit_q_err, row.window_spread))  # both in its ±
    narrow = fit_peaks_in_window(_cut(0.06, width=0.002), WindowSetup((0.035, 0.1), (0.06,)))  # FWHM 8 % of q
    peak = narrow.rows[0]
    assert narrow.fit.ok and peak.window_spread < peak.fit_q_err and "window" not in peak.note  # (said only if larger)


def test_closed_on_one_frame_and_opened_on_another_it_finds_that_frames_starting_peak(page) -> None:  # noqa: F811
    from src.gimap.features.analyze.presentation.peak_window_dialog import PeakWindowDialog, _closed, _frame_of

    dialog = page.peak_window_dialog()
    dialog.load([_cut(0.06)])
    dialog._set_window(0.035, 0.1)
    dialog._window_typed()
    dialog.find_peaks()
    _closed(page, dialog)  # (its setup is kept, with the frame it was made on)
    assert page._peak_window_last.seeds == pytest.approx((0.06,), abs=0.002)
    for frame, peak, expected in ((("another.tif", 0), 0.075, 0.075),  # another frame: its own starting peak
                                  (_frame_of(page), 0.075, 0.06)):  # the same frame: the starting peaks as they were
        page._peak_window_last_frame = frame
        reopened = PeakWindowDialog(page.window(), page)
        try:
            reopened.load([_cut(peak)])
            assert reopened._window() == pytest.approx((0.035, 0.1), abs=1e-6)
            assert reopened._seeds == pytest.approx([expected], abs=0.002)
        finally:
            reopened.close()
            reopened.deleteLater()


def test_a_peak_whose_centre_stops_at_the_window_edge_has_no_position_no_size_and_no_share(page) -> None:  # noqa: F811
    from src.gimap.features.analyze.application.peak_window import fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_table import relative_areas
    from src.gimap.features.analyze.domain.peak_window import AT_EDGE

    curve = _cut(0.06, height=0.0)  # only the falling tail of the beam: no peak near 0.06
    dialog = page.peak_window_dialog()
    dialog.load([curve])
    dialog._set_window(0.035, 0.1)
    dialog._window_typed()
    dialog._seeds = [0.06]
    result = fit_peaks_in_window(curve, dialog._setup_now())
    (row,) = result.rows
    assert AT_EDGE in row.note.split("; ") and row.size_nm is None and relative_areas(result.rows) == [None]
    dialog._fitted(result)
    assert dialog.peak_table.item(0, 1).text().startswith("not determined (window edge 0.035")
    assert dialog.peak_table.item(0, 2).text() == "—" and dialog.peak_table.item(0, 3).text() == "—"
    assert dialog.feedback.text().startswith("Fitted, but peak 1 stopped at an edge of the window")


def test_a_falling_guinier_curve_gets_no_starting_peak_and_a_peak_on_the_minus_qy_side_is_read_as_one() -> None:
    from src.gimap.features.analyze.application.peak_window import WindowCurve
    from src.gimap.features.analyze.application.peak_window_seeds import seed_search
    from src.gimap.shared.crystallite_size import scherrer_size

    q = np.abs(QY)
    intensity = 1e5 * np.exp(-(q / 0.05) ** 2) + 10  # bends down, lies above the line through the window's ends
    curve = WindowCurve("horizontal", "Horizontal cut I(qy)", QY, intensity, np.sqrt(intensity), "film.tif",
                        lateral=True)
    assert seed_search(curve, (0.004, 0.034)).seeds == ()
    # a narrow peak at q < 0 is a peak, not a broad halo (its width against |q|)
    assert scherrer_size(-0.06, 0.003, lateral=True).size == scherrer_size(0.06, 0.003, lateral=True).size
    assert scherrer_size(-0.06, 0.003, lateral=True).size is not None


def test_the_tables_and_the_record_leave_a_peak_at_the_window_edge_without_position_or_width() -> None:
    import math

    from src.gimap.features.analyze.application.peak_window import WindowSetup, fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_batch import window_row
    from src.gimap.features.analyze.application.peak_window_table import table_rows
    from src.gimap.features.analyze.domain.peak_window import AS_WIDE, AT_EDGE, not_determined

    setup = WindowSetup((0.035, 0.1), (0.06,))
    result = fit_peaks_in_window(_cut(0.06, height=0.0), setup)  # only the falling tail of the beam
    (row,) = result.rows
    assert AT_EDGE in row.note.split("; ") and math.isfinite(row.q)
    (cells,) = table_rows(result)
    assert all(math.isnan(value) for value in cells[1:7])  # q, q err, d, d err, FWHM, FWHM err
    assert "centre stopped at q = 0.035" in cells[-1]
    batch = window_row("frame 1", setup, result)
    assert all(math.isnan(batch[f"peak 1 {column}"]) for column in ("q (1/A)", "q err", "d (A)", "FWHM (1/A)"))
    assert "peak 1: " in batch["note"] and "centre stopped at q = 0.035" in batch["note"]
    assert result.record()["peaks"][0]["not_determined"] == ["q", "q_err", "d", "d_err", "fwhm", "fwhm_err"]
    assert not_determined(f"{AS_WIDE}; at a gap") == ("fwhm", "fwhm_err") and not_determined("") == ()

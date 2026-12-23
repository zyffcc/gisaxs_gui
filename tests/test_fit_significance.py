"""A fitted peak that does not stand out in a frame (area < 3 x its error, as the notes say) is no measurement:
its points are drawn hollow and without their bar (one collapsed fit's error no longer sets the axis), Δd/d₀ is
taken from the first frame in which the peak stands out, and a trend fit leaves those frames out."""
from __future__ import annotations

import math

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from src.gimap.features.analyze.application import FitTable
from src.gimap.features.analyze.application.batch_fit import FIT_WINDOW
from src.gimap.features.analyze.application.fit_trend import change_key, fit_values, trend_values, weak_rows
from src.gimap.features.analyze.domain.spacing_change import spacing_change


def _rows():
    """Five frames of one peak; the first (a noise fit before the peak appears) and the fourth (a fit that collapsed
    onto one point: its q error is huge) do not stand out."""
    q = [0.0590, 0.0581, 0.0572, 0.0499, 0.0554]
    q_err = [0.0009, 0.0002, 0.0002, 1.04, 0.0002]
    area = [0.04, 0.30, 0.33, 1e-7, 0.36]
    area_err = [0.02, 0.01, 0.01, 7.19, 0.01]
    return [{"frame": f"frame {n + 1}", "peak 1 q (1/A)": q[n], "peak 1 q err": q_err[n],
             "peak 1 d (A)": 2 * math.pi / q[n], "peak 1 d err": 2 * math.pi * q_err[n] / q[n] ** 2,
             "peak 1 FWHM (1/A)": 0.016, "peak 1 FWHM err": 0.001, "peak 1 area": area[n],
             "peak 1 area err": area_err[n]} for n in range(5)]


def test_frames_whose_peak_does_not_stand_out_are_marked_and_not_the_reference() -> None:
    rows = _rows()
    assert weak_rows(rows, "peak 1 q (1/A)").tolist() == [True, False, False, True, False]
    assert weak_rows(rows, change_key("peak 1 d (A)")).tolist() == [True, False, False, True, False]
    assert weak_rows([{"q (1/A)": 0.1}], "q (1/A)") is None  # (no area: nothing to judge)
    change = trend_values(rows, change_key("peak 1 d (A)"))
    assert change.reference == 1 and change.values[1] == pytest.approx(0.0)  # (not the noise of frame 1)
    fitted = fit_values(rows, "peak 1 q (1/A)")
    assert np.isnan(fitted.values[[0, 3]]).all() and np.isfinite(fitted.values[[1, 2, 4]]).all()
    assert spacing_change([2.0, 2.1, 2.2], usable=[False, False, False]).reference == 0  # (none stands out: the first)


def test_the_batch_figure_draws_them_hollow_without_their_bar(tmp_path) -> None:
    from src.gimap.features.analyze.infrastructure.adapters.figures import MatplotlibFigureWriter
    from src.gimap.features.analyze.presentation.batch_model import _trend_panels
    table = FitTable(FIT_WINDOW)
    for number, row in enumerate(_rows(), start=1):
        table.add(row, number)
    panels = _trend_panels(table, FIT_WINDOW)
    label, curves = panels[0][:2]
    assert label == "q (Å⁻¹)" and curves[0][5].tolist() == [True, False, False, True, False]
    captured = {}
    import matplotlib.figure

    original = matplotlib.figure.Figure.savefig

    def keep(figure, *args, **kwargs):
        captured["figure"] = figure
        return original(figure, *args, **kwargs)

    matplotlib.figure.Figure.savefig = keep
    try:
        MatplotlibFigureWriter().write_panels(panels, tmp_path / "fits.png")
    finally:
        matplotlib.figure.Figure.savefig = original
    top = captured["figure"].axes[0]
    low, high = top.get_ylim()
    assert high - low < 0.05  # (the q window, not the 1.04 1/A error of frame 4)
    names = [text.get_text() for text in top.get_legend().get_texts()] if top.get_legend() else []
    assert any("not significant (area < 3σ)" in name for name in names)


def test_the_notes_of_the_fit_table_and_the_trial_fit_are_in_the_interface_language(monkeypatch) -> None:
    from types import SimpleNamespace

    from src.gimap.app.presentation.i18n import translator
    from src.gimap.features.analyze.presentation.bindings.batch_export import _window_summary
    from src.gimap.features.analyze.presentation.bindings.series_fit_results import note_text

    note = "peak 1: not significant (area < 3 x its error); peak 1: as wide as half the window"
    assert note_text(note) == "peak 1: not significant (area < 3 × its error); peak 1: as wide as half the window"
    monkeypatch.setattr(translator(), "language", "zh")
    assert note_text(note) == "峰 1：不显著（面积小于其误差的 3 倍）; 峰 1：宽达窗口的一半"
    monkeypatch.setattr(translator(), "language", "en")
    row = SimpleNamespace(number=1, q=0.0594, q_err=0.0016, d=105.8, d_err=2.9, fwhm=0.02, fwhm_err=0.01, area=0.36,
                          area_err=0.34, note="not significant (area < 3 × its error)")
    fit = SimpleNamespace(halo=None, chi2_red=26.1, message="")
    text, level = _window_summary(SimpleNamespace(ok=True, fit=fit, rows=[row]))
    assert level == "warning" and "— not significant (area < 3 × its error)" in text  # (no longer a quiet result)


def test_a_frame_whose_peaks_do_not_stand_out_is_called_so() -> None:
    from src.gimap.features.analyze.application.fit_trend import stands_out_in

    assert stands_out_in({"peak 1 area": 0.36, "peak 1 area err": 0.34}) is False
    assert stands_out_in({"peak 1 area": 0.36, "peak 1 area err": 0.34, "peak 2 area": 9.0, "peak 2 area err": 1.0})
    assert stands_out_in({"peak 1 area": 0.36, "peak 1 area err": float("nan")}) is None  # (no error: not judged)
    assert stands_out_in({"Xc": 0.4}) is None and stands_out_in(None) is None


def test_the_reference_of_the_change_has_an_error_when_a_frame_gives_one() -> None:
    from src.gimap.features.analyze.domain.spacing_change import spacing_change

    d = np.array([100.0, 101.0, 102.0])
    change = spacing_change(d, np.array([np.nan, 0.5, 0.5]))
    assert change.reference == 1 and np.isfinite(change.error[2])  # (frame 1 without an error would take every bar)
    assert spacing_change(d, np.array([np.nan] * 3)).reference == 0


def test_a_trial_note_of_two_parts_is_translated_part_by_part(monkeypatch) -> None:
    from src.gimap.app.presentation.i18n import translator
    from src.gimap.features.analyze.presentation.texts import note_text

    monkeypatch.setattr(translator(), "language", "zh")
    text = note_text("not significant (area < 3 × its error); the centre stopped at an edge of the window: no peak "
                     "there, or the window cuts it")
    assert text == "不显著（面积小于其误差的 3 倍）; 峰心停在窗口边缘：那里没有峰，或窗口截断了它"

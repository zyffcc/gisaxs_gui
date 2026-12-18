"""In situ papers follow a lattice as d (Å) or Δd/d₀ (%) with error bars, not as q: the batch fit's Parameter trend
gives both, with 1σ bars propagated from the fitted centres, and says what else moves a peak at grazing incidence."""

from __future__ import annotations

import csv
import math
from types import SimpleNamespace

import numpy as np

from src.gimap.features.analyze.application.fit_trend import change_key, trend_keys, trend_values
from src.gimap.features.analyze.domain.spacing_change import height_shift, spacing, spacing_change, spacing_error


def test_spacing_and_its_change_carry_the_errors_of_the_centres():
    q = np.array([math.nan, 2.0, 2.02, 1.98])
    sigma_q = np.array([math.nan, 0.002, 0.004, 0.002])
    d = spacing(q)
    np.testing.assert_allclose(d[1:], 2 * math.pi / q[1:])
    sigma_d = spacing_error(q, sigma_q)
    np.testing.assert_allclose(sigma_d[1:], d[1:] * sigma_q[1:] / q[1:])
    change = spacing_change(d, sigma_d)
    assert change.reference == 1 and change.d0 == d[1] and math.isnan(change.percent[0])
    np.testing.assert_allclose(change.percent[1:], 100 * (d[1:] / d[1] - 1))
    expected = 100 * np.sqrt((sigma_d[2] / d[1]) ** 2 + (d[2] * sigma_d[1] / d[1] ** 2) ** 2)
    assert change.error[1] == 0.0 and math.isclose(change.error[2], expected)
    assert change.percent[2] < 0 < change.percent[3]  # a larger q: a smaller d
    assert spacing_change(d).error is None  # no error given, none made up
    assert np.isnan(spacing_change(d, np.full(4, math.nan)).error).all()


def test_a_change_of_height_at_grazing_incidence_moves_d_by_its_share_of_the_distance():
    # 10 µm at αi = 0.2° moves the footprint 2.86 mm along the beam: about 1 % of 300 mm.
    assert math.isclose(height_shift(10e-6, 0.3, 0.2), 10e-6 / (0.3 * math.tan(math.radians(0.2))))
    assert 0.0095 < height_shift(10e-6, 0.3, 0.2) < 0.0096
    assert math.isnan(height_shift(10e-6, 0.3, 0.0)) and math.isnan(height_shift(10e-6, None, 0.2))
    assert spacing_change([math.nan, -1.0]).reference == -1


def test_the_trend_offers_the_change_of_every_spacing_and_finds_the_errors():
    rows = [{"A q (1/A)": 2.0, "A q err": 0.002, "A d (A)": math.pi, "A d err": math.pi * 0.001, "A area": 5.0,
             "A area err": 0.5},
            None,  # a frame not fitted
            {"A q (1/A)": 2.02, "A q err": 0.002, "A d (A)": 2 * math.pi / 2.02, "A d err": 2 * math.pi / 2.02 * 0.002 / 2.02,
             "A area": 6.0, "A area err": 0.4}]
    assert trend_keys(["A q (1/A)", "A d (A)", "A area"]) == ["A q (1/A)", "A d (A)", change_key("A d (A)"), "A area"]
    area = trend_values(rows, "A area")
    np.testing.assert_allclose(area.errors, [0.5, math.nan, 0.4])
    assert area.error_column == "A area err"
    centre = trend_values(rows, "A q (1/A)")
    assert centre.error_column == "A q err"
    change = trend_values(rows, change_key("A d (A)"))
    assert change.reference == 0 and math.isclose(change.values[2], 100 * (2.0 / 2.02 - 1))
    assert change.errors[0] == 0 and math.isnan(change.errors[1]) and change.errors[2] > 0
    older = [{key: value for key, value in row.items() if key != "A d err"} if row else None for row in rows]
    np.testing.assert_allclose(trend_values(older, "A d (A)").errors, trend_values(rows, "A d (A)").errors)


def test_the_peak_table_has_the_error_of_d():
    from src.gimap.features.analyze.application.batch_fit import peak_row

    fit = SimpleNamespace(ok=True, center=2.0, center_err=0.004, fwhm=0.02, fwhm_err=0.001, area=5.0, area_err=0.2,
                          height=100.0, eta=0.5, chi2_red=1.1, message="")
    row = peak_row("frame 1", [(SimpleNamespace(name="Ring A"), fit)])
    assert math.isclose(row["Ring A d err"], math.pi * 0.004 / 2.0)
    assert list(row).index("Ring A d err") == list(row).index("Ring A d (A)") + 1


def _peak_run(page, tmp_path, *, grazing=True, errors=True):
    from src.gimap.features.analyze.application import BatchChoices, FrameFitPreview

    run = page.view_model.start_batch(tmp_path / "out", BatchChoices(fit="peaks"), "series")
    run.requested = 3
    page._batch_run = run
    page._series_fit_start(run)
    for index, q in enumerate((2.0, 2.01, 2.02)):
        d = 2 * math.pi / q
        values = {"frame": f"frame {index + 1}", "Ring A q (1/A)": q, "Ring A d (A)": d, "Ring A note": ""}
        if errors:
            values.update({"Ring A q err": 0.002, "Ring A d err": d * 0.002 / q})
        run.fit_table.add(values, index + 1)
        run.fit_previews.append(FrameFitPreview(values["frame"], index + 1, (tmp_path / f"f{index}.tif", 0), True,
                                                values))
    page._series_map = SimpleNamespace(facts=(SimpleNamespace(incidence_deg=0.2 if grazing else None),), refs=())
    page._series_fit_render()
    return run


def test_the_trend_draws_bars_the_reference_and_the_caveat_and_saves_them(tmp_path):
    from tests.test_series_cut import _close, _gisaxs_page

    page = _gisaxs_page(tmp_path / "data", bands=(204, 204))
    try:
        run = _peak_run(page, tmp_path)
        combo = page.series_fit_parameter
        combo.setCurrentIndex(combo.findData(change_key("Ring A d (A)")))
        assert combo.currentText() == "Ring A Δd/d₀ (%)"
        trend = page.series_fit_trend_plot._source[0]
        np.testing.assert_allclose(trend[2], [0.0, 100 * (2.0 / 2.01 - 1), 100 * (2.0 / 2.02 - 1)])
        bars = [item for item in page.series_fit_trend_plot._extras if type(item).__name__ == "ErrorBarItem"]
        assert len(bars) == 1 and list(bars[0].opts["x"]) == [2.0, 3.0]  # the reference: 0 by definition, no bar
        note = page.series_fit_trend_note
        assert not note.isHidden() and "against frame 1" in note.text() and "moves every peak too" in note.text()
        assert "d₀'s included" in note.text()
        written = page.save_series_fit_trend(tmp_path / "trend.csv")
        lines = written.read_text(encoding="utf-8").splitlines()
        assert any("d0 = 3.14159" in line for line in lines if line.startswith("#"))
        table = list(csv.reader(line for line in lines if not line.startswith("#")))
        assert table[0][-2:] == ["Ring A dd/d0 (%)", "Ring A dd/d0 err (%)"] and float(table[1][-1]) == 0.0
        run.series = SimpleNamespace(align_distance=True, reference_q=2.132)  # the distance aligned to a reference
        page._series_fit_draw_trend()
        assert "aligned" in note.text() and "moves every peak too" not in note.text()
        combo.setCurrentIndex(combo.findData("Ring A d (A)"))
        assert "Bars: 1σ of the fit." in note.text()
        saved = page.save_series_fit_trend(tmp_path / "d.csv").read_text(encoding="utf-8").splitlines()
        header = next(csv.reader(line for line in saved if not line.startswith("#")))
        assert header[-2:] == ["Ring A d (A)", "Ring A d err"]  # named as in the batch's peak table
        # The batch's own geometry decides the caveat, not a Series map left from other frames.
        run.series = None
        run.first_metadata = {"measurement": "giwaxs", "geometry": {"incidence_deg": 0.15, "distance_m": 0.25}}
        page._series_fit_draw_trend()
        percent = 100 * height_shift(10e-6, 0.25, 0.15)
        assert f"(αi = 0.15°, L = 250 mm) 10 µm moves d by up to {percent:.2g} %" in note.text()
        run.first_metadata["geometry_resolution"] = {"incidence_preview": True}  # 0° used for want of an angle
        page._series_fit_draw_trend()
        assert "by about Δz / (L tan αi)" in note.text() and "L = 250 mm" not in note.text()
        run.first_metadata = {"measurement": "transmission", "geometry": {"distance_m": 0.25}}
        page._series_fit_draw_trend()
        assert "moves every peak too" not in note.text()
    finally:
        _close(page)


def test_without_errors_the_change_has_no_bars_and_its_reference_no_made_up_error(tmp_path):
    from tests.test_series_cut import _close, _gisaxs_page

    page = _gisaxs_page(tmp_path / "data", bands=(204, 204))
    try:
        _peak_run(page, tmp_path, grazing=False, errors=False)
        combo = page.series_fit_parameter
        combo.setCurrentIndex(combo.findData(change_key("Ring A d (A)")))
        assert not [item for item in page.series_fit_trend_plot._extras if type(item).__name__ == "ErrorBarItem"]
        note = page.series_fit_trend_note.text()
        assert "against frame 1" in note and "Bars" not in note and "±" not in note
        saved = page.save_series_fit_trend(tmp_path / "trend.csv").read_text(encoding="utf-8")
        assert "d0 = 3.14159 A" in saved and "+- nan" not in saved
    finally:
        _close(page)


def test_error_bar_caps_follow_the_usual_step_between_frames():
    from src.gimap.features.analyze.presentation.bindings.series_fit_results import bar_cap

    holding = [20.0, 30.0, 40.0, 40.5, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    assert math.isclose(bar_cap(holding), 0.15 * 10.0)  # a hold at 40 does not shrink them
    assert math.isclose(bar_cap([1.0, 2.0, 3.0]), 0.03 * 2.0)  # few frames: at most 3 % of the span
    assert bar_cap([5.0]) == 0.0


def test_the_series_trace_gives_d_and_its_change_on_a_map_along_q(tmp_path):
    from dataclasses import replace

    from tests.test_series_monitor import _build, _page

    page = _page(tmp_path)
    try:
        _build(page)
        series = page._series_map
        assert "Å⁻¹" in series.x_label
        combo = page.series_trace_combo
        combo.setCurrentIndex(combo.findData("position"))
        position = page.series_trace_plot._source[0][2]
        combo.setCurrentIndex(combo.findData("spacing"))
        d = page.series_trace_plot._source[0][2]
        np.testing.assert_allclose(d, 2 * math.pi / np.abs(position))
        combo.setCurrentIndex(combo.findData("strain"))
        change = page.series_trace_plot._source[0][2]
        first = int(np.flatnonzero(np.isfinite(d))[0])
        np.testing.assert_allclose(change, 100 * (d / d[first] - 1))
        hint = page.series_trace_hint.text()
        assert "the first with a peak in the window" in hint  # GIWAXS: grazing incidence, at this set-up's αi and L
        geometry = page.view_model.state.analysis.geometry
        angle = float(np.median([fact.incidence_deg for fact in series.facts]))
        percent = 100 * height_shift(10e-6, geometry.distance_m, angle)
        assert f"(αi = {angle:.3g}°, L = {geometry.distance_m * 1e3:.0f} mm) 10 µm moves d by up to {percent:.2g} %" in hint
        written = page.export_series_trace_table(tmp_path / "strain.csv")
        assert "dd/d0 = 100 (d/d0 - 1)" in written.read_text(encoding="utf-8")
        page._series_map = replace(series, x_label="χ (°)")  # a map along χ has no d
        page._series_draw_trace()
        assert not page.series_trace_plot.has_curves()
        assert "needs a map along q" in page.series_trace_plot.empty_overlay.text
        assert page.series_trace_hint.isHidden()
    finally:
        page.dispose()

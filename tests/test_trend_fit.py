"""Fit trend under the Parameter trend of a batch fit: a straight line (α of a spacing against a temperature), an
exponential approach, Avrami (JMAK) and a power law, each with its refusals and the notes beside its numbers
(Physics and Methods 11.21). Synthetic trends only."""

from __future__ import annotations

import csv
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.fit_trend import change_key, fit_values, thermal_expansion
from src.gimap.features.analyze.domain.trend_fit import (
    AT_BOUND, AVRAMI, CHI2, DELAY, EXPONENTIAL, FEW, FEW_X, JUMP, LINE, NO_PLATEAU, NONPOSITIVE, ORIGIN, POWER_LAW,
    SHORT_RANGE, TAU_LONG, TIGHT, UNWEIGHTED, avrami_rate, fit_trend, model_values, transformed_fraction,
)

RNG = np.random.default_rng(11)


def _jmak(t, t0, t_half, n):
    return np.where(t > t0, 1 - np.exp(-math.log(2) * (np.clip(t - t0, 0, None) / t_half) ** n), 0.0)


def test_each_model_finds_the_values_a_trend_was_made_with():
    x = np.linspace(0, 300, 40)
    line = fit_trend(LINE, x, 0.1 + 0.004 * x + RNG.normal(0, 0.02, x.size), np.full(x.size, 0.02))
    assert line.ok and abs(line.value("b") - 0.004) < 3 * line.error("b") and line.weighted
    exponential = fit_trend(EXPONENTIAL, x, 0.85 + (0.12 - 0.85) * np.exp(-x / 42) + RNG.normal(0, 0.01, x.size),
                            np.full(x.size, 0.01))
    assert exponential.ok and abs(exponential.value("tau") - 42) < 3 * exponential.error("tau")
    t = np.linspace(0, 300, 60)
    avrami = fit_trend(AVRAMI, t, 0.04 + 0.87 * _jmak(t, 20, 64, 2.15) + RNG.normal(0, 0.01, t.size),
                       np.full(t.size, 0.01), origin=20)
    assert avrami.ok and abs(avrami.value("n") - 2.15) < 3 * avrami.error("n")
    assert abs(avrami.value("t_half") - 64) < 3 * avrami.error("t_half") and avrami.origin == 20
    k, k_error = avrami_rate(avrami)
    assert k == pytest.approx(math.log(2) / avrami.value("t_half") ** avrami.value("n")) and 0 < k_error < k
    s = np.linspace(0, 200, 41)
    y = 1.82 * np.where(s > 0, s, 1.0) ** 0.34 * (1 + RNG.normal(0, 0.01, s.size))
    power = fit_trend(POWER_LAW, s, y, 0.01 * y)
    assert power.ok and power.skipped == 1 and abs(power.value("beta") - 0.34) < 3 * power.error("beta")
    grid, curve = power.curve
    assert grid[0] == pytest.approx(5.0) and np.all(np.isfinite(curve))  # drawn over the points fitted only
    np.testing.assert_allclose(model_values(LINE, [0, 1], line.parameters), [line.value("a"),
                                                                            line.value("a") + line.value("b")])
    assert line.record()["parameters"]["b"]["value"] == line.value("b")


def test_what_the_points_cannot_settle_is_refused_with_its_reason():
    t = np.linspace(0, 300, 60)
    y = 0.04 + 0.87 * _jmak(t, 20, 64, 2.15) + RNG.normal(0, 0.01, t.size)
    sigma = np.full(t.size, 0.01)
    assert fit_trend(LINE, t[:5], y[:5]).why == FEW
    incomplete = fit_trend(AVRAMI, t, y, sigma, x_to=70, origin=20)
    assert incomplete.why == NO_PLATEAU and not incomplete.free_origin  # the end not in the range, no t₀ offered
    assert not fit_trend(AVRAMI, t, y, sigma, x_to=70, origin=0).free_origin
    coarse = np.array([0, 20, 200, 220, 240, 260, 280, 300.0])  # the whole change between two frames
    assert fit_trend(AVRAMI, coarse, 0.04 + 0.87 * _jmak(coarse, 20, 64, 2.15), np.full(8, 0.01),
                     origin=20).why == JUMP
    assert fit_trend(POWER_LAW, t, y - 1.0, sigma).why == NONPOSITIVE
    assert fit_trend(POWER_LAW, t, y + 1.0, sigma, x_from=150).why == SHORT_RANGE  # 150–300: a factor 2 at most
    for seed in range(4):  # a line within the points' noise: τ is not settled, however the noise falls
        slow = 1.0 - 0.01 * np.exp(-t / 5000.0) + np.random.default_rng(seed).normal(0, 1e-4, t.size)
        assert fit_trend(EXPONENTIAL, t, slow, np.full(t.size, 1e-4)).why == TAU_LONG
    assert fit_trend(LINE, t, y, sigma, x_from=10, x_to=10).why == FEW
    assert fit_trend(LINE, np.full(10, 25.0), np.arange(10.0)).why == FEW_X  # isothermal frames against temperature
    s = np.linspace(1, 100, 30)  # a small amplitude (a normalised area) is not a limit
    small = fit_trend(POWER_LAW, s, 1e-8 * s ** 0.4, 1e-10 * s ** 0.4)
    assert small.ok and small.value("beta") == pytest.approx(0.4, abs=1e-3)
    offset = 1.7e9 + np.arange(10.0)  # x as a time stamp: the line is fitted about its mean
    line = fit_trend(LINE, offset, 2 + 3e-3 * (offset - 1.7e9) + RNG.normal(0, 1e-3, 10), np.full(10, 1e-3))
    assert line.ok and abs(line.value("b") - 3e-3) < 4 * line.error("b") and line.error("b") < 2e-4


def test_the_notes_beside_the_numbers_say_what_may_mislead():
    x = np.linspace(0, 100, 30)
    noisy = 1.0 + 0.01 * x + RNG.normal(0, 0.1, x.size)
    assert CHI2 in fit_trend(LINE, x, noisy, np.full(x.size, 0.01)).notes  # errors 10 times too small
    tight = fit_trend(LINE, x, noisy, np.full(x.size, 1.0))  # errors 10 times too large: χ²ᵥ ≈ 0.01
    assert TIGHT in tight.notes and CHI2 not in tight.notes and tight.chi2r < 0.05
    assert tight.error("b") > 3 * fit_trend(LINE, x, noisy).error("b")  # the points' errors, not the scatter
    assert TIGHT not in fit_trend(LINE, x, noisy, np.full(x.size, 0.1)).notes
    unweighted = fit_trend(LINE, x, noisy)
    assert UNWEIGHTED in unweighted.notes and math.isnan(unweighted.chi2r) and unweighted.error("b") > 0
    t = np.linspace(0, 600, 80)
    delayed = 0.04 + 0.87 * _jmak(t, 200, 64, 2.0)  # growth starts at 200 s, t₀ left at 0
    fit = fit_trend(AVRAMI, t, delayed + RNG.normal(0, 0.005, t.size), np.full(t.size, 0.005))
    assert ORIGIN in fit.notes and abs(fit.free_origin["t0"][0] - 200) < 10  # said with the t₀ the data give
    assert abs(fit.free_origin["n"][0] - 2.0) < 3 * fit.free_origin["n"][1] + 0.1
    assert fit.record()["free_origin"]["t0"]["value"] == fit.free_origin["t0"][0]
    right = fit_trend(AVRAMI, t, delayed + RNG.normal(0, 0.005, t.size), np.full(t.size, 0.005), origin=200)
    assert right.ok and not ({DELAY, ORIGIN} & set(right.notes)) and abs(right.value("n") - 2.0) < 0.2
    # A short late start in few frames, as in a fast crystallisation: n is far off with t₀ = 0, so it is said.
    frames = 30.0 * np.arange(14)
    late = fit_trend(AVRAMI, frames, 5 + 80 * _jmak(frames, 60, 90, 2.3) + RNG.normal(0, 1.0, 14), np.full(14, 1.0),
                     origin=0)
    assert ORIGIN in late.notes and abs(late.free_origin["t0"][0] - 60) < 3 * late.free_origin["t0"][1]
    # A JMAK curve without a delay starts slowly at large n: neither note.
    for n in (3.0, 3.5, 4.0):
        steep = np.linspace(0, 180, 40)
        fit = fit_trend(AVRAMI, steep, 0.1 + 0.8 * _jmak(steep, 0, 100, n) + RNG.normal(0, 0.005, 40),
                        np.full(40, 0.005), origin=0)
        assert fit.ok and not ({DELAY, ORIGIN} & set(fit.notes)), (n, fit.notes, fit.free_origin)
    assert transformed_fraction(right, [200.0, 264.0])[1] == pytest.approx(0.5, abs=0.02)


def test_a_change_is_fitted_with_each_frames_own_error_and_gives_alpha():
    temperatures = np.linspace(25, 150, 12)
    d = 10.0 * (1 + 4.1e-5 * (temperatures - 25)) + RNG.normal(0, 2e-5, 12)
    rows = [{"Ring A d (A)": value, "Ring A d err": 2e-5} for value in d]
    key = change_key("Ring A d (A)")
    values = fit_values(rows, key)
    assert values.errors[0] == pytest.approx(100 * 2e-5 / d[0])  # the reference too: not 0 ± 0
    fit = fit_trend(LINE, temperatures, values.values, values.errors)
    assert fit.ok and fit.weighted
    alpha, error = thermal_expansion(fit, values)
    assert abs(alpha - 4.1e-5) < 3 * error and error > 0
    assert math.isnan(thermal_expansion(fit_trend(EXPONENTIAL, temperatures, values.values), values)[0])


# -- the page ----------------------------------------------------------------------------------------------------

def _trend_run(page, tmp_path, values_of):
    from src.gimap.features.analyze.application import BatchChoices, FrameFitPreview

    run = page.view_model.start_batch(tmp_path / "out", BatchChoices(fit="peaks"), "series")
    rows = [values_of(index) for index in range(14)]
    run.requested = len(rows)
    page._batch_run = run
    page._series_fit_start(run)
    for index, values in enumerate(rows):
        values = {"frame": f"frame {index + 1}", "Ring A note": "", **values}
        run.fit_table.add(values, index + 1)
        run.fit_previews.append(FrameFitPreview(values["frame"], index + 1, (tmp_path / f"f{index}.tif", 0), True,
                                                values))
    page._series_map = SimpleNamespace(facts=(SimpleNamespace(incidence_deg=None),), refs=())
    page._series_fit_render()
    return run


def test_fit_trend_draws_the_model_says_the_answer_first_and_saves_it(tmp_path, monkeypatch):
    from tests.test_series_cut import _close, _gisaxs_page

    page = _gisaxs_page(tmp_path / "data", bands=(204, 204))
    try:
        frames = np.arange(1, 15, dtype=float)
        area = 5 + 80 * _jmak(frames, 2.0, 5.0, 2.0)
        _trend_run(page, tmp_path, lambda i: {"Ring A area": area[i], "Ring A area err": 0.5,
                                              "Ring A d (A)": 10.0 * (1 + 4e-5 * 10 * i), "Ring A d err": 2e-5})
        combo = page.series_fit_parameter
        combo.setCurrentIndex(combo.findData("Ring A area"))
        assert page.trend_fit_result.text() == ""  # folded: nothing fitted
        page.trend_fit_section.set_expanded(True)
        assert len(page.series_fit_trend_plot._source) == 2  # a straight line through the points, at once
        assert page.trend_fit_result.text().startswith("Straight line (1–14, 14 points): slope")
        page.trend_fit_model.setCurrentIndex(page.trend_fit_model.findData(AVRAMI))
        assert page.trend_fit_origin.isVisibleTo(page.trend_fit_section) and page.trend_fit_origin.value() == 1.0
        page.trend_fit_origin.setValue(-4.0)  # well before the growth: the points say where it starts; a link sets it
        assert "The points put the start of growth at t₀ = " in page.trend_fit_note.text()
        assert '<a href="origin">Use t₀ = ' in page.trend_fit_note.text()
        page._trend_use_origin("origin")
        assert abs(page.trend_fit_origin.value() - 2.0) < 1.0 and "start of growth at" not in page.trend_fit_note.text()
        page.trend_fit_origin.setValue(2.0)
        text = page.trend_fit_result.text()
        assert text.startswith("Avrami (1–14, t₀ = 2, 14 points): n = ") and "t½ = " in text
        assert "after t₀ (half transformed at 7" in text  # t½ counts from t₀
        assert "With t₀ fitted as well: t₀ = " in text and "take t₀ as exact" in text  # a typed t₀ is not exact
        assert "k = ln 2 / t½ⁿ" in page.trend_fit_result.toolTip()
        note = page.trend_fit_note.text()
        assert "Frame numbers are used as time" in note and "A peak area as the fraction transformed" in note
        from src.gimap.app.presentation.i18n import apply_language

        try:  # a switch of language words the result again, numbers unchanged
            apply_language("zh", [page])
            page._series_fit_language()
            assert page.trend_fit_result.text().startswith("Avrami（1–14，t₀ = 2，14 个点）：n = ")
            assert "用帧号代替时间" in page.trend_fit_note.text()
        finally:
            apply_language("en", [page])
            page._series_fit_language()
        assert page.trend_fit_result.text() == text
        name, x, fitted = page.series_fit_trend_plot._source[1]
        assert name == "Avrami (JMAK)" and np.nanmax(fitted) == pytest.approx(85, abs=2)
        written = page.save_series_fit_trend(tmp_path / "area.csv").read_text(encoding="utf-8").splitlines()
        assert any(line.startswith("# fit trend: Avrami (JMAK) between x = 1 and 14") for line in written)
        assert any(line.startswith("# fit trend: y_a = ") for line in written)
        assert any(line.startswith("# fit trend: with t0 fitted as well: t0 = ") for line in written)
        table = list(csv.reader(line for line in written if not line.startswith("#")))
        assert table[0][-1] == "fit" and float(table[3][-1]) == pytest.approx(5 + 80 * _jmak(np.array([3.0]), 2, 5,
                                                                                               2)[0], abs=1.5)
        # Against a logged quantity: Avrami is refused; a line through Δd/d₀ against a temperature gives α.
        temperatures = 25 + 10 * np.arange(14, dtype=float)
        monkeypatch.setattr(page, "_series_fit_axis", lambda entries: (temperatures, "T (°C)"))
        monkeypatch.setattr(page, "_trend_axis", lambda entries: ("quantity", "°C"))
        page._series_fit_draw_trend()
        assert page.trend_fit_result.text().startswith("Not fitted: Avrami (JMAK) describes a transformation at "
                                                       "constant temperature")
        assert page.trend_fit_result.property("gimapRole") == "warning"
        assert len(page.series_fit_trend_plot._source) == 1
        monkeypatch.setattr(page, "_trend_axis", lambda entries: ("quantity", "min"))  # elapsed time from a log
        page._series_fit_draw_trend()
        assert not page.trend_fit_result.text().startswith("Not fitted: Avrami")
        monkeypatch.setattr(page, "_trend_axis", lambda entries: ("quantity", "°C"))
        combo.setCurrentIndex(combo.findData(change_key("Ring A d (A)")))
        page.trend_fit_model.setCurrentIndex(page.trend_fit_model.findData(LINE))
        assert (page.trend_fit_from.value(), page.trend_fit_to.value()) == (25.0, 155.0)  # the range of the new axis
        text = page.trend_fit_result.text()
        assert text.startswith("Apparent thermal expansion along this spacing (25–155 °C, 14 points): α = (")
        assert ") × 10⁻⁶ K⁻¹" in text and "in-plane expansion is held by the substrate" in page.trend_fit_note.text()
        alpha_lines = [line for line in page.save_series_fit_trend(tmp_path / "alpha.csv").read_text(
            encoding="utf-8").splitlines() if line.startswith("# fit trend")]
        assert any("alpha = " in line and "x 1e-6 1/K" in line for line in alpha_lines)
        assert any(line.startswith("# fit trend, note: Apparent, along the direction of this cut")
                   for line in alpha_lines)
        page.trend_fit_to.setValue(105.0)
        page._series_fit_draw_trend()  # (a redraw, as when a running batch adds a frame) keeps a range set by hand
        assert page.trend_fit_to.value() == 105.0 and "(25–105 °C, 9 points)" in page.trend_fit_result.text()
        long_run = np.linspace(0.6, 1200.4, 14)  # a 20-minute run: whole seconds, rounded outwards, keep every frame
        monkeypatch.setattr(page, "_series_fit_axis", lambda entries: (long_run, "Time (s)"))
        monkeypatch.setattr(page, "_trend_axis", lambda entries: ("time", "s"))
        page._series_fit_draw_trend()
        assert (page.trend_fit_from.decimals(), page.trend_fit_from.value(), page.trend_fit_to.value()) == (0, 0, 1201)
        assert page.trend_fit_from.suffix() == " s" and "14 points" in page.trend_fit_result.text()
        page.trend_fit_section.set_expanded(False)  # folded again: no fit drawn
        assert len(page.series_fit_trend_plot._source) == 1 and page.trend_fit_result.text() == ""
        saved = page.save_series_fit_trend(tmp_path / "d.csv").read_text(encoding="utf-8")
        assert "fit trend" not in saved
    finally:
        _close(page)


def test_a_trace_names_its_peak_by_where_it_is_and_an_area_has_its_unit():
    """A batch fit's trend of “peak 2 area” says which peak (the median of its fitted centres) and the area's unit."""
    from src.gimap.features.analyze.presentation.bindings.series_fit_results import located, parameter_label

    rows = [{"peak 2 q (1/A)": 0.9}, {"peak 2 q (1/A)": 0.902}, None, {"peak 2 q (1/A)": float("nan")}]
    assert parameter_label("peak 2 area") == "peak 2 area (intensity × Å⁻¹)"
    assert located(parameter_label("peak 2 area"), rows) == "peak 2 (q ≈ 0.901 Å⁻¹) area (intensity × Å⁻¹)"
    assert located("chi2", rows) == "chi2" and located("peak 3 area", rows) == "peak 3 area"  # (no centre: as it is)
    # In Chinese the words are translated, the symbols and units kept.
    from src.gimap.app.presentation.i18n import apply_language, current_language
    from src.gimap.features.analyze.presentation.bindings.series_fit_results import peak_words

    before = current_language()
    apply_language("zh")
    try:
        assert peak_words(located(parameter_label("peak 2 area"), rows)) == "峰 2 (q ≈ 0.901 Å⁻¹) 面积 (强度 × Å⁻¹)"
        assert peak_words(parameter_label("peak 2 q (1/A)")) == "峰 2 q (Å⁻¹)"
        assert parameter_label("f sys low") == "Hermans f（换用其他设置时的最低值）" and peak_words("chi2") == "chi2"
        moving = [{"peak 1 q (1/A)": 0.06 - 0.04 * k / 99} for k in range(100)]
        assert peak_words(located(parameter_label("peak 1 d (A)"), moving)) == "峰 1 (q 0.022–0.058 Å⁻¹) d (Å)"
    finally:
        apply_language(before)


def test_a_moving_peak_is_named_by_the_span_of_its_centres_and_d_is_in_angstrom():
    """A peak whose centres move by more than a tenth (a correlation peak of a growing film) is not named by one q in
    the middle of its path; d is labelled in Å, not in the ASCII A of the table's key."""
    from src.gimap.features.analyze.presentation.bindings.series_fit_results import located, parameter_label

    moving = [{"peak 1 q (1/A)": 0.06 - 0.04 * k / 99} for k in range(100)]
    assert located(parameter_label("peak 1 d (A)"), moving) == "peak 1 (q 0.022–0.058 Å⁻¹) d (Å)"
    still = [{"peak 1 q (1/A)": 0.04 + 0.001 * (k % 3)} for k in range(100)]
    assert located(parameter_label("peak 1 d (A)"), still) == "peak 1 (q ≈ 0.041 Å⁻¹) d (Å)"


def test_noise_fits_do_not_make_a_still_peak_a_moving_one():
    from src.gimap.features.analyze.presentation.bindings.series_fit_results import located, parameter_label

    rows = [{"peak 1 q (1/A)": 0.050, "peak 1 area": 9.0, "peak 1 area err": 1.0} for _ in range(90)]
    rows += [{"peak 1 q (1/A)": 0.025, "peak 1 area": 0.3, "peak 1 area err": 0.4} for _ in range(10)]  # (weak)
    assert located(parameter_label("peak 1 d (A)"), rows) == "peak 1 (q ≈ 0.05 Å⁻¹) d (Å)"


def test_a_peak_weak_in_every_frame_keeps_its_place_in_its_name():
    from src.gimap.features.analyze.presentation.bindings.series_fit_results import located

    nan = float("nan")
    rows = [{"peak 1 q (1/A)": 0.05, "peak 1 area": 0.01, "peak 1 area err": 0.02},
            {"peak 1 q (1/A)": nan, "peak 1 area": nan, "peak 1 area err": nan}]
    assert located("peak 1 area", rows) == "peak 1 (q ≈ 0.05 Å⁻¹) area"

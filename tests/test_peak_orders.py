"""The widths of a series of orders (q_h = h q₁) in Fit Peaks in a Window: Williamson–Hall strain, paracrystal
disorder, or size alone, and when the two lines cannot be told apart. Curves are synthetic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.analyze.domain.peak_orders import (
    BOTH, PARACRYSTAL, SIZE_ONLY, WILLIAMSON_HALL, analyse_orders, harmonic_orders, integral_breadth,
)

Q1 = 2 * math.pi / 200.0  # (d = 20 nm)
L0 = 500.0  # Å


def _widths(beta, eta=0.5):
    fwhm = np.asarray(beta) / integral_breadth(1.0, eta)
    return fwhm, 0.01 * fwhm


def test_integral_breadth_is_the_area_over_the_height_of_the_fitted_shape() -> None:
    from src.gimap.features.analyze.domain.peak_fit import PSEUDO_VOIGT, shape

    assert integral_breadth(1.0, 0.0) == pytest.approx(1.0645, abs=1e-4)
    assert integral_breadth(1.0, 1.0) == pytest.approx(1.5708, abs=1e-4)
    for eta in (0.3, 0.5, 0.8):  # (unit area: 1 / height)
        assert integral_breadth(0.01, eta) == pytest.approx(1.0 / shape([0.5], 0.5, 0.01, eta, PSEUDO_VOIGT)[0])


def test_widths_that_grow_with_q_give_the_strain() -> None:
    h = np.arange(1, 6)
    fwhm, error = _widths(2 * math.pi / L0 + 2 * 0.01 * h * Q1)
    series = analyse_orders(h * Q1, np.full(5, 1e-5), fwhm, error, 0.5)
    assert series.verdict == WILLIAMSON_HALL and series.orders == (1, 2, 3, 4, 5)
    assert series.size(series.williamson_hall)[0] == pytest.approx(50.0, rel=1e-6)
    assert series.strain()[0] == pytest.approx(0.01, rel=1e-6)


def test_widths_that_grow_with_the_square_of_the_order_give_the_paracrystal_g() -> None:
    h = np.arange(1, 6)
    fwhm, error = _widths(2 * math.pi / L0 + math.pi ** 2 * 0.05 ** 2 * Q1 * h ** 2)
    series = analyse_orders(h * Q1, np.full(5, 1e-5), fwhm, error, 0.5)
    assert series.verdict == PARACRYSTAL
    assert series.disorder()[0] == pytest.approx(0.05, rel=1e-6)


def test_equal_widths_are_size_alone_and_three_orders_name_no_winner() -> None:
    h = np.arange(1, 5)
    fwhm, error = _widths(np.full(4, 2 * math.pi / L0), eta=0.0)
    series = analyse_orders(h * Q1, np.full(4, 1e-5), fwhm, error, 0.0)
    assert series.verdict == SIZE_ONLY and series.size_nm == pytest.approx(50.0, rel=1e-6)
    h = np.arange(1, 4)
    fwhm, error = _widths(2 * math.pi / L0 + 2 * 0.02 * h * Q1)
    assert analyse_orders(h * Q1, np.full(3, 1e-5), fwhm, error, 0.5).verdict == BOTH


def test_only_harmonic_orders_are_taken() -> None:
    assert harmonic_orders([0.1, 0.173, 0.2], [0.001] * 3) == ((), ())  # (√3 is no order; two orders, no series)
    assert harmonic_orders([0.1, 0.173, 0.2, 0.3], [0.001] * 4) == ((1, 2, 3), (0, 2, 3))
    assert harmonic_orders([0.104, 0.2, 0.3, 0.4], [0.0005] * 4) == ((), ())  # (4 % off at h = 1: not strict)
    assert harmonic_orders([0.1, 0.2, 0.3, 0.41], [0.0005] * 4) == ((1, 2, 3), (0, 1, 2))
    assert not analyse_orders([0.1, 0.173, 0.2], [0.001] * 3, [0.01] * 3, [0.001] * 3, 0.5).ok


def test_a_window_fit_of_four_orders_names_the_paracrystal_and_saves_it() -> None:
    from src.gimap.features.analyze.application.peak_window import WindowCurve, WindowSetup, fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_orders import order_series
    from src.gimap.features.analyze.presentation.peak_orders_text import orders_line

    q = np.linspace(0.015, 0.14, 1200)
    g, instrument = 0.08, 0.0005
    intensity = 20.0 + np.zeros_like(q)
    for h in range(1, 5):
        own = (2 * math.pi / L0 + math.pi ** 2 * g ** 2 * Q1 * h ** 2) / integral_breadth(1.0, 0.0)  # Gaussian
        width = math.hypot(own, instrument)
        intensity += 4000.0 / h ** 2 * np.exp(-4 * math.log(2) * (q - h * Q1) ** 2 / width ** 2)
    sigma = np.sqrt(intensity) / 10.0
    noisy = intensity + sigma * np.random.default_rng(4).standard_normal(q.size)
    curve = WindowCurve("horizontal", "I(q)", q, noisy, sigma, "film.tif")
    setup = WindowSetup((0.02, 0.135), seeds=tuple(h * Q1 for h in range(1, 5)), profile="gaussian",
                        instrument_fwhm=instrument, curve="horizontal")
    result = fit_peaks_in_window(curve, setup)
    series = order_series(result)
    assert series.verdict == PARACRYSTAL, (series.verdict, series.williamson_hall, series.paracrystal)
    assert series.disorder()[0] == pytest.approx(g, rel=0.1)
    assert series.size(series.paracrystal)[0] == pytest.approx(50.0, rel=0.15)
    line = orders_line(result)
    assert line.startswith("Widths of orders 1, 2, 3, 4 (d = 20 nm) grow with the square of the order (paracrystal)")
    assert "lower bound" not in line
    # L₀ (integral breadths, K = 1) need not lie near the L column (FWHM, K = 0.9): the line says which is which.
    assert line.endswith(" — L₀ is from integral breadths (area ÷ height) with K = 1, the L column from each FWHM with "
                         "K = 0.9: compare L₀ with L₀ only")
    assert result.record()["orders"]["verdict"] == PARACRYSTAL


def test_a_missing_order_keeps_the_others_in_their_place() -> None:
    h = np.array([1, 2, 4, 5])
    fwhm, error = _widths(2 * math.pi / L0 + 2 * 0.01 * h * Q1)
    series = analyse_orders(h * Q1, np.full(4, 1e-5), fwhm, error, 0.5)
    assert series.orders == (1, 2, 4, 5) and series.q1 == pytest.approx(Q1)
    assert series.verdict == WILLIAMSON_HALL and series.strain()[0] == pytest.approx(0.01, rel=1e-6)


def test_a_line_through_zero_leaves_the_size_not_determined() -> None:
    from src.gimap.features.analyze.domain.peak_orders import OrderSeries

    h = np.arange(1, 6)
    fwhm, error = _widths(2 * 0.02 * h * Q1)  # (strain alone: the intercept is zero)
    series = analyse_orders(h * Q1, np.full(5, 1e-5), fwhm, 0.05 * fwhm, 0.5)
    assert math.isnan(OrderSeries.size(series.williamson_hall)[0])
    assert series.strain()[0] == pytest.approx(0.02, rel=1e-6)


def test_widths_scattered_about_both_lines_name_neither() -> None:
    from src.gimap.features.analyze.domain.peak_orders import SCATTERED

    h = np.arange(1, 6)
    fwhm, error = _widths(2 * math.pi / L0 + 2 * 0.01 * h * Q1)
    fwhm = fwhm * np.array([1.0, 1.4, 0.8, 1.5, 1.2])
    series = analyse_orders(h * Q1, np.full(5, 1e-5), fwhm, 0.01 * fwhm, 0.5)
    assert series.verdict == SCATTERED


def test_a_peak_far_above_the_orders_is_not_an_order() -> None:
    assert harmonic_orders([0.1, 0.2, 0.3, 2.55], [0.0] * 4) == ((1, 2, 3), (0, 1, 2))  # (order 25.5: none)
    assert harmonic_orders([0.1, 0.2, 0.3, 0.88], [0.01] * 4) == ((1, 2, 3), (0, 1, 2))  # (8.8: beyond 0.12)


def test_without_the_footprint_a_ring_fit_says_strain_is_an_upper_bound() -> None:
    import types

    from src.gimap.features.analyze.application.peak_window_orders import orders_footprint, orders_record
    from src.gimap.features.analyze.domain.peak_orders import OrderSeries

    h = np.arange(1, 6)
    beta = 2 * math.pi / L0 + 2 * 0.01 * h * Q1
    fwhm = beta / integral_breadth(1.0, 0.0)
    rows = tuple(types.SimpleNamespace(q=k * Q1, q_err=1e-5, fwhm=w, fwhm_err=0.01 * w, note="", saturated=0)
                 for k, w in zip(h, fwhm))
    setup = types.SimpleNamespace(profile="gaussian", instrument_fwhm=0.0, footprint=types.SimpleNamespace(given=False))
    ring = types.SimpleNamespace(ok=True, rows=rows, setup=setup, fit=None, convolved="", lateral=False, grazing=True)
    series = analyse_orders(h * Q1, np.full(5, 1e-5), fwhm, 0.01 * fwhm, 0.0)
    assert "upper bounds" in orders_footprint(ring, series) and "Beam height" in orders_footprint(ring, series)
    assert len(orders_record(ring)["notes"]) == 2  # (the instrument's width and the footprint)
    transmission = types.SimpleNamespace(**{**vars(ring), "grazing": False})
    assert orders_footprint(transmission, series) == ""
    flat = np.full(5, 2 * math.pi / L0)
    size_only = analyse_orders(h * Q1, np.full(5, 1e-5), flat, 0.01 * flat, 0.0)
    assert "L₀ is a lower bound" in orders_footprint(ring, size_only)
    cut = types.SimpleNamespace(**{**vars(ring), "lateral": True})
    assert orders_footprint(cut, series) == "" and "lateral" in orders_record(cut)["L0_is"]
    removed = types.SimpleNamespace(**{**vars(ring), "convolved": "footprint and instrument"})
    assert orders_footprint(removed, series) == "" and "notes" not in orders_record(removed)
    assert orders_footprint(ring, OrderSeries()) == ""


def test_the_line_in_chinese_has_no_unit_after_not_determined() -> None:
    import types

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.presentation.peak_orders_text import orders_line

    h = np.arange(1, 6)
    fwhm = 2 * 0.02 * h * Q1 / integral_breadth(1.0, 0.0)
    rows = tuple(types.SimpleNamespace(q=k * Q1, q_err=1e-5, fwhm=w, fwhm_err=0.05 * w, note="", saturated=0)
                 for k, w in zip(h, fwhm))
    setup = types.SimpleNamespace(profile="gaussian", instrument_fwhm=0.001, footprint=types.SimpleNamespace(given=True))
    result = types.SimpleNamespace(ok=True, rows=rows, setup=setup, fit=None, convolved="footprint and instrument",
                                   lateral=False, grazing=True)
    apply_language("zh", [])
    try:
        line = orders_line(result)
    finally:
        apply_language("en", [])
    assert "未确定" in line and "未确定 nm" not in line and "Widths" not in line


def test_how_far_the_window_moves_a_peak_does_not_take_it_out_of_the_orders() -> None:
    from src.gimap.features.analyze.application.peak_window import WINDOW_SPREAD, doubts
    from src.gimap.features.analyze.domain.peak_window import AT_EDGE

    spread = WINDOW_SPREAD.format(axis="q", stat="0.00019", dq="0.00019", spacing="d", dd="0.12 Å")
    assert doubts(spread) == [] and doubts(f"{AT_EDGE}; {spread}") == [AT_EDGE] and doubts("") == []

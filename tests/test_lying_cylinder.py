"""Lying cylinders: the amplitude, the averages over the azimuth, the lengths and the radii, the shortcuts against
direct sums, the benchmark against BornAgain, the starting lengths of a fit and what the results say about L."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import j1

from src.gimap.features.fitting.domain import fit_engine as fe
from src.gimap.features.fitting.domain import fit_model as fm
from src.gimap.features.fitting.domain import lying_cylinder as lc
from src.gimap.features.fitting.domain.cut_model import sizes
from src.gimap.features.fitting.domain.substrates import Substrate
from src.gimap.features.fitting.domain.vertical_cut import VerticalCut
from src.gimap.features.fitting.domain.vertical_cut import component_term as vertical_term

REFERENCE = Path(__file__).parent / "data" / "lying_cylinder_bornagain_reference.json"
PATHS = ((1 + 0j, 0.578), (0.04 + 0.0j, -0.262), (0.85 - 0.13j, 0.262), (0.03 - 0.005j, -0.578))
"""Four paths of a horizontal cut at the Yoneda angle of Si (coefficients rounded)."""


def _direct(q, terms, radii, weights, length, length_spread, nodes=4000):
    """P̂ and C by direct sums: midpoints in θ, every radius, the length average of ``axial_factors``."""
    theta = (np.arange(nodes) + 0.5) * (0.5 * math.pi) / nodes
    v2 = weights * radii**lc.POWER
    form, coherent = np.empty(q.size), np.empty(q.size)
    for k, value in enumerate(q):
        second, first = lc.axial_factors(0.5 * value * np.sin(theta), length, length_spread)
        total = 0
        for c, z in terms:
            t = radii[:, None] * np.hypot(value * np.cos(theta), z)[None, :]
            disc = np.where(t > 1e-8, 2 * j1(t) / np.where(t > 1e-8, t, 1.0), 1.0)
            total = total + c * disc * np.exp(-1j * z * radii[:, None])
        form[k] = v2 @ (np.abs(total) ** 2 @ second) / nodes / v2.sum()
        mean = (weights * radii**2) @ (total @ first) / nodes
        coherent[k] = abs(mean) ** 2 / v2.sum()
    return form, coherent


def test_the_amplitude_meets_its_exact_limits():
    q = np.linspace(0.0, 3.0, 61)
    for wave in (0.0, 0.3, -0.6):
        re, im = lc.amplitude(q, wave, 4.0, 30.0, 0.0)  # the axis across q: the disc of the cross-section
        disc = lc.disc_ratio(4.0 * np.hypot(q, wave))
        assert re == pytest.approx(disc * math.cos(wave * 4.0), abs=1e-15)
        assert im == pytest.approx(-disc * math.sin(wave * 4.0), abs=1e-15)
    re, im = lc.amplitude(q, 0.0, 4.0, 30.0, 0.5 * math.pi)  # the axis along q: the rod's length only
    assert re == pytest.approx(np.sinc(q * 15.0 / math.pi), abs=1e-15) and np.all(im == 0)
    assert [float(v) for v in lc.amplitude(0.0, 0.0, 4.0, 30.0, 0.7)] == [1.0, 0.0]
    theta = np.linspace(0.0, 0.5 * math.pi, 37)[:, None]
    re, im = lc.amplitude(q[None, :], 0.4, 4.0, 30.0, theta)
    assert np.all(np.hypot(re, im) <= 1.0 + 1e-15)
    assert lc.disc_ratio(np.array([0.0, 1e-4, 1.0]))[[0, 1]] == pytest.approx([1.0, 1.0 - 1.25e-9], rel=1e-15)
    assert lc.disc_ratio(1.0) == pytest.approx(2 * j1(1.0), rel=1e-15)


@pytest.mark.parametrize("spread", [0.0, 0.2, 0.45])
def test_the_length_average_is_that_of_gaussian_lengths(spread):
    length = 30.0
    a = np.array([0.0, 1e-6, 1e-3, 0.02, 0.1, 0.4, 1.3])
    second, first = lc.axial_factors(a, length, spread)
    if spread == 0.0:
        assert second == pytest.approx(np.sinc(a * length / math.pi) ** 2, abs=1e-15)
        assert first == pytest.approx(np.sinc(a * length / math.pi), abs=1e-15)
        return
    s = spread * length
    ell = np.linspace(-8 * s, 8 * s, 200001) + length
    gauss = np.exp(-0.5 * ((ell - length) / s) ** 2)
    norm, mean2 = np.trapz(gauss, ell), np.trapz(gauss * ell**2, ell)
    positive = ell > 0
    folded = (gauss + np.interp(-ell, ell, gauss, left=0.0, right=0.0)) * positive
    below = 0.5 * math.erfc(1 / (spread * math.sqrt(2)))  # the share of negative lengths folded onto positive ones
    for k, value in enumerate(a):
        axial = np.sin(value * ell) / value if value > 0 else ell  # ℓ sinc(aℓ)
        # ℓ² sinc²(aℓ) is even: S₂ is the same for the Gaussian and for the Gaussian folded at 0
        assert second[k] == pytest.approx(np.trapz(gauss * axial**2, ell) / mean2, rel=1e-9, abs=1e-12)
        assert second[k] == pytest.approx(np.trapz(folded * axial**2, ell) / mean2, rel=1e-9, abs=1e-12)
        unfolded = np.trapz(gauss * axial, ell) / math.sqrt(norm * mean2)
        assert first[k] == pytest.approx(unfolded, rel=1e-9, abs=1e-12)
        exact = np.trapz(folded * axial, ell) / math.sqrt(norm * mean2)
        assert abs(first[k] - exact) <= 2.5 * below + 1e-9  # S₁ is that of the Gaussian, not folded
    assert np.all(np.diff(second[:3]) <= 0) and second[0] == 1.0  # the series below aW = 10⁻³ joins smoothly


def test_one_rod_in_the_effective_interface_is_the_textbook_average():
    q = np.array([0.005, 0.05, 0.2, 0.7, 1.5, 3.0])
    form, coherent = lc.horizontal_averages(q, ((1 + 0j, 0.0),), "number_gauss", 4.0, 0.0, 40.0, 0.0, True)
    direct = _direct(q, ((1 + 0j, 0.0),), np.array([4.0]), np.array([1.0]), 40.0, 0.0, nodes=40000)
    assert form[0] == pytest.approx(direct[0], rel=2e-6) and coherent[0] == pytest.approx(direct[1], rel=2e-6)
    assert form[0, 0] == pytest.approx(1.0, abs=2e-3)
    # Between 2π/L and 1/R rods of random azimuth in the plane scatter as 2/(qL) (π/(qL) for random orientation)
    q = np.geomspace(0.3, 1.2, 5)
    mid = lc.horizontal_averages(q, ((1 + 0j, 0.0),), "number_gauss", 0.1, 0.0, 400.0, 0.0, False)[0][0]
    assert q * mid == pytest.approx(2.0 / 400.0, rel=0.01)


def _reference_rule(law, radius, spread, q_top):
    periods = q_top * float(sizes.extent(law, radius, spread, lc.POWER)[0]) / math.pi
    panels = int(np.clip(math.ceil(3 * periods), 8, 8192))
    radii, weights = sizes.nodes(law, radius, spread, power=lc.POWER, panels=panels)
    return radii[0], weights[0]


@pytest.mark.parametrize("law, radius, spread, length, length_spread",
                         [("gaussian", 4.0, 0.2, 30.0, 0.2), ("lognormal_median", 3.0, 0.35, 80.0, 0.0)])
def test_the_table_in_u_agrees_with_a_direct_sum(law, radius, spread, length, length_spread):
    q = np.linspace(0.01, 2.2, 24)
    fast = lc._horizontal_exact(q, PATHS, law, radius, spread, length, length_spread, True)
    radii, weights = _reference_rule(law, radius, spread, math.hypot(q.max(), 0.578))
    direct = _direct(q, PATHS, radii, weights, length, length_spread)
    assert np.max(np.abs(fast[0][0] - direct[0]) / direct[0]) < 2e-5
    assert np.max(np.abs(fast[1][0] - direct[1]) / direct[0]) < 2e-5
    smooth = lc.horizontal_averages(q, PATHS, law, radius, spread, length, length_spread, True)
    assert np.max(np.abs(smooth[0] - fast[0]) / fast[0]) < 2e-5  # with the interpolated tail


def test_radii_left_out_at_large_u_change_little_and_shrink_the_table(monkeypatch):
    q = np.linspace(0.02, 2.0, 120)
    cells = []
    original = lc._cross_sections

    def counted(u, terms, radii, weights, coherent):
        cells.append(u.size * radii.size)
        return original(u, terms, radii, weights, coherent)

    monkeypatch.setattr(lc, "_cross_sections", counted)
    fast = lc._horizontal_exact(q, PATHS, "lognormal_median", 4.0, 0.45, 60.0, 0.2, True)
    pruned, cells[:] = sum(cells), []
    monkeypatch.setattr(lc, "TAIL", 0.0)  # every radius at every u
    full = lc._horizontal_exact(q, PATHS, "lognormal_median", 4.0, 0.45, 60.0, 0.2, True)
    assert pruned < 0.5 * sum(cells)
    assert np.max(np.abs(fast[0] - full[0]) / full[0]) < 1e-7
    assert np.max(np.abs(fast[1] - full[1]) / full[0]) < 1e-7
    assert lc.disc_bound(np.array([0.0, 1.0, 9.0])) == pytest.approx([1.0, 1.0, 1.66 / 27])


def test_long_rods_take_panels_of_a_fixed_rule_and_agree_with_a_finer_one(monkeypatch):
    theta, w = lc.theta_rule(0.0, 1e-3, 30.0)  # q L ≪ 1: the whole quarter at once
    assert w.sum() == pytest.approx(1.0) and 0.0 < theta.min() and theta.max() < 0.5 * math.pi
    q = np.linspace(0.02, 2.0, 120)
    for spread in (0.2, 0.0):  # the longest rods of L's range, at the largest q of a GISAXS cut
        theta, w = lc.theta_rule(q[-48], q[-1], 5000.0, spread)
        assert w.sum() == pytest.approx(1.0) and theta.size < (400 if spread else 16_000)
        fast = lc._horizontal_exact(q, PATHS, "gaussian", 4.0, 0.1, 5000.0, spread, True)
        with monkeypatch.context() as patch:  # four times the panels, no damped region
            patch.setattr(lc, "PER_PANEL", 0.5)
            patch.setattr(lc, "WAVES_PER_PANEL", 1.0)
            patch.setattr(lc, "DAMPED", math.inf)
            fine = lc._horizontal_exact(q, PATHS, "gaussian", 4.0, 0.1, 5000.0, spread, True)
        assert np.all(np.isfinite(fast[0])) and np.all(fast[0] > 0)
        assert np.max(np.abs(fast[0] - fine[0]) / fine[0]) < 1e-9
        assert np.max(np.abs(fast[1] - fine[1]) / fine[0]) < 1e-9


def test_a_vertical_cut_is_the_horizontal_cut_at_its_own_paths():
    cut = VerticalCut(0.3, 0.1045, 0.4, 7.6e-6, 1.7e-7)
    qz = np.linspace(0.45, 1.6, 60)
    coefficients, wave = cut.paths(qz)
    form, coherent = lc.vertical_averages(0.3, coefficients, wave, "gaussian", 4.0, 0.2, 40.0, 0.2, True)
    for point in (0, 23, 59):
        terms = tuple(zip(coefficients[:, point], wave[:, point]))
        one, one_c = lc._horizontal_exact(np.array([0.3]), terms, "gaussian", 4.0, 0.2, 40.0, 0.2, True)
        assert form[point] == pytest.approx(one[0, 0], rel=2e-5)
        assert coherent[point] == pytest.approx(one_c[0, 0], rel=2e-5)
    values = {"R": 4.0, "sigma_R": 0.2, "L": 40.0, "sigma_L": 0.2}
    term = vertical_term("lying_cylinder", "gaussian", "paracrystal", "lma", False, values, qz, cut)
    assert term == pytest.approx(form, rel=1e-12)


def _deviation(ours, reference):
    """(largest |Δ| over the largest intensity, median relative deviation) after one scale, as for hemispheroids."""
    ours = ours * np.exp(np.median(np.log(reference / ours)))
    return np.max(np.abs(ours - reference)) / reference.max(), np.median(np.abs(ours / reference - 1.0))


def test_fittings_lying_cylinders_agree_with_bornagain():
    data = json.loads(REFERENCE.read_text(encoding="utf-8"))
    si = Substrate("Si")
    wavelength, alpha_i = data["wavelength_nm"], data["alpha_i_deg"]
    assert (si.optical(wavelength)) == pytest.approx((data["delta"], data["beta"]), rel=1e-12)
    for case in data["cases"]:
        reference = np.asarray(case["intensity"], float)
        if case["cut"] == "horizontal":
            keep = np.asarray(case["q"], float) <= 2.5
            reference = reference[keep]
            component = fm.new_component("lying_cylinder", radius=case["radius"], structure=False, law="number_gauss")
            model = fm.FitModel((component,), substrate=si).with_values({
                (0, "sigma_R"): 0.0, (0, "L"): case["length"], (0, "sigma_L"): case["length_spread"],
                ("globals", "alpha_i"): alpha_i, ("globals", "alpha_f"): case["alpha_f_deg"],
                ("globals", "wavelength"): wavelength})
            ours = fm.evaluate(model, np.asarray(case["q"], float)[keep])
        else:
            k = 2 * math.pi / wavelength
            alpha = np.asarray(case["alpha_f_deg"], float)
            qz = k * (math.sin(math.radians(alpha_i)) + np.sin(np.radians(alpha)))
            ours = np.empty(alpha.size)
            for point, q_par in enumerate(case["q_parallel"]):
                cut = VerticalCut(q_par, wavelength, alpha_i, data["delta"], data["beta"])
                ours[point] = lc.vertical_averages(q_par, *cut.paths(qz[point:point + 1]), "number_gauss",
                                                   case["radius"], 0.0, case["length"], case["length_spread"],
                                                   False)[0][0]
        largest, median = _deviation(ours, reference)
        assert largest < 3e-4 and median < 1.5e-3, case  # the phase e^{+iQR} instead: 1.3 · 10⁻³ and more


def _rod_model(radius, length, spread=0.1):
    component = fm.new_component("lying_cylinder", radius=radius, structure=False)
    return fm.FitModel((component,)).with_values({(0, "L"): length, (0, "sigma_R"): spread})


def test_refine_also_starts_from_the_lengths_that_compare_best():
    q = np.geomspace(0.1, 2.0, 160)
    clean = fm.evaluate(_rod_model(4.0, 30.0), q)
    rng = np.random.default_rng(1)
    counts = rng.poisson(clean / clean.max() * 1e5).astype(float) + rng.poisson(5.0, q.size)
    data = fe.FitData.prepare(q, counts, np.sqrt(np.maximum(counts, 1.0)), weighting="file")
    start = _rod_model(5.0, 50.0, 0.2).with_values({("globals", "background"): 3.0})
    assert fe.shape_grid(start, (0, "L")) == pytest.approx([5.0 * f for f in fe.LENGTH_STARTS])
    found = fe.shape_starts(start, data)
    assert 1 <= len(found) <= fe.START_FITS and all(path == (0, "L") for path, _v in found)
    result = fe.fit(start, data)
    assert result.starts[:len(found)] == found and result.chi2_reduced < 1.5
    length, error = result.model.get((0, "L")).value, result.errors[(0, "L")]
    assert length == pytest.approx(30.0, abs=3 * error + 1.0) and error < 3.0
    assert result.model.get((0, "R")).value == pytest.approx(4.0, abs=0.1)
    held = start.with_parameter((0, "L"), free=False)
    assert fe.shape_starts(held, data) == ()


def test_lengths_are_compared_again_at_the_values_of_the_first_refinement():
    q = np.geomspace(0.1, 2.0, 200)
    clean = fm.evaluate(_rod_model(4.0, 50.0), q)
    rng = np.random.default_rng(2)
    counts = rng.poisson(clean / clean.max() * 1e3).astype(float) + rng.poisson(0.05, q.size)
    data = fe.FitData.prepare(q, counts, np.sqrt(np.maximum(counts, 1.0)), weighting="file")
    start = _rod_model(5.0, 50.0, 0.2).with_values({("globals", "background"): 0.03})
    first = fe.shape_starts(start, data)
    assert max(value for _path, value in first) < 20.0  # at a radius 25 % off, short rods compare best
    result = fe.fit(start, data)
    length, error = result.model.get((0, "L")).value, result.errors[(0, "L")]
    assert len(result.starts) > len(first) and result.chi2_reduced < 1.0  # not the short rods' 1.15
    assert length == pytest.approx(50.0, abs=2 * error) and error < 25.0


def test_a_length_the_curve_does_not_show_says_so_and_points_to_a_lower_limit():
    from src.gimap.features.fitting.application.fit_uncertainty import rod_lengths
    from src.gimap.features.fitting.presentation.single.results import (ROD_LENGTH_BEYOND, ROD_LENGTH_LOOSE,
                                                                        ROD_LENGTH_OPEN, length_cells, length_lines)

    model = _rod_model(4.0, 400.0)
    result = SimpleNamespace(errors={(0, "L"): 260.0, (0, "R"): 0.02}, at_bounds=())
    [(index, length, sigma, determined, longest)] = rod_lengths(model, result, 0.1)
    assert (index, length, sigma, determined) == (0, 400.0, 260.0, False) and longest == pytest.approx(62.83, rel=1e-3)
    [line] = length_lines(rod_lengths(model, result, 0.1))
    assert line == ROD_LENGTH_OPEN.format(n=1, limit="62.8", q="0.1")
    [entry] = rod_lengths(model, result, 0.1)  # the table says so first, not the number
    assert length_cells(entry, "400 nm", "± 260", "") == ("not determined (longer than ~62.8 nm)", "⚠", line)
    assert length_cells(entry, "400 nm", "± 260", "", 338.4)[0] == "not determined (> 338 nm, χ² profile)"
    assert length_cells(entry, "400 nm", "± 260", "", 1234.0)[0] == "not determined (> 1234 nm, χ² profile)"
    result.errors[(0, "L")] = float("nan")
    assert not rod_lengths(model, result, 0.1)[0][3]
    result.errors[(0, "L")] = 4.0  # settled, but beyond 2π/q_min: a caution, not "not determined"
    [line] = length_lines(rod_lengths(model, result, 0.1))
    assert line == ROD_LENGTH_BEYOND.format(n=1, value="400.0 ± 4.0", limit="62.8")
    assert length_cells(rod_lengths(model, result, 0.1)[0], "400.0 nm", "± 4.0", "") == ("400.0 nm", "± 4.0 ⚠", line)
    result.at_bounds = ((0, "L"),)
    assert not rod_lengths(model, result, 0.1)[0][3]
    short = SimpleNamespace(errors={(0, "L"): 8.0}, at_bounds=())  # short and loose: not a matter of low q
    [line] = length_lines(rod_lengths(_rod_model(4.0, 15.0), short, 0.1))
    assert line == ROD_LENGTH_LOOSE.format(n=1, value="15.0 ± 8.0")
    assert length_cells(rod_lengths(_rod_model(4.0, 15.0), short, 0.1)[0], "15 nm", "± 8", "")[0] == \
        "not determined (15.0 ± 8.0 nm)"
    within = SimpleNamespace(errors={(0, "L"): 1.0}, at_bounds=())
    assert length_lines(rod_lengths(_rod_model(4.0, 30.0), within, 0.1)) == []  # nothing to say
    assert rod_lengths(_rod_model(4.0, 30.0), SimpleNamespace(errors={}, at_bounds=()), 0.1) == []  # L held


def test_a_length_says_which_spread_of_lengths_it_assumes_and_when_the_curve_can_fit_it():
    from src.gimap.features.fitting.application.fit_uncertainty import rod_lengths
    from src.gimap.features.fitting.presentation.single.results import ROD_SPREAD_FREE, ROD_SPREAD_HELD, spread_lines

    result = SimpleNamespace(errors={(0, "L"): 0.5}, at_bounds=())
    short, long = _rod_model(4.0, 20.0), _rod_model(4.0, 40.0)
    assert spread_lines(short, rod_lengths(short, result, 0.1)) == [ROD_SPREAD_FREE.format(n=1, spread="0.2",
                                                                                           reach="2")]
    assert spread_lines(long, rod_lengths(long, result, 0.1)) == [ROD_SPREAD_HELD.format(n=1, spread="0.2", reach="4")]
    assert spread_lines(short, [(0, 20.0, 0.5, True, float("inf"))]) == [ROD_SPREAD_HELD.format(n=1, spread="0.2",
                                                                                                reach="inf")]
    freed = long.with_parameter((0, "sigma_L"), free=True)
    assert spread_lines(freed, rod_lengths(freed, result, 0.1)) == []  # fitted: nothing assumed
    loose = SimpleNamespace(errors={(0, "L"): 30.0}, at_bounds=())
    assert spread_lines(long, rod_lengths(long, loose, 0.1)) == []  # not determined: its own line says so


def test_the_results_give_the_thickness_2r_of_cylinders_with_its_error():
    from src.gimap.features.fitting.presentation.single import results

    model = fm.FitModel((fm.new_component("lying_cylinder", radius=4.01, structure=False),
                         fm.new_component("sphere", radius=3.0, structure=False)))
    fit = SimpleNamespace(errors={(0, "R"): 0.011})
    page = SimpleNamespace(session=SimpleNamespace(model=model, result=fit, result_is_current=lambda: True))
    assert results.FitResultsMixin._thickness_lines(page) == [results.THICKNESS.format(values="1: 8.020 ± 0.022 nm")]
    page.session.result_is_current = lambda: False  # no current fit: the value alone, its zeros kept
    page.session.model = model.with_values({(0, "R"): 5.0})
    assert results.FitResultsMixin._thickness_lines(page) == [results.THICKNESS.format(values="1: 10.0 nm")]
    assert results._three(5.0) == "5.00" and results._three(123.4) == "123" and results._three(0.0123) == "0.0123"


def test_a_random_cylinders_length_carries_over_and_lying_cylinders_save_and_load():
    from tests.test_fit_page import _page

    page = _page()
    try:
        rod = fm.new_component("cylinder", radius=3.0)
        rod = replace(rod, params={**rod.params, "h": replace(rod.params["h"], value=45.0)})
        page.set_model(fm.FitModel((rod,)))
        page.model_editor.set_family(0, "lying_cylinder")
        component = page.model_editor.model.components[0]
        assert component.family == "lying_cylinder" and component.value("L") == pytest.approx(45.0)
        assert component.value("R") == pytest.approx(3.0) and component.value("sigma_L") == pytest.approx(0.2)
        assert not component.params["sigma_L"].free  # held unless the user frees it
        page.set_model(fm.FitModel((fm.new_component("sphere", radius=30.0),)))
        page.model_editor.set_family(0, "lying_cylinder")  # no height to carry: a rod, not a disc
        assert page.model_editor.model.components[0].value("L") == pytest.approx(120.0)
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QComboBox

        combo = page.model_editor.findChild(QComboBox, "fitFamily_0")  # the cylinders differ by orientation only
        assert "flat on the substrate" in combo.toolTip()
        tips = {combo.itemData(i): combo.itemData(i, Qt.ToolTipRole) or "" for i in range(combo.count())}
        assert "every orientation" in tips["cylinder"] and "upright" in tips["vertical_cylinder"]
        assert "Predict parameters does not propose" in tips["lying_cylinder"]
    finally:
        page.dispose()
    again = fm.model_from_dict(fm.model_to_dict(_rod_model(4.0, 30.0).with_values({(0, "sigma_L"): 0.3})))
    assert again.components[0].family == "lying_cylinder" and again.get((0, "sigma_L")).value == pytest.approx(0.3)
    assert fm.FAMILIES["lying_cylinder"][0] == "Lying cylinder" and "lying_cylinder" not in fm.NETWORK_FAMILIES

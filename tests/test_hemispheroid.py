"""Hemispheroids on the substrate in Fitting: the amplitude and its exact limits, the size averages and their
shortcuts, the comparison with BornAgain, fitting the height, and the Model step."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtWidgets import QComboBox, QLabel

from src.gimap.features.fitting.domain import fit_engine as fe
from src.gimap.features.fitting.domain import fit_model as fm
from src.gimap.features.fitting.domain import hemispheroid as hs
from src.gimap.features.fitting.domain.cut_model import sizes
from src.gimap.features.fitting.domain.cut_model.shapes import sphere_amplitude
from src.gimap.features.fitting.domain.substrates import Substrate
from src.gimap.features.fitting.domain.vertical_cut import VerticalCut
from src.gimap.features.fitting.domain.vertical_cut import component_term as vertical_term

REFERENCE = Path(__file__).parent / "data" / "hemispheroid_bornagain_reference.json"
PATHS = ((1 + 0j, 0.577), (0.05 + 0.02j, 0.262), (0.7 - 0.3j, -0.262), (0.04 + 0.01j, -0.577))
"""Four paths of a horizontal cut at the Yoneda angle of Si (coefficients rounded)."""


def test_the_amplitude_meets_its_exact_limits():
    x = np.linspace(0.0, 60.0, 241)
    for y in (0.0, 0.7, 6.0, -6.0, 40.0):
        real, imag = hs.amplitude(x, y)
        assert real == pytest.approx(sphere_amplitude(np.hypot(x, y)), abs=1e-13)  # the whole spheroid
        assert imag == pytest.approx(hs.amplitude(x, y, nodes=600)[1], abs=1e-11)  # the rule has converged
        assert -hs.amplitude(x, -y)[1] == pytest.approx(imag, abs=1e-15)  # A(q, −Q) = conj A(q, Q)
    b = np.array([0.3, 2.0, 7.0, 25.0])
    # At q = 0: Im A = −(3/2) ∫₀¹ sin(b u)(1 − u²) du in closed form.
    closed = -1.5 * ((1 - np.cos(b)) / b + np.cos(b) / b - (2 / b) * (np.sin(b) / b + (np.cos(b) - 1) / b**2))
    assert hs.amplitude(0.0, b)[1] == pytest.approx(closed, abs=1e-13)
    assert hs.amplitude(0.0, 1e-3)[1] == pytest.approx(-3e-3 / 8, rel=1e-5)  # the centroid at 3H/8
    assert hs.amplitude(0.0, 0.0)[0] == pytest.approx(1.0)
    # A flat island keeps the lens profile of a hemisphere: f(qR) as a → 0, not the disc 2 J₁(x)/x.
    assert hs.amplitude(x, 1e-7)[0] == pytest.approx(sphere_amplitude(x), abs=1e-12)


def test_the_bound_bounds_the_amplitude_and_does_not_rise_with_q():
    x = np.linspace(0.0, 400.0, 801)[:, None]
    y = np.array([0.0, 0.01, 0.5, 3.0, 20.0, 80.0, 300.0, -40.0])[None, :]
    real, imag = hs.amplitude(x, y)
    bound = hs.amplitude_bound(x, y)
    assert np.all(np.hypot(real, imag) <= bound * (1 + 1e-12))
    assert np.all(np.diff(bound, axis=0) <= 1e-15)


def test_in_the_effective_interface_a_hemispheroid_is_a_sphere_of_the_same_radius():
    q = np.geomspace(0.01, 2.0, 120)
    flat = hs.horizontal_averages(q, ((1 + 0j, 0.0),), "gaussian", 5.0, 0.15, 0.4, True)
    tall = hs.horizontal_averages(q, ((1 + 0j, 0.0),), "gaussian", 5.0, 0.15, 2.0, True)
    assert flat[0] == pytest.approx(tall[0], rel=1e-14) and flat[1] == pytest.approx(tall[1], rel=1e-14)
    sphere = fm.component_form(fm.new_component("sphere", radius=5.0, structure=False), q)
    island = fm.component_form(fm.new_component("hemispheroid", radius=5.0, structure=False), q)
    assert island == pytest.approx(sphere, rel=2e-4)


def _reference_rule(law, radius, spread, q_top):
    periods = q_top * float(sizes.extent(law, radius, spread, hs.POWER)[0]) / math.pi
    panels = int(np.clip(math.ceil(2 * periods), 4, 8192))
    radii, weights = sizes.nodes(law, radius, spread, power=hs.POWER, panels=panels)
    return radii[0], weights[0]


@pytest.mark.parametrize("law, radius, spread, aspect",
                         [("gaussian", 4.0, 0.2, 0.6), ("lognormal_median", 4.0, 0.45, 0.5)])
def test_the_shortcuts_of_the_size_average_agree_with_a_finer_full_one(monkeypatch, law, radius, spread, aspect):
    q = np.linspace(0.002, 1.6, 260)
    fast = hs.horizontal_averages(q, PATHS, law, radius, spread, aspect, True)
    with monkeypatch.context() as patch:  # twice the rules in R and u, no radius left out, nothing interpolated
        patch.setattr(hs, "_radii", _reference_rule)
        patch.setattr(hs, "NODES_PER_UNIT", 1.2)
        patch.setattr(hs, "NODES_BASE", 40)
        patch.setattr(hs, "TAIL", 0.0)
        patch.setattr(hs.smooth_tail, "SMOOTH", math.inf)
        full = hs.horizontal_averages(q, PATHS, law, radius, spread, aspect, True)
    assert np.max(np.abs(fast[0] - full[0]) / full[0]) < 2e-5
    assert np.max(np.abs(fast[1] - full[1]) / full[0]) < 2e-5
    if law == "lognormal_median":
        assert hs.smooth_from(law, radius, spread) < q.max()  # the interpolation was used


def test_a_vertical_cut_is_the_horizontal_cut_at_its_own_paths():
    cut = VerticalCut(0.3, 0.1045, 0.4, 7.6e-6, 1.7e-7)
    qz = np.linspace(0.45, 1.6, 90)
    coefficients, wave = cut.paths(qz)
    form, coherent = hs.vertical_averages(0.3, coefficients, wave, "gaussian", 6.0, 0.2, 0.6, True)
    for point in (0, 37, 89):
        terms = tuple(zip(coefficients[:, point], wave[:, point]))
        one, one_c = hs.horizontal_averages(np.array([0.3]), terms, "gaussian", 6.0, 0.2, 0.6, True)
        assert form[point] == pytest.approx(one[0, 0], rel=1e-5)
        assert coherent[point] == pytest.approx(one_c[0, 0], rel=1e-5)
    values = {"R": 6.0, "sigma_R": 0.2, "aspect": 0.6}
    term = vertical_term("hemispheroid", "gaussian", "paracrystal", "lma", False, values, qz, cut)
    assert term == pytest.approx(form, rel=1e-12)


def test_a_cut_that_ends_where_the_interpolation_would_start_is_computed_point_by_point():
    law, radius, spread = "lognormal_median", 4.0, 0.45
    start = hs.smooth_from(law, radius, spread)
    for top in (start, 1.01 * start):  # 40 points at the end: an interpolation over no range would fail
        q = np.concatenate([np.linspace(0.01, 0.9 * start, 50), np.full(40, top)])
        fast = hs.horizontal_averages(q, PATHS, law, radius, spread, 0.5, True)
        exact = hs._horizontal_exact(q, PATHS, law, radius, spread, 0.5, True)
        assert np.all(np.isfinite(fast[0])) and fast[0] == pytest.approx(exact[0], rel=1e-14)


def test_radii_left_out_take_few_rounds_and_a_radius_of_zero_weight_changes_nothing():
    radii = np.linspace(1.0, 20.0, 600)
    weights = np.exp(-0.5 * ((radii - 6.0) / 1.5) ** 2)
    weights[::7] = 0.0
    q = np.linspace(1.2, 2.0, 48)
    heights = 0.5 * radii
    rounds = []

    def amplitude_of(subset):
        rounds.append(subset.size)
        nodes = hs.node_count(q.max() * radii[subset].max(), 0.577 * heights[subset].max())
        return hs._path_amplitudes(q[None, :] * radii[subset, None], heights[subset], PATHS, nodes)

    bound = hs._paths_bound(q.min() * radii, heights, [c for c, _z in PATHS], [z for _c, z in PATHS])
    rows, re, im = hs._kept(radii, weights, bound.reshape(-1, 1), amplitude_of, True)
    norm = float(np.sum(weights * radii ** hs.POWER))
    form, coherent = hs._sums(radii[rows], weights[rows], re, im, True, norm)
    every = np.arange(radii.size)
    full_re, full_im = hs._path_amplitudes(q[None, :] * radii[:, None], heights, PATHS,
                                           hs.node_count(q.max() * radii.max(), 0.577 * heights.max()))
    full, full_c = hs._sums(radii[every], weights, full_re, full_im, True)
    assert np.all(np.isfinite(form)) and rows.size < radii.size  # some radii were left out
    assert np.all(np.abs(form - full) <= hs.TAIL * full) and np.all(np.abs(coherent - full_c) <= hs.TAIL * full)
    assert len(rounds) <= 3


def _deviation(ours, reference):
    """(largest |Δ| over the largest intensity, median relative deviation) after one scale. Near the deep minima a
    shift of the pixel q by 10⁻³ moves the relative deviation by several per cent, so the largest is taken against the
    curve's maximum."""
    ours = ours * np.exp(np.median(np.log(reference / ours)))
    return np.max(np.abs(ours - reference)) / reference.max(), np.median(np.abs(ours / reference - 1.0))


def test_fittings_hemispheroids_agree_with_bornagain():
    data = json.loads(REFERENCE.read_text(encoding="utf-8"))
    si = Substrate("Si")
    wavelength, alpha_i = data["wavelength_nm"], data["alpha_i_deg"]
    assert (si.optical(wavelength)) == pytest.approx((data["delta"], data["beta"]), rel=1e-12)
    for case in data["cases"]:
        reference = np.asarray(case["intensity"], float)
        if case["cut"] == "horizontal":
            keep = np.asarray(case["q"], float) <= 2.5
            reference = reference[keep]
            component = fm.new_component("hemispheroid", radius=case["radius"], structure=False, law="number_gauss")
            model = fm.FitModel((component,), substrate=si).with_values({
                (0, "sigma_R"): 0.0, (0, "aspect"): case["aspect"], ("globals", "alpha_i"): alpha_i,
                ("globals", "alpha_f"): case["alpha_f_deg"], ("globals", "wavelength"): wavelength})
            ours = fm.evaluate(model, np.asarray(case["q"], float)[keep])
        else:
            k = 2 * math.pi / wavelength
            alpha = np.asarray(case["alpha_f_deg"], float)
            qz = k * (math.sin(math.radians(alpha_i)) + np.sin(np.radians(alpha)))
            ours = np.empty(alpha.size)
            for point, q_par in enumerate(case["q_parallel"]):
                cut = VerticalCut(q_par, wavelength, alpha_i, data["delta"], data["beta"])
                ours[point] = hs.vertical_averages(q_par, *cut.paths(qz[point:point + 1]), "number_gauss",
                                                   case["radius"], 0.0, case["aspect"], False)[0][0]
        largest, median = _deviation(ours, reference)
        assert largest < 5e-4 and median < 3e-3, case  # a phase of the wrong sign: 7 · 10⁻³ and more


def _island_model(radius, aspect, spread, substrate):
    component = fm.new_component("hemispheroid", radius=radius, structure=True, distance=20.0)
    return fm.FitModel((component,), substrate=substrate).with_values({
        (0, "sigma_R"): spread, (0, "aspect"): aspect, ("globals", "alpha_i"): 0.4,
        ("globals", "alpha_f"): Substrate("Si").critical_angle_deg(0.1045), ("globals", "wavelength"): 0.1045})


def test_one_horizontal_cut_on_a_known_substrate_gives_the_height():
    si = Substrate("Si")
    q = np.linspace(0.04, 2.0, 220)
    rng = np.random.default_rng(3)
    clean = fm.evaluate(_island_model(6.0, 0.6, 0.15, si), q)
    counts = rng.poisson(clean / clean.max() * 1e5).astype(float)
    data = fe.FitData.prepare(q, counts, np.sqrt(np.maximum(counts, 1.0)), weighting="file")
    start = _island_model(6.9, 1.0, 0.2, si).with_values({(0, "D"): 18.0})
    result = fe.fit(start, data)
    assert result.model.get((0, "R")).value == pytest.approx(6.0, abs=3 * result.errors[(0, "R")] + 0.02)
    assert result.model.get((0, "aspect")).value == pytest.approx(0.6, abs=3 * result.errors[(0, "aspect")] + 0.01)
    assert result.errors[(0, "aspect")] < 0.05 and result.chi2_reduced < 1.5
    held = fe.fit(start.with_parameter((0, "aspect"), free=False), data)  # a wrong fixed height shows in χ²
    assert held.chi2_reduced > 10
    from src.gimap.features.fitting.application.fit_uncertainty import island_heights
    from src.gimap.features.fitting.application.single_fit import fit_record

    # The height in nm: H = (H/R)·R, its 1σ with the correlation of R and H/R (between the two one-sided sums)
    [(index, height, sigma, bound)] = island_heights(result.model, result)
    a, r = result.model.get((0, "aspect")).value, result.model.get((0, "R")).value
    sa, sr = result.errors[(0, "aspect")], result.errors[(0, "R")]
    assert index == 0 and height == pytest.approx(a * r) and not bound
    assert abs(a * sr - r * sa) <= sigma <= a * sr + r * sa and sigma == pytest.approx(3.6 * 0.6 / 100, rel=1)
    record = fit_record(result.model, data, None, side="mean", q_range=None, result=result)
    assert record["island_heights"] == [{"particle": 1, "H_nm": round(height, 6), "H_sigma_nm": pytest.approx(sigma),
                                         "H_over_R_at_bound": False}]
    flat = replace(result.model, substrate=None).with_values({("globals", "alpha_i"): 0.0, ("globals", "alpha_f"): 0.0})
    assert island_heights(flat, fe.fit(flat, data, max_evaluations=40)) == []  # q_z = 0: no height to report


def test_refine_also_starts_from_the_heights_that_compare_best():
    si = Substrate("Si")
    q = np.linspace(0.04, 2.0, 300)
    truth = _island_model(10.0, 0.2, 0.15, si).with_values({(0, "D"): 25.0})
    clean = fm.evaluate(truth, q)
    counts = np.random.default_rng(3).poisson(clean / clean.max() * 1e5).astype(float)
    data = fe.FitData.prepare(q, counts, np.sqrt(np.maximum(counts, 1.0)), weighting="file")
    start = truth.with_values({(0, "R"): 11.5, (0, "aspect"): 1.0, (0, "sigma_R"): 0.2, (0, "D"): 22.5})
    # From H/R = 1 alone a local fit ends near H/R = 1.7 with χ²ᵣ in the hundreds.
    found = fe.shape_starts(start, data)
    assert 1 <= len(found) <= fe.START_FITS and all(path == (0, "aspect") for path, _v in found)
    assert min(value for _path, value in found) <= 0.28
    result = fe.fit(start, data)
    assert result.starts[:len(found)] == found and result.converged and result.chi2_reduced < 1.3
    assert result.model.get((0, "aspect")).value == pytest.approx(0.2, abs=3 * result.errors[(0, "aspect")] + 0.01)
    assert result.start_model.get((0, "aspect")).value == 1.0  # the record keeps the values given
    from src.gimap.features.fitting.application.fit_state import result_from_dict, result_to_dict

    assert result_from_dict(result_to_dict(result)).starts == result.starts
    held = start.with_parameter((0, "aspect"), free=False)
    assert fe.shape_starts(held, data) == () and fe.shape_starts(replace(start, substrate=None).with_values(
        {("globals", "alpha_i"): 0.0, ("globals", "alpha_f"): 0.0}), data) == ()  # fixed, or not seen


def test_a_joint_fit_gives_every_curve_the_height_the_vertical_cut_fits():
    from src.gimap.features.fitting.application.joint_fit import model_for_page
    from src.gimap.features.fitting.domain import joint_fit as jf

    si = Substrate("Si")
    delta, beta = si.optical(0.1045)
    cut = VerticalCut(0.3, 0.1045, 0.4, delta, beta)
    truth = fm.FitModel((fm.new_component("hemispheroid", radius=6.0, distance=20.0),)).with_values({
        (0, "sigma_R"): 0.15, (0, "aspect"): 0.6, (0, "Int"): 2e4, ("globals", "background"): 3.0})
    truth = truth.with_parameter(("globals", "res_amplitude"), value=0.0, free=False)
    for key in ("res_width", "res_exponent"):
        truth = truth.with_parameter(("globals", key), free=False)
    vertical = replace(truth, cut=cut).with_values({(0, "Int"): 5e3, ("globals", "background"): 10.0})
    k = 2 * math.pi / 0.1045
    qz = k * (math.sin(math.radians(0.4)) + np.sin(np.radians(np.linspace(0.35, 1.3, 120))))
    rng = np.random.default_rng(4)
    curves = []
    for name, model, x in (("horizontal", truth, np.linspace(0.05, 2.0, 200)), ("vertical", vertical, qz)):
        y = rng.poisson(fm.evaluate(model, x)).astype(float)
        start = model.with_values({(0, "R"): 6.5, (0, "aspect"): 1.0, (0, "D"): 18.0})
        curves.append(jf.JointCurve(name, fe.FitData.prepare(x, y, np.sqrt(np.maximum(y, 1.0))), start))
    assert all(path[1] != "aspect" for path, _p in fe.fitted_parameters(curves[0].model))  # no angles: q_z = 0
    result = jf.fit_curves(curves, method="local")
    fitted = result.models[1].get((0, "aspect")).value
    assert fitted == pytest.approx(0.6, abs=4 * result.errors[(jf.SHARED, (0, "aspect"))] + 0.02)
    assert result.models[0].get((0, "aspect")).value == fitted
    assert model_for_page(curves[0].model, result).get((0, "aspect")).value == fitted


def test_the_height_is_fitted_only_where_the_curve_depends_on_it():
    flat = fm.FitModel((fm.new_component("hemispheroid", radius=5.0),))
    assert all(path[1] != "aspect" for path, _p in fe.fitted_parameters(flat))
    angled = flat.with_values({("globals", "alpha_i"): 0.4, ("globals", "alpha_f"): 0.15,
                               ("globals", "wavelength"): 0.1})
    assert any(path == (0, "aspect") for path, _p in fe.fitted_parameters(angled))
    again = fm.model_from_dict(fm.model_to_dict(angled.with_values({(0, "aspect"): 0.45})))
    assert again.components[0].family == "hemispheroid" and again.get((0, "aspect")).value == pytest.approx(0.45)


def test_the_model_step_offers_hemispheroids_and_says_what_their_height_needs():
    from src.gimap.features.fitting.presentation.single.model_editor import (
        HEMISPHEROID_FLAT,
        HEMISPHEROID_SEEN,
        HEMISPHEROID_TRADE,
    )
    from tests.test_fit_page import _page

    page = _page()
    try:
        cylinder = fm.new_component("vertical_cylinder", radius=4.0, heights=True)
        cylinder = replace(cylinder, params={**cylinder.params, "h": replace(cylinder.params["h"], value=2.4)})
        page.set_model(fm.FitModel((cylinder,)))
        editor = page.model_editor
        combo = editor.findChild(QComboBox, "fitFamily_0")
        assert [combo.itemData(i) for i in range(combo.count())][-3:] == ["core_shell_sphere", "hemispheroid",
                                                                          "lying_cylinder"]
        combo.setCurrentIndex(combo.findData("hemispheroid"))
        component = editor.model.components[0]
        assert component.family == "hemispheroid" and component.value("R") == pytest.approx(4.0)
        assert component.value("aspect") == pytest.approx(0.6)  # h/R of the cylinder it replaced
        note = editor.findChild(QLabel, "fitHemispheroidNote_0")
        assert note is not None and note.text() == HEMISPHEROID_FLAT and not note.isHidden()
        # the step's count is of the values the fit takes: H/R, ticked, waits for the angles
        free = page.step_rail.detail("model")
        assert component.params["aspect"].free and free.endswith(f"{len(fe.fitted_parameters(editor.model))} free")
        assert not any(path == (0, "aspect") for path, _p in fe.fitted_parameters(editor.model))
        page.show()
        note.linkActivated.emit("grazing")  # the link in the note: to the angles
        assert page.focusWidget() is editor.row(("globals", "alpha_i")).value
        angled = editor.model.with_values({("globals", "alpha_i"): 0.4, ("globals", "alpha_f"): 0.15,
                                           ("globals", "wavelength"): 0.1045, ("globals", "refl_amp"): 0.5})
        page.set_model(angled.with_parameter(("globals", "refl_amp"), free=True))
        note = page.model_editor.findChild(QLabel, "fitHemispheroidNote_0")
        assert note.text() == HEMISPHEROID_TRADE and not note.isHidden()
        page.set_model(replace(page.model_editor.model, substrate=Substrate("Si")))
        note = page.model_editor.findChild(QLabel, "fitHemispheroidNote_0")
        assert note.text() == HEMISPHEROID_SEEN and not note.isHidden()  # one cut on a known substrate: the height
        from types import SimpleNamespace

        from src.gimap.features.fitting.presentation.single.method_hint import POOR_NEXT_MODEL

        # After a poor fit: not Predict parameters, which does not propose hemispheroids; with S(q) and sizes that
        # spread, the other coupling (test_fit_coupling_choice), else the model
        line, action = page.poor_fit_next(SimpleNamespace(method="local"))
        assert line.startswith("Next: the sizes spread") and action[0] == "Refine with DA"
        page.set_model(page.session.model.with_values({(0, "sigma_R"): 0.02}))
        assert page.poor_fit_next(SimpleNamespace(method="local")) == (POOR_NEXT_MODEL, None)
    finally:
        page.dispose()


def test_a_joint_fit_also_starts_from_the_heights_that_compare_best(monkeypatch):
    from src.gimap.features.fitting.application import joint_fit as ja
    from src.gimap.features.fitting.domain import joint_fit as jf

    si = Substrate("Si")
    truth = fm.FitModel((fm.new_component("hemispheroid", radius=5.0, distance=20.0),)).with_values({
        (0, "sigma_R"): 0.15, (0, "aspect"): 0.2, (0, "Int"): 2e4, ("globals", "background"): 3.0})
    truth = truth.with_parameter(("globals", "res_amplitude"), value=0.0, free=False)
    for key in ("res_width", "res_exponent"):
        truth = truth.with_parameter(("globals", key), free=False)
    k = 2 * math.pi / 0.1045
    qz = k * (math.sin(math.radians(0.4)) + np.sin(np.radians(np.linspace(0.35, 1.3, 120))))
    q = np.linspace(0.05, 2.0, 200)
    specs = [ja.CurveSpec("horizontal", q, np.ones_like(q)),  # no angles: it sees no height
             ja.CurveSpec("vertical", qz, np.ones_like(qz), kind="vertical", alpha_i=0.4, wavelength=0.1045,
                          q_parallel=0.3)]
    rng = np.random.default_rng(4)
    for number, curve in enumerate(ja.joint_curves(specs, truth, si)):
        counts = rng.poisson(fm.evaluate(curve.model, specs[number].q)).astype(float)
        specs[number] = replace(specs[number], intensity=counts, sigma=np.sqrt(np.maximum(counts, 1.0)))
    start = truth.with_values({(0, "R"): 5.5, (0, "aspect"): 1.0, (0, "D"): 18.0})
    shared = jf.default_shared(start)
    result = ja.run_joint_fit(specs, start, si, shared)
    found, error = result.models[1].get((0, "aspect")).value, result.errors[(jf.SHARED, (0, "aspect"))]
    assert found == pytest.approx(0.2, abs=3 * error) and error < 0.05  # H = 1 nm on R = 5 nm
    [(index, height, sigma, bound)] = ja.joint_island_heights(result)  # the record and the summary give H in nm
    assert height == pytest.approx(found * result.models[0].get((0, "R")).value) and 0 < sigma < 0.3 and not bound
    assert ja.joint_record(result, specs, si)["island_heights"][0]["H_nm"] == pytest.approx(height, abs=1e-6)
    monkeypatch.setattr(ja, "start_shapes", lambda *args, **kwargs: [])
    alone = ja.run_joint_fit(specs, start, si, shared)  # from H/R = 1 alone: a second minimum, fair χ²ᵣ
    assert alone.models[1].get((0, "aspect")).value > 0.35 and alone.chi2_reduced > result.chi2_reduced


def test_a_stop_during_a_later_start_keeps_the_better_fit_before_it(monkeypatch):
    from src.gimap.features.fitting.application import joint_fit as ja
    from src.gimap.features.fitting.domain import joint_fit as jf

    model = _island_model(6.0, 0.6, 0.15, None)
    q = np.linspace(0.1, 1.0, 10)
    curves = [jf.JointCurve("cut", fe.FitData.prepare(q, np.ones_like(q), np.ones_like(q)), model)]
    done = jf.JointResult(models=(model,), shared=frozenset(), method="local", points=(10,), free=3, chi2_reduced=1.01,
                          curve_chi2=(1.0,), weightings=("sigma",), evaluations=50, seconds=1.0, converged=True,
                          stopped=False, message="")
    halted = replace(done, chi2_reduced=80.0, converged=False, stopped=True, message="Stopped")
    answers = iter([done, halted])
    monkeypatch.setattr(ja, "fit_curves", lambda *args, **kwargs: next(answers))
    trial, kept = ja._refine_from(curves, (0, "aspect"), [1.0, 0.45], frozenset(), None, None)
    assert kept.chi2_reduced == 1.01 and kept.stopped and not kept.converged and kept.message == "Stopped"
    assert trial[0].model.get((0, "aspect")).value == 1.0  # and the start it came from


def test_a_stop_during_the_second_comparisons_starts_keeps_the_better_first_fit(monkeypatch):
    from src.gimap.features.fitting.application import joint_fit as ja
    from src.gimap.features.fitting.domain import joint_fit as jf

    model = _island_model(6.0, 0.6, 0.15, None)
    q = np.linspace(0.1, 1.0, 10)
    curves = [jf.JointCurve("cut", fe.FitData.prepare(q, np.ones_like(q), np.ones_like(q)), model)]
    done = jf.JointResult(models=(model,), shared=frozenset(), method="local", points=(10,), free=3, chi2_reduced=1.01,
                          curve_chi2=(1.0,), weightings=("sigma",), evaluations=50, seconds=1.0, converged=True,
                          stopped=False, message="")
    halted = replace(done, chi2_reduced=80.0, converged=False, stopped=True, message="Stopped")
    answers = iter([done, halted])  # the first comparison's fit, then the second's, stopped and worse
    monkeypatch.setattr(ja, "joint_curves", lambda *args, **kwargs: curves)
    monkeypatch.setattr(ja, "_seen_shapes", lambda *args: [(0, "aspect")])
    monkeypatch.setattr(ja, "start_shapes", lambda *args, **kwargs: [])
    monkeypatch.setattr(ja, "_later_shapes", lambda curves, *args: (curves, [0.2]))
    monkeypatch.setattr(ja, "fit_curves", lambda *args, **kwargs: next(answers))
    kept = ja.run_joint_fit([], model, None, frozenset())
    assert kept.chi2_reduced == 1.01 and kept.stopped and not kept.converged and kept.message == "Stopped"


def test_the_height_of_a_tied_radius_or_one_at_a_bound_is_not_settled():
    from types import SimpleNamespace

    from src.gimap.features.fitting.application.fit_uncertainty import island_heights

    model = _island_model(6.0, 0.6, 0.15, Substrate("Si"))
    result = SimpleNamespace(errors={(0, "aspect"): 0.01, (0, "R"): 0.02}, covariance_paths=((0, "aspect"),),
                             covariance=((1e-4,),), at_bounds=())
    held = model.with_parameter((0, "R"), free=False)  # R known: σ_H = R σ_a
    assert island_heights(held, result)[0][2] == pytest.approx(0.06)
    radius = replace(held.components[0].params["R"], tie="10 * [1].sigma_R")
    tied = replace(held, components=(replace(held.components[0], params={**held.components[0].params, "R": radius}),))
    assert math.isnan(island_heights(tied, result)[0][2])  # its correlation with H/R is not kept
    result.at_bounds = ((0, "R"),)
    assert island_heights(held, result)[0][3]  # R at a bound: H is not settled either

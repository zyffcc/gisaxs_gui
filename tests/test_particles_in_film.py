"""Particles inside the top film (Physics and Methods 9.21): the four channels of the film's own field, at one depth
or spread through the film, against BornAgain's curves (stored by tools/benchmarks/film_particles_bornagain.py),
their limits, and the guards. Samples are synthetic."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.fitting.domain.cut_model.film import Film, clipped_share
from src.gimap.features.fitting.domain.cut_model.geometry import Geometry
from src.gimap.features.fitting.domain.cut_model.model import Population, Settings, evaluate, size_averages
from src.gimap.features.fitting.domain.substrates import Substrate

DATA = json.loads((Path(__file__).parent / "data" / "film_particles_bornagain.json").read_text())
SETUP = DATA["setup"]
SUBSTRATE = tuple(SETUP["substrate"])


def _geometry(placement, alpha_f, thickness=SETUP["thickness_nm"], film=tuple(SETUP["film"]), alpha_i=None,
              depth=SETUP["depth_nm"]):
    return Geometry("film", SETUP["wavelength_nm"], alpha_i or SETUP["alpha_i_deg"], alpha_f, delta=SUBSTRATE[0],
                    beta=SUBSTRATE[1], film=Film(*film, thickness, placement, depth if placement == "depth" else 0.0))


def _sphere(geometry, q, radius=SETUP["radius_nm"], spread=0.0, **kw):
    return size_averages("sphere", np.asarray(q, float), radius=radius, radius_spread=spread, geometry=geometry,
                         **kw)


def _deviation(reference, values):
    reference, values = np.asarray(reference), np.asarray(values)
    scale = np.sum(reference * values) / np.sum(values * values)
    away = reference >= 1e-3 * reference.max()
    return float(np.max(np.abs(scale * values[away] / reference[away] - 1.0)))


@pytest.mark.parametrize("placement", ["depth", "spread"])
def test_the_film_channels_agree_with_bornagain(placement) -> None:
    curves = DATA["curves"][placement]
    horizontal = curves["horizontal"]
    ours = _sphere(_geometry(placement, horizontal["alpha_f_deg"]), horizontal["q_nm"])[0][0]
    assert _deviation(horizontal["bornagain"], ours) < 0.01
    vertical = curves["vertical"]  # (below and above the film's critical angle: refraction and the evanescent wave)
    ours = [_sphere(_geometry(placement, a), [q])[0][0, 0] for a, q in zip(vertical["alpha_f_deg"], vertical["q_nm"])]
    assert _deviation(vertical["bornagain"], ours) < 0.002


def test_a_thick_film_is_the_limit_of_a_thicker_and_thicker_one() -> None:
    q = np.linspace(0.02, 1.5, 60)
    for alpha_f in (0.25, 0.08):  # (above and below the film's critical angle)
        thick = _sphere(_geometry("spread", alpha_f, thickness=None), q, spread=0.15)[0][0]
        deep = _sphere(_geometry("spread", alpha_f, thickness=2e5), q, spread=0.15)[0][0]
        assert _deviation(deep, thick) < 1e-4


def test_spheres_on_the_substrate_under_a_film_of_nothing_are_the_four_path_dwba() -> None:
    q = np.linspace(0.02, 1.5, 60)
    radius, thickness = 5.0, 30.0
    empty = (1e-13, 1e-16)  # (a film of vacuum, the spheres resting on the substrate at its bottom)
    inside = _sphere(_geometry("depth", 0.25, thickness=thickness, film=empty, depth=thickness - radius), q, radius)
    on_top = _sphere(Geometry("dwba", SETUP["wavelength_nm"], SETUP["alpha_i_deg"], 0.25, delta=SUBSTRATE[0],
                              beta=SUBSTRATE[1]), q, radius)
    assert _deviation(on_top[0][0], inside[0][0]) < 1e-6


def test_sizes_that_do_not_fit_are_left_out_and_counted() -> None:
    film = Film(*SETUP["film"], 20.0, "spread")
    assert clipped_share("sphere", "number_gauss", 6.0, 0.05, film) == 0.0
    share = clipped_share("sphere", "number_gauss", 9.0, 0.15, film)  # (R > 10 nm does not fit in 20 nm)
    assert 0.2 < share < 0.9
    with pytest.raises(ValueError, match="No particle"):
        _sphere(_geometry("spread", 0.25, thickness=10.0), [0.1, 0.2], radius=8.0, spread=0.01)
    at_depth = Film(*SETUP["film"], 40.0, "depth", 7.0)
    assert list(at_depth.fits([5.0, 7.0, 8.0])) == [True, True, False]


def test_the_coherent_term_never_exceeds_the_mean_square_so_the_da_stays_positive() -> None:
    q = np.linspace(0.01, 1.0, 80)
    for placement, thickness in (("depth", SETUP["thickness_nm"]), ("spread", SETUP["thickness_nm"]),
                                 ("spread", None)):
        geometry = _geometry(placement, 0.25, thickness=thickness)
        form, coherent = _sphere(geometry, q, spread=0.2, coherent=True)
        assert np.all(coherent <= form * (1 + 1e-9)) and np.all(coherent > 0)
        crowded = Population("sphere", 6.0, 0.2, distance=12.5, distance_spread=0.05, coupling="da")
        assert evaluate([crowded], Settings(geometry=geometry), q).min() >= 0.0


@pytest.mark.parametrize("thickness", [SETUP["thickness_nm"], None])
def test_particles_interfere_with_those_at_their_own_depth_so_one_size_gives_the_lma(thickness) -> None:
    q = np.linspace(0.02, 1.2, 60)
    form, coherent = _sphere(_geometry("spread", 0.25, thickness=thickness), q, spread=1e-5, coherent=True)
    assert np.max(np.abs(coherent[0] / form[0] - 1.0)) < 2e-3


def test_the_coherent_term_is_the_depth_integral_over_the_sizes_present_at_each_depth() -> None:
    from src.gimap.features.fitting.domain.cut_model import film as cut_film, sizes

    thickness, q = 30.0, np.linspace(0.05, 1.0, 12)
    geometry = _geometry("spread", 0.25, thickness=thickness)
    channels = geometry.film_channels()
    radii, weights = sizes.nodes("number_gauss", np.array([6.0]), np.array([0.35]), power=6, panels=24)
    keep = geometry.film.fits(radii[0])
    r, w = radii[0][keep], weights[0][keep] / weights[0][keep].sum()
    amplitude = cut_film.sphere_amplitude((q[None, None, :] ** 2 + channels.waves[None, :, None] ** 2)
                                          * r[:, None, None] ** 2) * r[:, None, None] ** 3
    depths = np.linspace(0.0, thickness, 6001)
    density = w / (thickness - 2.0 * r)
    present = (r[None, :] <= depths[:, None]) & (r[None, :] <= thickness - depths[:, None])
    field = np.einsum("dn,n,dm,nmq->dq", present, density, channels.coefficients(depths), amplitude)
    rho = present @ density
    inside = rho > 0
    integrand = np.zeros((depths.size, q.size))
    integrand[inside] = np.abs(field[inside]) ** 2 / rho[inside, None]
    brute = np.trapz(integrand, depths, axis=0)
    slices = cut_film.coherent_slices(geometry.film, channels, r, w, amplitude)
    assert np.max(np.abs(slices / brute - 1.0)) < 2e-3  # (the step of ρ(d) limits the trapezoids)


def test_a_size_that_just_fits_lies_at_mid_depth_and_keeps_the_coherent_term_finite() -> None:
    from src.gimap.features.fitting.domain.cut_model import film as cut_film

    thickness, q = 30.0, np.linspace(0.05, 1.0, 12)
    geometry = _geometry("spread", 0.25, thickness=thickness)
    channels = geometry.film_channels()
    r = np.array([5.0, 0.5 * thickness])  # (the bound a fit stops at; also an upright cylinder of the layer's height)
    amplitude = cut_film.sphere_amplitude((q[None, None, :] ** 2 + channels.waves[None, :, None] ** 2)
                                          * r[:, None, None] ** 2) * r[:, None, None] ** 3
    alone = cut_film.coherent_slices(geometry.film, channels, r[1:], np.array([1.0]), amplitude[1:])
    middle = np.einsum("m,mq->q", channels.coefficients(np.array([0.5 * thickness]))[0], amplitude[1])
    assert np.allclose(alone, np.abs(middle) ** 2, rtol=1e-12)  # (one size: C = P̂ at d = t/2)
    both = cut_film.coherent_slices(geometry.film, channels, r, np.array([0.5, 0.5]), amplitude)
    interior = cut_film.coherent_slices(geometry.film, channels, r[:1], np.array([0.5]), amplitude[:1])
    assert np.all(np.isfinite(both)) and np.allclose(both, interior + 0.5 * np.abs(middle) ** 2, rtol=1e-12)
    form, coherent = _sphere(geometry, q, radius=0.5 * thickness, spread=0.1, coherent=True)
    assert np.all(np.isfinite(coherent)) and np.all(coherent <= form * (1 + 1e-9))


def test_a_barely_absorbing_thick_layer_keeps_its_depth_integral() -> None:
    q = np.linspace(0.05, 1.0, 12)
    geometry = _geometry("spread", 0.25, thickness=None, film=(SETUP["film"][0], 1e-13))
    form, coherent = _sphere(geometry, q, spread=1e-5, coherent=True)
    assert np.all(np.isfinite(coherent)) and np.max(np.abs(coherent[0] / form[0] - 1.0)) < 2e-3


def test_a_thick_layer_without_absorption_is_refused_above_its_critical_angle() -> None:
    geometry = _geometry("spread", 0.25, thickness=None, film=(SETUP["film"][0], 0.0))
    with pytest.raises(ValueError, match="absorption"):
        _sphere(geometry, [0.1, 0.2], spread=0.1)


def test_below_the_film_critical_angle_the_curve_stays_finite() -> None:
    q = np.linspace(0.0, 0.6, 241)  # (q² + Q² passes through 0 at a finite q: Q is nearly imaginary)
    geometry = _geometry("spread", 0.06, alpha_i=0.08)
    form = _sphere(geometry, q, spread=0.1)[0][0]
    assert np.all(np.isfinite(form)) and np.all(form > 0)
    assert np.max(np.abs(np.diff(np.log(form)))) < 0.05  # smooth: no spike where q² + Q² is near 0


def test_upright_cylinders_keep_their_horizontal_shape_and_the_guards_refuse_the_rest() -> None:
    q = np.linspace(0.02, 1.5, 50)
    geometry = _geometry("spread", 0.25)
    inside = size_averages("vertical_cylinder", q, radius=5.0, radius_spread=0.1, height=12.0, geometry=geometry)[0]
    plain = size_averages("vertical_cylinder", q, radius=5.0, radius_spread=0.1, height=12.0)[0]
    assert _deviation(plain[0], inside[0]) < 1e-9  # (the radial factor does not depend on Q: only the scale moves)
    with pytest.raises(ValueError, match="spheres and upright cylinders"):
        size_averages("cylinder", q, radius=5.0, radius_spread=0.1, geometry=geometry)
    with pytest.raises(ValueError, match="inside the film"):
        Film(2e-6, 1e-9, 20.0, "depth", 25.0)


def test_the_substrate_places_the_particles_in_its_top_layer_and_keeps_it_in_a_saved_fit() -> None:
    from src.gimap.features.fitting.domain.cut_model.reflectivity import Layer

    film = Layer(40.0, *SETUP["film"])
    substrate = Substrate("custom", *SUBSTRATE, layers=(film,), placement="spread")
    geometry = substrate.geometry(0.1, 0.2, 0.25)
    assert geometry.mode == "film" and geometry.film.thickness_nm == 40.0 and geometry.layers == ()
    assert Substrate.from_dict(substrate.to_dict()) == substrate
    deep = Substrate("custom", *SUBSTRATE, layers=(film,), placement="depth", depth_nm=12.0)
    assert Substrate.from_dict(deep.to_dict()).geometry(0.1, 0.2, 0.25).film.depth_nm == 12.0
    bare = Substrate("custom", *SUBSTRATE, placement="spread")  # (no layer: the substrate is the thick film)
    assert bare.geometry(0.1, 0.2, 0.25).film.thick
    assert Substrate("custom", *SUBSTRATE).geometry(0.1, 0.2, 0.25).mode == "dwba"
    assert "placement" not in Substrate("custom", *SUBSTRATE).to_dict()
    assert math.isclose(geometry.exit_angle_deg, 0.25)


def _film_model(placement="spread", radius=8.0, thickness=40.0, family="sphere", depth=0.0, **values):
    from dataclasses import replace

    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.domain.cut_model.reflectivity import Layer

    substrate = Substrate("custom", *SUBSTRATE, layers=(Layer(thickness, *SETUP["film"]),), placement=placement,
                          depth_nm=depth)
    component = fm.new_component(family, radius=radius)
    component = replace(component, params={**component.params, "sigma_R": replace(component.params["sigma_R"],
                                                                                    value=0.12)})
    model = fm.FitModel(components=(component,), substrate=substrate)
    return model.with_values({("globals", "alpha_i"): SETUP["alpha_i_deg"], ("globals", "alpha_f"): 0.25,
                              ("globals", "wavelength"): SETUP["wavelength_nm"], ("globals", "q_resolution"): 0.0,
                              ("globals", "background"): 0.0, **values})


def _counts(model, q):
    from src.gimap.features.fitting.domain import fit_model as fm

    intensity = fm.evaluate(model, q)
    intensity = np.random.default_rng(3).poisson(intensity / intensity.max() * 1e5 + 2.0).astype(float)
    return intensity, np.sqrt(np.maximum(intensity, 1.0))


def test_predict_proposes_on_the_surface_and_refines_its_solutions_inside_the_layer() -> None:
    from dataclasses import replace

    from src.gimap.features.fitting.application import single_predict
    from src.gimap.features.fitting.domain import fit_engine
    from src.gimap.features.fitting.domain.posterior import encoding as E
    from src.gimap.features.fitting.domain.posterior import inside_layer, refine

    truth = _film_model()
    q = np.linspace(0.05, 2.0, 220)
    intensity, sigma = _counts(truth, q)
    payload = single_predict.predict_request(fit_engine.FitData.prepare(q, intensity, sigma), truth, "model").payload
    assert "placement" not in payload["substrate"] and payload["inside_layer"]["placement"] == "spread"
    assert single_predict.compositions(truth, "any") == single_predict.compositions(truth, "spheres_cylinders")
    with pytest.raises(ValueError, match="spheres and upright cylinders"):
        single_predict.compositions(_film_model(family="cylinder"), "model")
    # a solution of the surface model (here: other values) is refined with the particles inside the layer
    start = truth.with_values({(0, "R"): 9.5, (0, "sigma_R"): 0.2})
    surface = replace(start, substrate=inside_layer.surface(truth.substrate))
    composition = E.composition_index([("sphere", truth.components[0].structure)])
    found = refine.PosteriorSolution(composition, "sphere", 0.7, surface, 4.0, 0.1, {}, ("low_ess",), "lm", -3.0,
                                     12.0, 2000, 1.0, {"diagnostics": {"log_evidence": -3.0}})
    again = inside_layer.refined_inside([found], truth.substrate, q, intensity, sigma)
    assert len(again) == 1 and again[0].model.substrate == truth.substrate
    assert again[0].flags[-1] == inside_layer.FLAG and "low_ess" not in again[0].flags
    assert again[0].probability == 1.0 and again[0].extras["compared_by"] == "bic"
    radius = again[0].values["R_1"]
    assert radius.best == pytest.approx(8.0, rel=0.01) and radius.low68 < radius.best < radius.high68
    assert again[0].chi2_reduced < 1.5


def test_a_sphere_starts_and_stays_inside_the_layer_in_every_fit() -> None:
    from src.gimap.features.fitting.domain import fit_engine
    from src.gimap.features.fitting.domain import fit_model as fm

    model = _film_model(radius=12.0, thickness=20.0)
    held = fm.held_in_film(model)
    radius = held.components[0].params["R"]
    assert radius.upper == pytest.approx(10.0) and radius.value == pytest.approx(9.0)
    deep = _film_model("depth", radius=12.0, depth=7.0)
    assert fm.grazing(deep).film.room == pytest.approx(7.0)
    assert Film(*SETUP["film"], None, "spread").room is None
    # Search draws radii over the whole range of R: inside a layer that range ends where the spheres still fit
    truth = _film_model(radius=6.0, thickness=40.0)
    q = np.linspace(0.05, 2.0, 120)
    intensity, sigma = _counts(truth, q)
    wide = truth.with_parameter((0, "R"), value=30.0, upper=500.0)
    found = fit_engine.fit(wide, fit_engine.FitData.prepare(q, intensity, sigma), method="global", max_evaluations=600)
    assert found.model.components[0].params["R"].upper == pytest.approx(20.0)


def test_methods_say_where_the_particles_lie_and_which_sizes_were_left_out() -> None:
    from src.gimap.features.fitting.application.fit_methods import CLIPPED_SAID, _geometry_sentences
    from src.gimap.shared.methods_text import render

    text = " ".join(render(p) for p in _geometry_sentences(_film_model(radius=8.0, thickness=40.0)))
    assert "inside the top layer (40 nm thick" in text and "averaged over the depth" in text
    assert "left out" not in text
    text = " ".join(render(p) for p in _geometry_sentences(_film_model(radius=9.0, thickness=20.0)))
    assert "Sizes of population 1 that do not fit in the layer were left out" in text and CLIPPED_SAID <= 0.01
    text = " ".join(render(p) for p in _geometry_sentences(_film_model("depth", radius=5.0, depth=12.0)))
    assert "centres at a depth of 12 nm" in text


def test_upright_cylinders_inside_the_layer_change_only_the_scale_of_a_horizontal_cut_and_a_vertical_cut_is_refused():
    from dataclasses import replace

    from src.gimap.features.fitting.application.joint_fit import CurveSpec, curve_model
    from src.gimap.features.fitting.domain import fit_model as fm

    q = np.linspace(0.05, 1.0, 40)
    model = _film_model(family="vertical_cylinder", radius=5.0)
    component = replace(model.components[0], structure=True, coupling="da")
    crowded = replace(model, components=(component,))
    on_top = replace(crowded, substrate=replace(crowded.substrate, placement="surface"))
    assert _deviation(fm.evaluate(on_top, q), fm.evaluate(crowded, q)) < 1e-9
    tall = fm.new_component("vertical_cylinder", radius=5.0, heights=True)
    tall = replace(tall, structure=True, coupling="da",
                   params={**tall.params, "sigma_h": replace(tall.params["sigma_h"], value=0.3)})
    assert np.all(np.isfinite(fm.evaluate(replace(crowded, components=(tall,)), q)))
    points = np.linspace(0.1, 1.0, 10)
    spec = CurveSpec("column", points, np.ones_like(points), kind="vertical", q_parallel=0.3, alpha_i=0.2,
                     critical_angle=0.18)
    with pytest.raises(ValueError, match="on the top surface only"):
        curve_model(spec, model, model.substrate, False)


def test_the_dialog_places_the_particles_in_the_top_layer() -> None:
    from src.gimap.features.fitting.presentation.predict_substrate import (NO_LAYER, THICK_MISSING,
                                                                           PredictSubstrateDialog)

    dialog = PredictSubstrateDialog({"substrate": {"material": "custom", "delta": SUBSTRATE[0], "beta": SUBSTRATE[1]},
                                     "grazing": {"wavelength": 0.1, "alpha_i": 0.2, "alpha_f": 0.25}})
    try:
        dialog.placement.setCurrentIndex(dialog.placement.findData("depth"))
        assert dialog.note.text() == NO_LAYER and not dialog.ok.isEnabled()
        dialog.coated.setChecked(True)
        dialog.layer_material.setCurrentIndex(dialog.layer_material.findData("custom"))
        dialog.layer_delta.setText("3e-6")
        dialog.layer_beta.setText("5e-9")
        dialog.thickness.setText("40")
        dialog.depth.setText("12")
        substrate = Substrate.from_dict(dialog.cut()["substrate"])
        assert (substrate.placement, substrate.depth_nm, substrate.layers[0].thickness_nm) == ("depth", 12.0, 40.0)
        dialog.placement.setCurrentIndex(dialog.placement.findData("spread"))
        dialog.thickness.clear()  # (no silent thick layer: an empty thickness is refused until the box is ticked)
        assert dialog.note.text() == THICK_MISSING and not dialog.ok.isEnabled()
        assert not dialog.thick.isHidden()
        dialog.thick.setChecked(True)  # (a thick layer: the particles' medium takes the substrate's place)
        assert not dialog.thickness.isEnabled()
        thick = Substrate.from_dict(dialog.cut()["substrate"])
        assert thick.layers == () and (thick.delta, thick.placement) == (3e-6, "spread")
        again = PredictSubstrateDialog(dialog.cut())
        try:
            assert again.placement.currentData() == "spread" and again.coated.isChecked() and again.thick.isChecked()
            assert Substrate.from_dict(again.cut()["substrate"]) == thick
        finally:
            again.deleteLater()
    finally:
        dialog.deleteLater()
    batch = PredictSubstrateDialog({}, batch=True)
    try:
        assert batch.placement.isHidden()
    finally:
        batch.deleteLater()


def test_model_says_why_a_shape_inside_the_layer_draws_no_curve():
    from types import SimpleNamespace

    from src.gimap.features.fitting.domain.cut_model.film import UNSUPPORTED
    from src.gimap.features.fitting.presentation.single.substrate_row import SubstrateControls

    def line(model):
        return SubstrateControls.level_text(SimpleNamespace(editor=SimpleNamespace(model=model)))

    assert "inside" in line(_film_model()) and "40" in line(_film_model())
    assert line(_film_model(family="hemispheroid")) == UNSUPPORTED  # (the plot shows no model: the line says why)
    assert line(_film_model(family="hemispheroid", placement="surface")) != UNSUPPORTED


def test_inside_the_layer_predict_keeps_every_composition_and_one_solution_per_optimum() -> None:
    from dataclasses import replace

    from src.gimap.features.fitting.application import single_predict
    from src.gimap.features.fitting.domain import fit_engine
    from src.gimap.features.fitting.domain.posterior import encoding as E
    from src.gimap.features.fitting.domain.posterior import inside_layer, refine
    from src.gimap.features.fitting.domain.posterior.flow import Network
    from src.gimap.features.fitting.infrastructure.reproduce_fit import predict_options

    truth = _film_model()
    q = np.linspace(0.05, 2.0, 220)
    intensity, sigma = _counts(truth, q)
    payload = single_predict.predict_request(fit_engine.FitData.prepare(q, intensity, sigma), truth, "model").payload
    one = E.composition_index([("sphere", truth.components[0].structure)])
    two = E.composition_index([("sphere", not truth.components[0].structure)])
    options = {**predict_options(payload), "compositions": [one, two], "samples": 150, "local_samples": 50,
               "seed": 1, "best_per_composition": True}
    network = Network.load(Path(__file__).parent / "data" / "ml1d" / "flow_fixture.npz")
    proposed = refine.predict(network, q, intensity, sigma, **options)
    assert {s.composition for s in proposed} == {one, two}  # (none dropped for fitting the surface model badly)
    assert sum(s.probability for s in proposed) == pytest.approx(1.0)
    # two starts of one composition that end at the same optimum inside the layer are one solution
    start = replace(truth, substrate=inside_layer.surface(truth.substrate))
    found = [refine.PosteriorSolution(one, "sphere", 0.5, start.with_values({(0, "R"): radius}), 4.0, 0.1, {},
                                      (), "lm", -3.0, 12.0, 2000, 1.0, {"diagnostics": {}}) for radius in (7.0, 9.0)]
    again = inside_layer.refined_inside(found, truth.substrate, q, intensity, sigma)
    assert len(again) == 1 and again[0].values["R_1"].best == pytest.approx(8.0, rel=0.01)


def test_values_stay_with_their_population_when_refined_radii_change_order() -> None:
    from types import SimpleNamespace

    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.domain.posterior import encoding as E
    from src.gimap.features.fitting.domain.posterior import inside_layer, refine

    composition = E.composition_index([("sphere", True), ("sphere", False)])  # (the ordered one the smaller)
    ordered = fm.new_component("sphere", radius=9.0, structure=True)
    plain = fm.new_component("sphere", radius=3.0, structure=False)
    model = fm.FitModel(components=(ordered, plain))
    assert inside_layer._slots(model, composition) == [0, 1]
    fitted = SimpleNamespace(model=model, errors={}, chi2_reduced=1.0, at_bounds=((0, "D"),), correlated=(),
                             converged=False)
    found = refine.PosteriorSolution(composition, "sphere", 1.0, model, 1.0, 0.1, {}, (), "lm", 0.0, 0.0, 0, 1.0, {})
    values, flags = inside_layer._values(found, fitted)
    assert values["R_1"].best == pytest.approx(9.0) and values["R_2"].best == pytest.approx(3.0)
    assert "at_bound:D_1" in flags and inside_layer.UNCONVERGED in flags


def test_a_solution_refined_inside_the_layer_reads_in_fit_details_and_the_report() -> None:
    from dataclasses import replace

    from src.gimap.features.fitting.application.single_predict import predicted
    from src.gimap.features.fitting.domain.posterior import encoding as E
    from src.gimap.features.fitting.domain.posterior import inside_layer, refine
    from src.gimap.features.fitting.infrastructure.adapters.posterior_job import encode
    from src.gimap.features.fitting.presentation.single.predict_progress import as_solutions
    from src.gimap.features.fitting.presentation.single.predict_texts import solution_lines
    from src.gimap.shared import fit_names

    truth = _film_model()
    q = np.linspace(0.05, 2.0, 220)
    intensity, sigma = _counts(truth, q)
    one = E.composition_index([("sphere", truth.components[0].structure)])
    surface_run = {"log_evidence": -3.0, "log_evidence_mc_error": 0.1, "posterior_kind": "tempered",
                   "composition_log_evidence": -3.0, "composition_log_evidence_mc_error": 0.1, "composition_modes": 2,
                   "substrate_level": 4, "substrate_label": "custom", "model_error_floor": 0.05}
    start = replace(truth, substrate=inside_layer.surface(truth.substrate))
    found = refine.PosteriorSolution(one, "sphere", 1.0, start, 4.0, 0.1, {}, (), "lm", -3.0, 12.0, 2000, 1.0,
                                     {"diagnostics": surface_run})
    again = inside_layer.refined_inside([found], truth.substrate, q, intensity, sigma)
    solutions = as_solutions(predicted({"solutions": [encode(s) for s in again]}))
    lines = solution_lines(solutions[0], solutions, False)  # (Fit details: raised KeyError before)
    templates = [template for template, _v in fit_names.diagnostic_lines(solutions[0].diagnostics, solutions[0].ess)]
    assert lines and not any("DWBA" in t or "evidence" in t or "effective sample" in t.lower() for t in templates)
    # compared by χ² and their number of values: a BIC weight and least-squares intervals, not a posterior
    from src.gimap.features.fitting.presentation.single.predict_texts import probability_line
    from src.gimap.features.fitting.presentation.single.solution_texts import selector_text

    assert "bic" in solutions[0].flags and fit_names.reported_interval_kind(solutions[0].flags, 0.1) == "bic"
    assert "BIC weight" in probability_line(solutions[0], solutions)
    assert " p " not in selector_text(0, solutions[0], "Sphere") + " "


def test_the_geometry_dialog_keeps_what_was_chosen_and_takes_no_energy_unasked() -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    from src.gimap.features.fitting.presentation.predict_substrate import NO_BEAM, PredictSubstrateDialog

    dialog = PredictSubstrateDialog({"grazing": {"wavelength": 0.1, "alpha_i": 0.0, "alpha_f": 0.0}})
    again = surface = None
    try:
        assert dialog.beam.text() == "" and dialog.ok.isEnabled()  # (both angles 0: q_z = 0, λ unused)
        dialog.support.setCurrentIndex(dialog.support.findData("glass"))
        assert dialog.note.text() == NO_BEAM and not dialog.ok.isEnabled()
        dialog.incidence.setText("0.15")
        dialog.exit.setText("0.2")
        dialog.show()
        dialog.exit.setFocus()
        QTest.keyClick(dialog.exit, Qt.Key_Return)  # (Return goes on to the next field: it does not take the values)
        assert dialog.isVisible() and dialog.result() == 0
        dialog.beam_unit.setCurrentIndex(dialog.beam_unit.findData("energy"))
        dialog.beam.setText("12.398")
        dialog.coated.setChecked(True)
        dialog.layer_material.setCurrentIndex(dialog.layer_material.findData("PS"))
        dialog.placement.setCurrentIndex(dialog.placement.findData("spread"))
        dialog.thick.setChecked(True)
        cut = dialog.cut()
        thick = Substrate.from_dict(cut["substrate"])
        assert (thick.under, thick.medium, thick.placement, thick.layers) == ("glass", "PS", "spread", ())
        assert thick.label.startswith("Polystyrene")
        assert thick.optical(0.154) == Substrate("PS").optical(0.154)  # (a table layer follows a later energy)
        again = PredictSubstrateDialog(cut, beam_unit="energy")
        assert (again.support.currentData(), again.layer_material.currentData()) == ("glass", "PS")
        assert again.thick.isChecked() and again.beam.text() == "12.398" and again.cut() == cut
        again.placement.setCurrentIndex(again.placement.findData("surface"))  # on top of a thick layer
        assert not again.thick.isHidden() and again.thick.isChecked()
        on_top = Substrate.from_dict(again.cut()["substrate"])
        assert on_top.placement == "surface" and on_top.geometry(0.1, 0.15, 0.2).mode == "dwba"
        surface = PredictSubstrateDialog(again.cut())
        assert surface.thick.isChecked() and surface.placement.currentData() == "surface"
    finally:
        for each in (dialog, again, surface):
            if each is not None:
                each.deleteLater()


def test_the_cut_line_and_the_level_line_say_the_particles_are_inside_the_layer_and_on_what() -> None:
    from types import SimpleNamespace

    from src.gimap.features.fitting.presentation.single.predict import cut_level
    from src.gimap.features.fitting.presentation.single.substrate_row import SubstrateControls

    model = _film_model()
    assert "inside" not in cut_level(_with_placement(model, "surface").substrate)
    assert "top layer" in cut_level(model.substrate) and "four waves" in cut_level(model.substrate)
    line = SubstrateControls.level_text(SimpleNamespace(editor=SimpleNamespace(model=model)))
    assert line.endswith("on " + _with_placement(model, "surface", layers=()).substrate.label)


def _with_placement(model, placement, **changes):
    from dataclasses import replace

    return replace(model, substrate=replace(model.substrate, placement=placement, **changes))


def test_the_cut_geometry_and_substrate_button_is_there_under_every_method():
    from tests.test_fit_page import _page

    from PyQt5.QtWidgets import QScrollArea

    page = _page()
    try:
        step = page.findChild(QScrollArea, "fitStep_fit").widget()  # the Fit step
        for method in ("predict", "local", "global"):
            page.set_method(method)
            assert page.predict_substrate_button.isVisibleTo(step), method
            assert page.predict_row.isVisibleTo(step) is (method == "predict")  # Particles: for Predict only
    finally:
        page.close()
        page.dispose()


def test_retries_keep_a_converged_fit_and_open_a_crowded_spacing(monkeypatch) -> None:
    from types import SimpleNamespace

    from src.gimap.features.fitting.domain.posterior import inside_layer

    model = _film_model(radius=4.0).with_values({(0, "D"): 9.0})
    starts = []

    def fit(start, data, **_kw):
        starts.append(start)
        return SimpleNamespace(stopped=False, chi2_reduced=0.5, converged=False, model=start)

    monkeypatch.setattr(inside_layer.fit_engine, "fit", fit)
    fitted = SimpleNamespace(stopped=False, chi2_reduced=5.0, converged=True, model=model)
    assert inside_layer._retried(fitted, None, None) is fitted  # a better χ² that did not converge does not replace it
    for start in starts:
        component = start.components[0]
        assert component.value("D") >= inside_layer.CROWDED * component.value("R") or component.value("D") == 9.0
    assert max(start.components[0].value("R") for start in starts) == pytest.approx(10.0)  # 2.5 × 4 nm


def test_a_wide_interval_does_not_merge_a_distinct_sharp_solution() -> None:
    from types import SimpleNamespace

    from src.gimap.features.fitting.domain.posterior.inside_layer import _same

    def solution(best, half):
        return SimpleNamespace(composition=0, flags=(), values={"R_1": SimpleNamespace(
            best=best, low68=best - half, high68=best + half)})

    assert not _same(solution(7.0, 0.1), solution(10.5, 4.0))
    assert _same(solution(7.0, 0.1), solution(7.1, 0.3)) and _same(solution(7.0, 0.5), solution(7.4, 0.5))


def test_the_fit_report_names_the_layer_and_its_warnings_use_the_parameter_names() -> None:
    from types import SimpleNamespace

    from src.gimap.features.fitting.application import fit_report
    from src.gimap.features.fitting.application.single_fit import FitData

    model = _film_model()
    q = np.linspace(0.05, 2.0, 60)
    data = FitData(q, np.ones_like(q), None)
    text = fit_report.report(model, data, None, side="mean", q_range=None, result=None)
    cut = next(line for line in text.splitlines() if line.startswith("- Cut: "))
    assert "inside the top layer" in cut and "δ = " in cut and "αi = " in cut
    flagged = SimpleNamespace(model=model, at_bounds=(("globals", "diffuse_hurst"),), errors={}, start_kept=False,
                              stopped=False)
    assert fit_report.parameter_label(model, flagged.at_bounds[0]).startswith("Diffuse H")


def test_methods_name_a_thick_layer_of_the_material_table_and_its_bulk_density() -> None:
    from src.gimap.features.fitting.application.fit_methods import TABLE_MEDIUM, geometry_sentences
    from src.gimap.features.fitting.domain import fit_model as fm

    for placement in ("spread", "surface"):
        substrate = Substrate("custom", 1.5e-6, 8e-10, placement=placement, medium="PS", under="glass")
        model = fm.FitModel((fm.new_component("sphere", radius=4.0),), substrate=substrate).with_values({
            ("globals", "alpha_i"): 0.15, ("globals", "alpha_f"): 0.2, ("globals", "wavelength"): 0.1})
        said = [phrase for phrase in geometry_sentences(model) if phrase.template == TABLE_MEDIUM]
        assert len(said) == 1 and "Polystyrene" in said[0].values["name"].template


def test_a_poor_fit_on_a_coated_substrate_offers_the_particles_inside_the_layer_once(tmp_path) -> None:
    from dataclasses import replace

    from src.gimap.features.fitting.application.fit_quality import inside_layer
    from src.gimap.features.fitting.presentation.single.method_hint import INSIDE_COMPARED, PLACE_INSIDE
    from tests.test_fit_page import _page, _wait

    truth = _film_model()
    on_top = replace(truth, substrate=replace(truth.substrate, placement="surface"))
    assert inside_layer(on_top).substrate.placement == "spread" and inside_layer(truth) is None
    assert inside_layer(replace(on_top, substrate=Substrate("Si"))) is None  # (no layer to be in)
    q = np.linspace(0.05, 2.0, 220)
    intensity, sigma = _counts(truth, q)
    path = tmp_path / "in_layer_fit_input.dat"
    np.savetxt(path, np.column_stack([q / 10.0, intensity, sigma]))
    p = _page()
    try:
        assert p.open_curve(path)
        p.set_model(on_top)
        p.run_fit("local")
        _wait(p)
        surface = replace(p.session.result, method="predict")  # (after Predict: the next step is not Predict)
        line, action = p.poor_fit_next(surface)
        assert line.startswith("Next: the particles sit on the top surface") and action[0] == PLACE_INSIDE
        action[1]()
        _wait(p)
        inside = p.session.result
        assert inside.model.substrate.placement == "spread" and inside.chi2_reduced < surface.chi2_reduced
        assert INSIDE_COMPARED.format(chi2=f"{surface.chi2_reduced:.3g}") in p.quality_label.text()
        assert not p.poor_fit_next(surface)[0].startswith("Next: the particles sit")  # (not offered back)
    finally:
        p.dispose()

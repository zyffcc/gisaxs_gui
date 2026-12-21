"""How much the size depends on the model: the population that accounts for most of a fitted GISAXS cut is the one
with the largest share of the model's intensity over the fitted points (not the largest amplitude, which measures the
forward intensity), and the report gives the range of its R over the probable models when that range is larger than
what the fit itself can tell. Synthetic models and invented solution records."""

from __future__ import annotations

import numpy as np
import pytest

from src.gimap.features.assistant.application.gisaxs_choice import (intensity_share, main_population, model_spread,
                                                                    negligible)


def test_the_share_of_a_population_is_its_part_of_the_curve_over_the_fitted_points() -> None:
    from src.gimap.features.fitting.application.single_fit import FitModel, evaluate, new_component
    from src.gimap.features.fitting.infrastructure.adapters.posterior_job import intensity_shares

    model = FitModel((new_component("sphere", radius=30.0, distance=200.0), new_component("sphere", radius=3.0,
                                                                                         distance=20.0)))
    model = model.with_values({(0, "Int"): 1e5, (1, "Int"): 2e3, ("globals", "background"): 1.0})
    q = np.linspace(0.5, 3.0, 200)  # nm⁻¹: past the big spheres' forward peak, where the small ones scatter
    shares = intensity_shares(model, q)
    total, terms = evaluate(model, q, parts=True)
    curves = list(terms.values())
    assert np.allclose(shares, [np.mean(curves[0] / total), np.mean(curves[1] / total)])
    assert shares[1] > shares[0] and shares[0] + shares[1] < 1  # the background has the rest
    assert intensity_shares(model, q[:0]) == [None, None]
    unused = model.with_values({(0, "Int"): 0.0})  # a population not used: no share, the others keep their order
    assert intensity_shares(unused, q)[0] == 0.0 and intensity_shares(unused, q)[1] > shares[1]


def _solution(model, radius, p, *, share=1.0, chi2=1.2, half=0.1, bound=False, misfit=""):
    return {"model": model, "probability": p, "chi2": chi2, "misfit": misfit, "converged": True,
            "components": [{"R": radius, "weight": 0.9, "intensity_share": share}],
            "at_bounds": [{"parameter": "R", "bound": "upper", "component": 0}] if bound else [],
            "intervals": {"R_1": {"68": [radius - half, radius + half]}}}


def test_the_main_population_is_the_one_with_most_of_the_curve_not_the_largest_amplitude() -> None:
    two = {"components": [{"R": 30.0, "weight": 0.98, "intensity_share": 0.2},
                          {"R": 3.0, "weight": 0.02, "intensity_share": 0.75}]}
    assert main_population(two) == 1 and not negligible(two, 0)
    assert intensity_share({"weight": 0.3}) == 0.3  # a record without the share: the normalised amplitude
    old = {"components": [{"R": 30.0, "weight": 0.995}, {"R": 3.0, "weight": 0.005}]}
    assert main_population(old) == 0 and negligible(old, 1)


def test_the_range_of_r_over_the_probable_models_is_given_only_when_it_says_more_than_the_fit() -> None:
    solutions = [_solution("sphere", 7.2, 0.6), _solution("upright", 8.4, 0.25), _solution("random", 6.1, 0.04)]
    assert model_spread(solutions) == {"low": 7.2, "high": 8.4, "models": 2, "weight": 0.85}
    assert model_spread([_solution("sphere", 7.2, 0.6), _solution("upright", 7.3, 0.3)]) is None  # within ±0.1
    assert model_spread([_solution("sphere", 7.2, 0.6), _solution("sphere", 9.0, 0.3)]) is None  # one model
    assert model_spread([_solution("sphere", 7.2, 0.6), _solution("upright", 50.0, 0.3, bound=True)]) is None
    poor = [_solution("sphere", 7.2, 0.6), _solution("upright", 9.5, 0.2, misfit="systematic"),
            _solution("random", 7.9, 0.1)]
    assert model_spread(poor) == {"low": 7.2, "high": 7.9, "models": 2, "weight": 0.7}  # the poor fit left out


def test_one_value_per_model_and_the_reported_one_among_them() -> None:
    split = [_solution("sphere", 5.0, 0.40), _solution("sphere", 9.0, 0.06),  # a second mode of the reported model
             *(_solution("cylinder", radius, 0.04) for radius in (6.2, 6.4, 6.6))]  # 0.12 split over three modes
    assert model_spread(split) == {"low": 5.0, "high": 6.2, "models": 2, "weight": pytest.approx(0.58)}  # 0.46 + 0.12
    pinned = [_solution("sphere", 7.2, 0.6, bound=True), _solution("upright", 8.4, 0.25), _solution("random", 6.1, 0.1)]
    assert model_spread(pinned) is None  # the reported R is at a bound: no range around it
    poor = [_solution("sphere", 10.0, 0.6, misfit="poor"), _solution("upright", 6.0, 0.25),
            _solution("random", 7.0, 0.1)]
    assert model_spread(poor) is None  # a range of the others would not contain the reported R
    recorded = [dict(_solution("sphere", 5.0, 0.30), diagnostics={"composition_probability": 0.55}),
                dict(_solution("sphere", 5.1, 0.25), diagnostics={"composition_probability": 0.55}),
                dict(_solution("upright", 6.0, 0.2), diagnostics={"composition_probability": 0.45})]
    assert model_spread(recorded)["weight"] == 1.0  # the compositions' recorded weights
    unfinished = [_solution("sphere", 7.2, 0.6), dict(_solution("upright", 9.0, 0.3), converged=False)]
    assert model_spread(unfinished) is None  # a rival that did not converge gives no value
    assert model_spread([dict(_solution("sphere", 7.2, 0.6), converged=False), _solution("upright", 9.0, 0.3)]) is None


def test_the_card_and_the_point_to_check_give_the_range() -> None:
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    solutions = [_solution("sphere", 7.2, 0.6), _solution("upright cylinder", 8.4, 0.3)]
    for item in solutions:
        item["components"][0].update(type=item["model"], D=None)
    rows = {row.name: row for row in gisaxs_rows({"gisaxs": {"fit": {"solutions": solutions, "chosen": 0}}})}
    assert "7.2–8.4 nm over the probable models" in rows["R"].value
    assert "2 probable models (90 % of the weight)" in rows["R"].tip
    for item, distance in zip(solutions, (40.0, 52.0)):
        item["components"][0]["D"] = distance
        item["intervals"]["D_1"] = {"68": [distance - 1, distance + 1]}
    rows = {row.name: row for row in gisaxs_rows({"gisaxs": {"fit": {"solutions": solutions, "chosen": 0}}})}
    assert rows["D"].value == "40 nm · 40–52 nm over the probable models" and "the distance depends" in rows["D"].tip


def test_the_point_to_check_on_the_model_says_how_far_r_moves() -> None:
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.application import PipelineOptions
    from src.gimap.features.assistant.presentation.guided_words import words
    from tests.test_guided_gisaxs import DATA, GALAXI, FakeFitter, _geometry, _row

    class TwoModels(FakeFitter):
        def __call__(self, q, intensity, sigma, *, components=(), report=None, cancelled=None, cut_qz=None,
                     grazing=None):
            self.calls.append({"points": len(q), "components": components, "q_min": float(np.min(q))})
            return [_row(q, intensity, sigma, 1, "sphere", 7.18, 16.9, 1.2, probability=0.6),
                    _row(q, intensity, sigma, 2, "vertical_cylinder", 8.4, 17.5, 1.3, probability=0.3)]

    session = open_headless_session(DATA / GALAXI["frame"], saved_profiles=False)
    try:
        session.catalog.fitter = TwoModels()
        report = session.run_pipeline(PipelineOptions(technique="gisaxs", geometry=_geometry(),
                                                      incidence_deg=GALAXI["incidence_deg"]))
    finally:
        session.close()
    point = next(item for item in report["needs_attention"] if item["item"] == "model")
    assert ("Over the probable models, R of the population that accounts for most of the curve lies between 7.18 "
            "and 8.4 nm (2 models, 90 % of the weight).") in point["why"]
    apply_language("zh")
    try:
        assert "介于 7.18 与 8.4 nm 之间（2 个模型，占权重的 90 %）" in words(point["why"])
    finally:
        apply_language(DEFAULT_LANGUAGE)

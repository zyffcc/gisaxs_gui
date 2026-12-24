"""The Methods and Results paragraphs of a solution of Predict parameters (``application.predict_methods``): how the
network, least squares and the posterior found it; its values as the Results table gives them (68 % intervals of the
posterior, or ± the least-squares error when the sampling did not converge); "not determined" for a value at a bound,
one spread over its range and a D without neighbour order; the other solutions that keep a share of the weight; every
template in Chinese. Invented solutions and curves."""

from __future__ import annotations

import numpy as np

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.application import predict_methods as pm
from src.gimap.features.fitting.application.single_fit import FitData, FitModel, evaluate, new_component
from src.gimap.features.fitting.application.single_predict import Predicted

Q = np.geomspace(0.05, 1.5, 200)
MODEL = FitModel((new_component("sphere", radius=6.0, distance=50.0),)).with_values(
    {(0, "Int"): 4000.0, (0, "sigma_R"): 0.2, (0, "sigma_nn"): 0.3})
VALUES = {"R_1": (6.0, 6.02, 5.9, 6.2, 5.8, 6.3, 0.1), "sigma_R_1": (0.2, 0.2, 0.18, 0.22, 0.16, 0.24, 0.01),
          "D_1": (50.0, 50.1, 48.0, 52.0, 46.0, 54.0, 1.0), "sigma_nn_1": (0.3, 0.3, 0.28, 0.32, 0.26, 0.34, 0.01)}


def _data(model=MODEL):
    clean = evaluate(model, Q)
    return FitData(Q, clean, 0.03 * clean)


def _solution(probability=0.7, flags=(), values=None, tried=None, model=MODEL, chi2=1.1, name="sphere (S)"):
    return Predicted(model, chi2, name, probability, dict(values or VALUES), tuple(flags), 300.0,
                     {"fitted": Q.size, "given": Q.size}, tried)


def _zh(text):
    return translate(text, "zh") or text


def test_a_solution_says_how_predict_found_it_and_its_68_percent_intervals():
    reported, other = _solution(0.7), _solution(0.25, name="sphere")  # (another model: no paracrystal)
    text = pm.predict_methods_text(reported, _data(), solutions=(reported, other))
    methods, results, check = text.split("\n\n")
    assert methods.startswith("The curve (200 points, |q| = 0.05–1.5 nm⁻¹) was fitted with GIMaP")
    assert "spheres with a Gaussian number distribution of radii and a one-dimensional paracrystal" in methods
    assert pm.PROPOSED in methods and "the network gave the starting points, not the values" in methods
    assert pm.SAMPLED in methods and pm.INTERVALS in methods and pm.NOT_MODEL in methods
    assert "SHA-256" not in text and "seed" not in text  # (in the records, not in the paragraphs)
    assert results.startswith("The fit gave R = 6.00 nm (68 % interval 5.90–6.20 nm), σR/R = 0.200 (68 % interval ")
    assert "D = 50.0 nm (68 % interval 48.0–52.0 nm)" in results and "χ²ᵣ = 1.1, 200 points" in results
    assert "Other models keep 25 % of the weight (this solution 70 %)" in results
    assert check.startswith("Before quoting these values (not part of the paragraphs): ") and pm.CHOOSE in check
    # A rival under the share that asks for a choice is said in Results, with nothing to check first.
    alone = pm.predict_methods_text(reported, _data(), solutions=(reported, _solution(0.1, name="sphere")))
    assert "keep 10 % of the weight" in alone and "Before quoting" not in alone
    # Two solutions of the same model with other values: said as such, and compared before quoting.
    modes = pm.predict_methods_text(reported, _data(), solutions=(reported, _solution(0.22), _solution(0.06)))
    assert "Other solutions of the same model, with other values, keep 22 % and 6 % of the weight" in modes
    assert pm.COMPARE in modes and pm.CHOOSE not in modes and "Other models" not in modes
    # No finite χ²ᵣ, or no points: no paragraph rather than a wrong one.
    assert pm.predict_methods_text(_solution(chi2=float("nan")), _data()) == ""
    # Chinese: every template of the module, and the paragraphs begin in Chinese.
    assert [template for template in pm.TEMPLATES if not translate(template, "zh")] == []
    assert pm.predict_methods_text(reported, _data(), solutions=(reported,), translate=_zh).startswith("曲线（")


def test_least_squares_errors_when_the_sampling_did_not_converge_and_not_determined_values():
    flags = ("bic", "at_bound:sigma_nn_1")
    model = MODEL.with_values({(0, "sigma_nn"): MODEL.components[0].params["sigma_nn"].upper})
    text = pm.predict_methods_text(_solution(0.9, flags, tried=1, model=model), _data(model))
    methods, results = text.split("\n\n")
    assert pm.PROPOSED_GIVEN in methods and pm.BY_BIC_ALONE in methods and pm.INTERVALS not in methods
    assert "R = 6.00 ± 0.10 nm" in results and "68 % interval" not in results
    assert "D not determined (σnn/D at the upper end of its range: no neighbour order)" in results
    assert "σnn/D not determined (at the upper end of its range" in results
    spread = pm.predict_methods_text(_solution(1.0, ("low_ess", "unconstrained:sigma_R_1")), _data())
    assert pm.INTERVALS_FEW in spread
    assert "σR/R not determined by the curve (its 68 % interval spans most of its range)" in spread


def test_the_shape_given_the_solution_not_first_and_a_poor_fit_are_said():
    first, chosen = _solution(0.6, name="sphere"), _solution(0.4, chi2=40.0)
    data = _data(MODEL.with_values({(0, "R"): 9.0}))  # (the curve of other particles: the solution misses it)
    text = pm.predict_methods_text(chosen, data, solutions=(first, chosen), shape="sphere")
    assert "starting values for one population of spheres (the particle shape given by the user)" in text
    assert "This is not the most probable solution: that one has 60 % of the weight." in text
    assert pm.POOR_STATED.format(limit="10") in text
    check = text.split("\n\n")[-1]
    assert check.startswith("Before quoting these values") and "Poor fit." in check and pm.CHOOSE in check


def test_the_first_solution_is_named_by_how_the_solutions_are_ordered() -> None:
    """Predict orders its solutions by probability: "best" beside χ²ᵣ read as the lowest χ²ᵣ while the second had a
    lower one. The first is "most probable" (BIC: "highest BIC weight"), and a later one with a lower χ²ᵣ is named
    with the reason; solutions without a probability (a χ² order) stay "best"."""
    from types import SimpleNamespace

    from src.gimap.features.fitting.presentation.single.predict_texts import first_by, lower_chi2_note

    def solution(chi2, probability, flags=()):
        return SimpleNamespace(chi2=chi2, probability=probability, flags=flags, label="Sphere")

    ranked = [solution(1.21, 0.51), solution(1.15, 0.49)]
    assert first_by(ranked[0]) == "probability" and first_by(solution(1.2, 0.6, ("bic",))) == "bic"
    assert first_by(solution(1.2, None)) == "chi2"
    note = lower_chi2_note(ranked)
    assert note.startswith(" Sphere #2 has a lower χ²ᵣ (1.15)") and "counts a model error" in note
    assert lower_chi2_note([solution(1.151, 0.5), solution(1.149, 0.5)]) == ""  # (the same digits shown)
    assert first_by(solution(1.2, 0.6, ("bic:compositions",))) == "bic"
    assert lower_chi2_note(ranked[::-1]) == "" and lower_chi2_note([solution(1.2, None), solution(1.1, None)]) == ""



def test_a_solution_that_fits_terms_model_held_off_says_so_with_the_way_back():
    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.presentation.single.predict_texts import FREED, freed_note

    held = fm.FitModel((fm.new_component("sphere", radius=5.0),)).with_parameter(
        ("globals", "res_amplitude"), value=0.0, free=False)
    both = held.with_parameter(("globals", "res_amplitude"), free=True).with_parameter(
        ("globals", "diffuse_amplitude"), value=1.0, free=True)
    assert freed_note(held, both) == FREED[("res_amplitude", "diffuse_amplitude")]
    assert "set them to 0, fixed, and Refine" in freed_note(held, both)
    assert freed_note(held, held) == "" and freed_note(None, both) == ""  # (a default model: nothing the person set)
    assert freed_note(both, held) == ""

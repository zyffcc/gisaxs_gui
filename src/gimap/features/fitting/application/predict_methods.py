"""A Methods and a Results paragraph for a solution of Predict parameters (Fitting ▸ Results ▸ Copy Methods Text
before any Refine; the report of Run Automatic Analysis on a GISAXS cut; Physics and Methods 9.13).

The curve, the model, the scattering geometry and the q resolution are said with the sentences of a Refine fit
(``fit_methods``), so that a solution and a refinement of the same model read alike. Then how Predict parameters found
the solution: the network proposes compositions and starting values, bounded least squares refines them against the
curve, the posterior sampled around the best solutions compares them by their evidence (by BIC when the sampling did
not converge). The values are those of the Results table: the refined value with the central 68 % of the posterior
(extended to include the refined value), or ± the least-squares 1σ error when the sampling did not converge. A value
at a bound of its range, a value whose interval spans most of its range and a D without neighbour order begin with
"not determined". Other solutions that keep a share of the weight are said in the Results paragraph; what to check
before quoting follows the paragraphs on a line of its own. The network's file, its SHA-256 and the seed are in the
records, not in the paragraphs.

A solution is any object with ``model``, ``chi2``, ``probability``, ``intervals``, ``flags``, ``points`` and
``tried`` (``solution_export``'s contract; ``single_predict.Predicted``, Fitting's ``Solution``).
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import Callable, Optional, Sequence

import numpy as np

from src.gimap.shared import fit_names
from src.gimap.shared.methods_text import Listing, Phrase, render
from src.gimap.shared.numbers import format_number

from ..domain.fit_edges import bound_side
from ..domain.fit_model import grazing, parameter_info, reflected_paths
from ..domain.posterior.refine import MODEL_ERROR_FLOOR
from .fit_methods import (
    AT_END, CHECK_FIRST, DIAMETER_FAMILIES, FAMILY_WORDS, LOWER_END, NAMED_VALUE, NO_ORDER_SAID, NOT_DETERMINED,
    NOT_SAID, OBJECTIVE_LOG, OBJECTIVE_SIGMA, POOR_STATED, RESULTS_ONE, RESULTS_POPULATION, RESULTS_QUALITY,
    SYSTEMATIC_STATED, UPPER_END, _curve_sentences, _g, _geometry_sentences, _held_sentences, _joined, _listed,
    _model_sentences, _resolution_sentences, _unit,
)
from .fit_quality import POOR_CHI2, POOR_FIT, PRECISE_DATA, SYSTEMATIC_FIT, solution_verdict
from .fit_uncertainty import disordered_distances
from .solution_export import (at_bound_paths, intervals_by_path, open_radius_paths, second_search_paths, sizeless_paths,
                              unconstrained_paths)

PROPOSED = ("A neural network (a conditional normalising flow) trained on simulated cuts proposed particle "
            "compositions (how many populations, of which shape, each with or without a one-dimensional paracrystal "
            "structure factor) and their starting values.")
PROPOSED_SHAPE = ("A neural network (a conditional normalising flow) trained on simulated cuts proposed starting "
                  "values for one population of {shape} (the particle shape given by the user), with and without a "
                  "one-dimensional paracrystal structure factor.")
PROPOSED_GIVEN = ("A neural network (a conditional normalising flow) trained on simulated cuts proposed starting "
                  "values for this model (given by the user).")
FREE_REFLECTION = "No substrate was given: the reflection coefficient r was fitted."
WITH_MODEL_ERROR = ("The reported values are those of the same fit with the posterior's smooth model error added to σ, "
                    "as the fit with the curve's σ alone lay outside the posterior.")
REFINED = ("Each proposal was refined against the measured curve by bounded least squares (trust-region "
           "reflective), minimising {objective}; the network gave the starting points, not the values.")
OBJECTIVE_ESTIMATED = ("χ² = Σ((I − M)/σ)², M the model and σ a relative error estimated from the scatter of ln I "
                       "(the curve has no point errors)")
SAMPLED = ("Around the best solutions the posterior of the parameters was sampled by importance sampling, and the "
           "solutions were compared by their evidence.")
SAMPLED_ALONE = "Around the solution the posterior of the parameters was sampled by importance sampling."
INTERVALS = ("The values are the refined values; their intervals are the central 68 % of the posterior, extended to "
             "include the refined value.")
INTERVALS_FEW = ("The values are the refined values; their intervals are the central 68 % of the posterior, extended "
                 "to include the refined value, and are approximate: the posterior had few effective samples.")
BY_BIC = ("The posterior sampling did not converge: the solutions were compared by the Bayesian information "
          "criterion (BIC), and the uncertainties are 1σ errors from the covariance matrix of the least-squares fit, "
          "scaled by χ²ᵣ when it is above 1.")
BY_BIC_ALONE = ("The posterior sampling did not converge: the uncertainties are 1σ errors from the covariance matrix "
                "of the least-squares fit, scaled by χ²ᵣ when it is above 1.")
NOT_MODEL = "These uncertainties do not include the choice of model (shape, size distribution, structure factor)."
INSIDE_LAYER = ("The network knows particles on a surface: its proposals were refined by least squares with the "
                "particles on the top surface of the same layers, without sampling the posterior, and the best "
                "solutions of every composition were then refined again by bounded least squares with the particles "
                "inside the layer, starting from their values.")
INSIDE_COMPARED = ("The solutions were compared by the Bayesian information criterion (BIC) of that refinement, with a "
                   "model error of {floor} % of the intensity added to σ, and the uncertainties are 1σ errors from the "
                   "covariance matrix of its least-squares fit, scaled by χ²ᵣ when it is above 1.")
INSIDE_ALONE = ("The uncertainties are 1σ errors from the covariance matrix of the least-squares fit inside the layer, "
                "scaled by χ²ᵣ when it is above 1.")
INTERVAL_VALUE = "{name} = {value}{unit} (68 % interval {low}–{high}{unit})"
SPREAD_OUT = "{name} not determined by the curve (its 68 % interval spans most of its range)"
SIZELESS = "{name} not determined (this fit {value}{unit}; the radius of these particles is not determined)"
"""A D whose particles' radius is not determined (``solution_export.sizeless_paths``): a D belongs to particles of a
size."""
OPEN_RADIUS = {
    "qzR_fail": "{name} not determined (this fit {value}{unit}; the model does not describe this q_z·R)",
    "qzR_cov": "{name} not determined (this fit {value}{unit}; its interval is not calibrated at this q_z·R)"}
"""A radius the run calls not determined (``solution_export.open_radius_paths``), with the flag's reason; a reason of
its own (another value, a bound, an interval over most of the range) is said instead."""


def run_open_flags(shape, level) -> frozenset:
    """The q_z·R flags with which the automatic analysis calls a radius not determined: ``qzR_fail`` always,
    ``qzR_cov`` unless the run states the error such radii have (``fit_names.stated_radius_error``: the shape given,
    level 3; the Results card's rule, Physics and Methods 8.5)."""
    return frozenset({"qzR_fail"} | (set() if fit_names.stated_radius_error(shape, level) else {"qzR_cov"}))
SEARCHED = ("{name} not determined (this fit {value}{unit}; a second search of the same model that fits about as well "
            "gives {other}{unit})")
SEARCHED_BETTER = ("{name} not determined (this fit {value}{unit}; a second search of the same model that fits better "
                   "gives {other}{unit})")
"""A value the second search places elsewhere (``solution_export.second_search_paths``): both values, neither first."""
SECOND_SEARCH = ("The composition of this solution was searched a second time from other network proposals: a radius "
                 "or distance that a solution of that search with a BIC at most {limit} higher, or lower, places more "
                 "than 25 % away and outside this solution's 95 % interval is reported as not determined.")
DIAMETER_INTERVAL = "2R = {value} nm (68 % interval {low}–{high} nm)"
RIVALS = ("Other models keep {weights} of the weight (this solution {weight}): the curve alone does not single out "
          "this model.")
MODES = "Other solutions of the same model, with other values, keep {weights} of the weight (this one {weight})."
NOT_FIRST = "This is not the most probable solution: that one has {weight} of the weight."
CHOOSE = ("Other models keep a comparable share of the weight: choose the model that agrees with what is known of "
          "the sample before quoting one set of values.")
COMPARE = ("Another solution of the same model, with other values, keeps a comparable share of the weight: compare "
           "the two before quoting one set of values.")

RIVAL_SHARE = 0.05
"""Another solution with at least this share of the weight is said in the Results paragraph."""
COMPARABLE = 0.2
"""Another solution with at least this share asks for a choice before quoting (as Run Automatic Analysis asks for a
model choice, ``gisaxs_choice.ASK_PROBABILITY``)."""


def _percent(probability: float) -> str:
    return f"{100.0 * probability:.0f} %"


def _points(solution, data) -> tuple[int, Optional[float]]:
    """(points fitted, lowest q fitted when points below the network's window were left out) of a solution."""
    points = getattr(solution, "points", None)
    if isinstance(points, dict):
        fitted, q_min = points.get("fitted"), points.get("q_min")
    else:
        fitted, q_min = (points[0] if points else None), getattr(solution, "q_min", None)
    return (int(fitted) if fitted else int(data.q.size)), (float(q_min) if q_min else None)


def _fitted(data, q_min):
    """The points the solution was fitted on: those at or above ``q_min`` (all without one)."""
    if q_min is None:
        return data
    keep = np.abs(np.asarray(data.q, float)) >= q_min * (1 - 1e-12)
    return dataclasses.replace(data, q=data.q[keep], intensity=data.intensity[keep],
                               sigma=None if data.sigma is None else data.sigma[keep],
                               dq=None if getattr(data, "dq", None) is None else data.dq[keep])


def _value(component, index, key, best, row, by_bic: bool, edges, spread, unordered, searched=None,
           sizeless=(), opened=None, stated=None, poor=False) -> list:
    info = parameter_info(component, key)
    unit, path = _unit(info), (index, key)
    if path in unordered:
        return [Phrase(NO_ORDER_SAID)]
    if path in (searched or {}) and math.isfinite(searched[path][0]):
        other, difference = searched[path]
        return [Phrase(SEARCHED_BETTER if difference < 0 else SEARCHED,
                       {"name": info.label, "value": _g(best, 3), "other": _g(other, 3), "unit": unit})]
    if path in edges:
        end = LOWER_END if bound_side(component.params[key]) == "lower" else UPPER_END
        return [Phrase(AT_END, {"name": info.label, "end": Phrase(end), "value": _g(best, 3), "unit": unit})]
    if path in spread:
        return [Phrase(SPREAD_OUT, {"name": info.label})]
    if path in (opened or {}):  # (after the reasons of its own, which say more; before a stated error, which it voids)
        return [Phrase(OPEN_RADIUS[opened[path]], {"name": info.label, "value": _g(best, 3), "unit": unit})]
    if path in (stated or {}) and not poor and fit_names.error_holds(best, row[2], row[3], stated[path]):
        return [Phrase(fit_names.STATED_RADIUS, {"name": info.label, "value": fit_names.two_digits(best), "unit": unit,
                                                 "percent": f"{100 * stated[path]:.0f}"})]
    if path in sizeless:
        return [Phrase(SIZELESS, {"name": info.label, "value": _g(best, 3), "unit": unit})]
    if poor:  # (a fit that does not describe the curve: the value without an interval; POOR_STATED says why)
        return [Phrase(NAMED_VALUE, {"name": info.label, "value": _g(best, 3), "unit": unit})]
    low, high, error = row[2], row[3], row[6] if len(row) > 6 else None
    if by_bic and not (error is not None and math.isfinite(error) and error > 0 and math.isfinite(best)):
        return [Phrase(NOT_DETERMINED, {"name": info.label})]  # (the Methods say least-squares errors: none here)
    if by_bic:
        said = [Phrase(NAMED_VALUE, {"name": info.label, "value": format_number(best, error),
                                     "unit": unit})]
        if key == "R" and component.family in DIAMETER_FAMILIES:
            said.append(Phrase(NAMED_VALUE, {"name": "2R", "value": format_number(2 * best, 2 * error),
                                             "unit": unit}))
        return said
    if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
        return [Phrase(NOT_DETERMINED, {"name": info.label})]
    value, low_text, high_text = fit_names.interval_values(best, low, high)
    said = [Phrase(INTERVAL_VALUE, {"name": info.label, "value": value, "low": low_text, "high": high_text,
                                    "unit": unit})]
    if key == "R" and component.family in DIAMETER_FAMILIES:
        value, low_text, high_text = fit_names.interval_values(2 * best, 2 * low, 2 * high)
        said.append(Phrase(DIAMETER_INTERVAL, {"value": value, "low": low_text, "high": high_text}))
    return said


def _view(solution):
    """``solution`` with its intervals as (name, values) pairs, as ``solution_export`` reads them (``Predicted``
    holds them in a dict)."""
    intervals = getattr(solution, "intervals", ()) or ()
    if not isinstance(intervals, dict):
        return solution
    return SimpleNamespace(model=solution.model, intervals=tuple(intervals.items()),
                           flags=tuple(getattr(solution, "flags", ()) or ()),
                           diagnostics=getattr(solution, "diagnostics", None) or {})


def _population_values(solution, index, by_bic: bool, open_flags=frozenset(), stated_error=None, poor=False) -> list:
    solution = _view(solution)
    model = solution.model
    component = model.components[index]
    reported = intervals_by_path(solution)
    edges, spread, searched = at_bound_paths(solution), unconstrained_paths(solution), second_search_paths(solution)
    sizeless, opened = sizeless_paths(solution, open_flags), open_radius_paths(solution, open_flags)
    unordered = set(disordered_distances(model, None, ended=tuple(edges)))
    stated = dict.fromkeys(open_radius_paths(solution, {"qzR_cov"}), stated_error) if stated_error else {}
    out = []
    for key in component.keys():
        parameter, path = component.params[key], (index, key)
        if key in NOT_SAID or not parameter.free or parameter.tie or path not in reported:
            continue
        out += _value(component, index, key, float(parameter.value), reported[path], by_bic, edges, spread,
                      unordered, searched, sizeless, opened, stated, poor)
    return out


def _free(model) -> int:
    return sum(1 for _path, parameter in model.parameters() if parameter.free and not parameter.tie)


def methods_sentences(solution, data, *, shape: str = "", sigma_estimated: bool = False, solutions=(),
                      curve=None, side: str = "mean", excluded=()) -> list:
    """The sentences of the Methods paragraph of ``solution`` on ``data`` (its curve: q in nm⁻¹), in order.
    ``shape``: the particle shape the person gave (one population of it, with and without a paracrystal);
    ``solutions``: every solution of the run, the reported one among them."""
    model = solution.model
    _count, q_min = _points(solution, data)  # (points below the network's q window were left out: those fitted)
    sentences = _curve_sentences(model, _fitted(data, q_min), curve, side, excluded)
    sentences += _model_sentences(model) + _geometry_sentences(model) + _resolution_sentences(model)
    geometry = grazing(model)
    if geometry is not None and getattr(geometry, "mode", "") == "two_path" and reflected_paths(model):
        sentences.append(Phrase(FREE_REFLECTION))
    if shape:
        sentences.append(Phrase(PROPOSED_SHAPE, {"shape": Phrase(FAMILY_WORDS.get(shape, shape))}))
    elif getattr(solution, "tried", None) == 1:
        sentences.append(Phrase(PROPOSED_GIVEN))
    else:
        sentences.append(Phrase(PROPOSED))
    objective = (OBJECTIVE_ESTIMATED if sigma_estimated else OBJECTIVE_LOG if data.sigma is None else OBJECTIVE_SIGMA)
    sentences.append(Phrase(REFINED, {"objective": Phrase(objective)}))
    flags = {str(flag).split(":", 1)[0] for flag in getattr(solution, "flags", ()) or ()}
    if "model_error" in flags:
        sentences.append(Phrase(WITH_MODEL_ERROR))
    if "inside_layer" in flags:
        sentences.append(Phrase(INSIDE_LAYER))
        floor = (getattr(solution, "diagnostics", None) or {}).get("model_error_floor", MODEL_ERROR_FLOOR)
        sentences.append(Phrase(INSIDE_COMPARED, {"floor": f"{100 * float(floor):g}"})
                         if len(tuple(solutions)) > 1 else Phrase(INSIDE_ALONE))
    elif "bic" in flags:
        sentences.append(Phrase(BY_BIC if len(tuple(solutions)) > 1 else BY_BIC_ALONE))
    else:
        sentences.append(Phrase(SAMPLED if len(tuple(solutions)) > 1 else SAMPLED_ALONE))
        sentences.append(Phrase(INTERVALS_FEW if "low_ess" in flags else INTERVALS))
    second = (getattr(solution, "diagnostics", None) or {}).get("second_search") or {}
    if second.get("seed") is not None:  # (the seed is in the record, not in the paragraph)
        sentences.append(Phrase(SECOND_SEARCH, {"limit": f"{float(second.get('bic_limit') or 0):.3g}"}))
    sentences.append(Phrase(NOT_MODEL))
    return sentences + _held_sentences(model)


def _verdict(solution, data, sigma_estimated: bool = False) -> tuple[str, float]:
    """``solution_verdict`` on the points fitted; none on a σ estimated from the curve (as the run's rows)."""
    if sigma_estimated:
        return "", math.nan
    _fitted_count, q_min = _points(solution, data)
    try:
        return solution_verdict(solution.model, _fitted(data, q_min), float(solution.chi2))
    except (TypeError, ValueError):
        return "", math.nan


def _weight(solution) -> Optional[float]:
    """A solution's share of the weight (evidence or BIC), None when it has no finite one."""
    value = getattr(solution, "probability", None)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
        else None


def _composition(solution) -> str:
    return str(getattr(solution, "composition", "") or getattr(solution, "name", "") or "")


def _others(solution, solutions) -> tuple[list, list]:
    """(the weights of other models, those of other solutions of the same model) among ``solutions``, largest first."""
    models, modes = [], []
    for other in solutions:
        weight = _weight(other)
        if other is solution or weight is None:
            continue
        same = _composition(other) and _composition(other) == _composition(solution)
        (modes if same else models).append(weight)
    return sorted(models, reverse=True), sorted(modes, reverse=True)


def _weights(values) -> Listing:
    return Listing(tuple(_percent(value) for value in values))


def results_sentences(solution, data, *, solutions=(), sigma_estimated: bool = False, open_flags=frozenset(),
                      stated_error=None) -> list:
    """The sentences of the Results paragraph: each population's values, χ²ᵣ, what the fit says of the curve and the
    other models and solutions that keep a share of the weight. ``open_flags``: the kinds of flag after which the
    caller calls a radius not determined (``solution_export.open_radius_paths``); ``stated_error``: the relative error
    the caller states for a radius flagged ``qzR_cov`` (``fit_names.stated_radius_error``), said with it while its
    68 % interval is narrower."""
    model = solution.model
    by_bic = "bic" in {str(flag).split(":", 1)[0] for flag in getattr(solution, "flags", ()) or ()}
    _count, q_min = _points(solution, data)
    quality = {"chi2": _g(float(solution.chi2), 3), "points": int(_fitted(data, q_min).q.size), "free": _free(model)}
    verdict, percent = _verdict(solution, data, sigma_estimated)
    poor = verdict == "poor"
    if len(model.components) == 1:
        values = _population_values(solution, 0, by_bic, open_flags, stated_error, poor)
        sentences = [Phrase(RESULTS_ONE, {"values": _listed(values), **quality})] if values else \
            [Phrase(RESULTS_QUALITY, quality)]
    else:
        sentences = [Phrase(RESULTS_POPULATION, {"n": index + 1, "family": Phrase(FAMILY_WORDS.get(c.family, c.family)),
                                                 "values": _listed(values)})
                     for index, c in enumerate(model.components)
                     if (values := _population_values(solution, index, by_bic, open_flags, stated_error, poor))]
        sentences.append(Phrase(RESULTS_QUALITY, quality))
    if verdict == "poor":
        sentences.append(Phrase(POOR_STATED, {"limit": f"{POOR_CHI2:g}"}))
    elif verdict == "systematic":
        sentences.append(Phrase(SYSTEMATIC_STATED))
    elif verdict == "precise" and math.isfinite(percent):
        sentences.append(Phrase(PRECISE_DATA, {"percent": f"{percent:.2g}"}))
    weight = _weight(solution)
    models, modes = _others(solution, solutions)
    if weight is not None and (models or modes):
        if max(models + modes) > weight:
            sentences.append(Phrase(NOT_FIRST, {"weight": _percent(max(models + modes))}))
        kept = [value for value in models if value >= RIVAL_SHARE]
        if kept:
            sentences.append(Phrase(RIVALS, {"weights": _weights(kept), "weight": _percent(weight)}))
        kept = [value for value in modes if value >= RIVAL_SHARE]
        if kept:
            sentences.append(Phrase(MODES, {"weights": _weights(kept), "weight": _percent(weight)}))
    return sentences


def _cautions(solution, data, solutions, sigma_estimated: bool = False) -> list[str]:
    verdict, _percent_off = _verdict(solution, data, sigma_estimated)
    said = [{"poor": POOR_FIT, "systematic": SYSTEMATIC_FIT}[verdict]] if verdict in ("poor", "systematic") else []
    if _weight(solution) is not None:
        models, modes = _others(solution, solutions)
        if models and models[0] >= COMPARABLE:
            said.append(CHOOSE)
        if modes and modes[0] >= COMPARABLE:
            said.append(COMPARE)
    return said


def _usable(solution, data) -> bool:
    """A solution with a finite χ²ᵣ and points to say (else no paragraph rather than a wrong one)."""
    chi2 = getattr(solution, "chi2", None)
    if not isinstance(chi2, (int, float)) or not math.isfinite(chi2) or data is None:
        return False
    return bool(_fitted(data, _points(solution, data)[1]).q.size)


def predict_methods_text(solution, data, *, solutions: Sequence = (), shape: str = "", sigma_estimated: bool = False,
                         curve=None, side: str = "mean", excluded=(), translate: Callable[[str], str] = str,
                         open_flags=frozenset(), stated_error=None) -> str:
    """The Methods paragraph and, after a blank line, the Results paragraph of ``solution`` (q of ``data`` in nm⁻¹);
    then, on a line apart, what to check before quoting (``CHECK_FIRST``) when the fit misses the curve or another
    model or solution keeps a comparable weight. ``""`` for a solution without a finite χ²ᵣ or points.
    ``open_flags``, ``stated_error``: as ``results_sentences`` (Run Automatic Analysis gives its own)."""
    if solution is None or not _usable(solution, data):
        return ""
    solutions = tuple(solutions) or (solution,)
    methods = methods_sentences(solution, data, shape=shape, sigma_estimated=sigma_estimated, solutions=solutions,
                                curve=curve, side=side, excluded=excluded)
    results = results_sentences(solution, data, solutions=solutions, sigma_estimated=sigma_estimated,
                                open_flags=open_flags, stated_error=stated_error)
    text = _joined(methods, translate) + "\n\n" + _joined(results, translate)
    cautions = _cautions(solution, data, solutions, sigma_estimated)
    if cautions:  # (each caution a sentence of its own, joined as the paragraphs join theirs)
        said = _joined([Phrase(item) for item in cautions], translate)
        text += "\n\n" + render(Phrase(CHECK_FIRST, {"caution": said}), translate)
    return text


TEMPLATES = (PROPOSED, PROPOSED_SHAPE, PROPOSED_GIVEN, REFINED, OBJECTIVE_ESTIMATED, SAMPLED, SAMPLED_ALONE,
             INTERVALS, INTERVALS_FEW, BY_BIC, BY_BIC_ALONE, NOT_MODEL, INTERVAL_VALUE, SPREAD_OUT, DIAMETER_INTERVAL,
             RIVALS, MODES, NOT_FIRST, CHOOSE, COMPARE, FREE_REFLECTION, WITH_MODEL_ERROR, SEARCHED, SEARCHED_BETTER,
             SECOND_SEARCH, SIZELESS, INSIDE_LAYER, INSIDE_COMPARED, INSIDE_ALONE, *OPEN_RADIUS.values(),
             fit_names.STATED_RADIUS)
"""Every template of this module that needs its translation (the others are ``fit_methods``')."""

__all__ = ["COMPARABLE", "RIVAL_SHARE", "TEMPLATES", "methods_sentences", "predict_methods_text", "run_open_flags",
           "results_sentences"]

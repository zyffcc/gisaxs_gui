"""Which solution of Predict parameters the automatic analysis reports, when it asks the person to choose, and how a
value at a bound of its range is said.

Predict parameters (Fitting's ``create_curve_fit``) gives the distinct solutions of a cut most probable first: GIMaP's
network proposes compositions and values, each solution is refined by least squares and weighted by its posterior
probability. The run reports the most probable solution (the first; the fit record keeps its index, ``chosen``).
When another composition has weight at least ``ASK_PROBABILITY``, the run asks the person to choose the model
(``rivals``). For the solutions of the same composition the curve does not strongly set apart from the reported one
(``SAME_MODEL_RATIO``), it compares R, h and D with their 68 % intervals.
A non-linear value that ended on a bound of its
range (``at_bounds`` of a solution, e.g. D at its upper bound) is not determined by the curve: a point to check.

The linear terms — the particle amplitudes, the Background and the beam tail's amplitude Tail A — cannot go below 0 and
are not in ``at_bounds``: one that ends at 0 is held there by that limit, which the report says for the reported
solution (``zero_terms``). A converged reported solution misses the curve when Fitting's Results would say so of it
(``misfit``, ``poor_fit``). A sphere or random cylinder fitted at q_z = 0 whose q_z·R at the cut is above
``QZ_R_LIMIT`` has a biased radius (``interface_caveat``, from the flag ``qzR``).
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Optional

from src.gimap.shared import fit_names
from src.gimap.shared.numbers import format_number

ASK_PROBABILITY = 0.2
"""Minimum weight for a competing composition."""
GIVEN_SHAPE_RADIUS_ERROR = fit_names.GIVEN_SHAPE_RADIUS_ERROR
"""(``fit_names.GIVEN_SHAPE_RADIUS_ERROR``: Run Automatic Analysis's Methods paragraph states it too.)"""
NEGLIGIBLE_SHARE = 0.01
"""A population with less of the intensity in a solution scatters too little to fix its R, h or D: its values are not
results, and other solutions placing them elsewhere is no finding."""
SAME_MODEL_DELTA_BIC = 6.0
SAME_MODEL_RATIO = math.exp(-SAME_MODEL_DELTA_BIC / 2)
SAME_MODEL_POOR_BIC = 10.0
"""Another solution of the reported composition is compared with it when the curve does not strongly prefer the
reported one (Kass & Raftery 1995): its BIC at its own optimum (with the model-error floor, ``diagnostics.mode_bic``)
is at most ``SAME_MODEL_DELTA_BIC`` above the reported solution's, or its weight is at least ``SAME_MODEL_RATIO``
(e^−3 ≈ 0.05) of the reported solution's, unless its BIC is more than ``SAME_MODEL_POOR_BIC`` above. Both, because
with few effective samples a posterior share can starve a mode that fits as well, or lift a poor one. An absolute
weight would miss a second mode that fits as well but drew fewer samples."""
BOUND_NAMES = {key: fit_names.NAMES[key] for key in ("R", "sigma_R", "h", "sigma_h", "D", "sigma_D", "sigma_nn",
                                                      "sigma_Res", "nu_Res")}
"""How a value at a bound is named: the names of Fitting's Model table (``shared/fit_names``; Tail w, Tail ν: the
beam tail), the same in the table, the flags and the decisions."""
AT_UPPER = "{name} at its upper bound"
AT_LOWER = "{name} at its lower bound"
"""How a value at a bound is said (one phrase per value; the interface translates them by these forms)."""
LENGTH_SCALE = "a length scale, not necessarily the particle spacing; check it with a model fit"
ORDERED_LENGTH = ("the strongest maximum of the cut; with an ordered structure (below) d and the lattice length come "
                  "from all its reflections")
"""What 2π/q* is when the maxima name an ordered structure: no model fit checks it then."""
RINGS_LENGTH = ("the strongest maximum of the cut, which for rings is not a spacing: the rings (below) give d and the "
                "lattice length from 2π/|q| of all their reflections")
"""What 2π/q* is when the maxima index rings in |q| (``shared.rod_ring_text``)."""
RISE_REASON = ("the cut falls from qy = 0 and rises to the end of the measured range: a side maximum the end of the "
               "detector cuts off (the correlation peak of particles, or a maximum of their form factor), beyond the "
               "|qy| from which the cut is highest; scattering near the edge of the detector rises too, which the "
               "image shows; a shorter sample-detector distance, or the frames in which the peak has moved inside "
               "the range, give its position")
"""What 2π/q* of a peak or shoulder of the cut is: a length the curve shows, which the form factor or the beam tail
can make as well as the interparticle correlation (BornAgain simulations without interference show a shoulder too)."""
ORDERED_NO_FIT = (
    "the maxima of the cut are Bragg reflections of an ordered structure, which a particle model does not describe: "
    "Fit Peaks in a Window (Analyze menu) gives their spacing and the lateral coherence length; if they come from "
    "particles after all, choose the particle shape and run again"
)
"""Why no particle model is fitted to a cut whose maxima name an ordered structure (``shared.mesophase``)."""
RINGS_NO_FIT = ("the maxima of the cut are rings of an ordered structure (domains of every orientation), which a "
                "particle model does not describe; if they come from particles after all, choose the particle shape "
                "and run again")
"""Why no particle model is fitted to a cut whose maxima index rings in |q|."""
POOR_CHI2 = 10.0
"""A converged reported solution whose χ²ᵣ is above this is a poor fit: it misses the curve by far more than the σ
of its points. The limit is Fitting's (``fitting/application/series_fit.POOR_CHI2``, for the same χ²ᵣ); features
import nothing of each other, so a test keeps the two equal."""
PRECISE_SHARE = 0.01
"""Deviations the noise does not explain of no more than this share of the intensity are the precision of the data,
not a misfit: Fitting's ``fit_quality.SYSTEMATIC_RELATIVE`` (a test keeps the two equal)."""
QZ_R_LIMIT = 1.7
"""q_z·R of the cut above which the form factor at q_z = 0 biases a sphere's radius: Fitting's ``refine.QZR_LIMIT``,
the limit of its flag ``qzR`` (features import nothing of each other, so a test keeps the two equal)."""
QZ_R = (
    "The reported solution ({model}) was fitted with the form factor at q_z = 0 (the effective interface), but at the "
    "cut's q_z = {qz} nm⁻¹ q_z·R is {values} for {names}, above {limit}: there that treatment biases the radius, "
    "usually too small."
)
QZ_R_HINT = (
    "Send to Fitting, enter αi, αf and λ of the cut under Model ▸ Grazing incidence and substrate and run Predict "
    "parameters again: spheres are then fitted with the exit-reflected path. Random cylinders stay at q_z = 0."
)
"""A reported solution with the flag ``qzR`` (``interface_caveat``)."""
LINEAR_TERMS = (("background", "Background"), ("resolution_amplitude", "Tail A"))
"""The linear terms of a solution's ``globals`` that can end at their non-negativity limit, as the report names them."""
INTERVAL_KEYS = ("R", "h", "D")
"""The values whose posterior intervals the report gives (per component: ``R_1``, ``h_2`` … of ``intervals``)."""


def _finite(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def probability(solution: Optional[dict]) -> float:
    """The solution's own weight. Older BIC records stored it under 'probability'."""
    row = solution or {}
    return _finite(row.get(fit_names.weight_key(row), row.get("probability")))


def model_probability(solution: Optional[dict]) -> float:
    """The recorded weight of this composition, or the solution's own weight in older records."""
    row = solution or {}
    diagnostics = row.get("diagnostics") or {}
    weight = diagnostics.get("composition_" + fit_names.weight_key(row))
    return probability(row) if weight is None else _finite(weight)


def weight_text(weight: float) -> str:
    """Show the recorded weight to two decimals, or a dash if the record has none."""
    return f"{weight:.2f}" if math.isfinite(weight) else "—"


def composition_modes(solution: dict, solutions=()) -> int:
    """Include modes omitted from the solution list when the fit recorded their count."""
    recorded = (solution.get("diagnostics") or {}).get("composition_modes") or 1
    model = solution.get("model")
    listed = sum(row.get("model") == model for row in solutions) if model else 0
    return max(recorded, listed)


def rivals(solutions: list[dict], reported: Optional[dict] = None) -> list[dict]:
    """One representative per competing model, selected by its solution weight."""
    if not solutions:
        return []
    model = (reported or solutions[0]).get("model")
    if not model:
        return []
    representatives = {}
    for row in solutions:
        other = row.get("model")
        if not other or other == model or not model_probability(row) >= ASK_PROBABILITY:
            continue
        previous = representatives.get(other)
        if previous is None or math.isnan(probability(previous)) or probability(row) > probability(previous):
            representatives[other] = row
    return list(representatives.values())


def misfit(solution: Optional[dict]) -> str:
    """What Fitting's Results would say of a converged solution, on the points it fitted with the σ of the cut (the
    row's ``misfit``, ``fitting/application/fit_quality.solution_verdict``): "poor" (χ²ᵣ above ``POOR_CHI2``),
    "systematic" (residuals on one side along stretches of the curve), "precise" (beyond the noise, but by no more
    than ``PRECISE_SHARE`` of the intensity: the data's precision) or "". A solution saved without it: "poor" when its
    χ²ᵣ is above ``POOR_CHI2``. A fit that did not converge is said as such: ""."""
    if not solution or not solution.get("converged", True):
        return ""
    word = solution.get("misfit")
    if word is not None:
        return str(word)
    chi2 = _chi2(solution)
    return "poor" if math.isfinite(chi2) and chi2 > POOR_CHI2 else ""


def no_measurement(solution: Optional[dict]) -> str:
    """"unconverged" or "poor" (χ²ᵣ above ``POOR_CHI2``) for a solution whose values are not measurements, else ""."""
    if not solution:
        return ""
    if not solution.get("converged", True):
        return "unconverged"
    return "poor" if misfit(solution) == "poor" else ""


def poor_fit(solution: Optional[dict]) -> bool:
    """A converged solution that misses the curve (``misfit``: "poor" or "systematic"), as Fitting's figure calls it a
    poor fit."""
    return misfit(solution) in ("poor", "systematic")


def zero_terms(solution: Optional[dict]) -> list[str]:
    """The names of the linear terms of ``globals`` that ended at 0 (``["Background"]``)."""
    values = (solution or {}).get("globals") or {}
    found = []
    for key, name in LINEAR_TERMS:
        try:
            if values.get(key) is not None and float(values[key]) <= 0.0:
                found.append(name)
        except (TypeError, ValueError):
            continue
    return found


def bound_phrases(solution: dict, particles: Optional[bool] = None) -> list[str]:
    """``["D at its upper bound", …]``: the values of a solution that ended on a bound of their range (empty when the
    fit did not say). With more than one component the component's number follows the name (``R (2)``).
    ``particles``: True, only the populations' values; False, only those of the whole curve (background, beam tail,
    resolution, diffuse term); None, all."""
    phrases = []
    many = len(solution.get("components") or ()) > 1
    for item in solution.get("at_bounds") or ():
        if particles is not None and (item.get("component") is not None) != particles:
            continue
        name = fit_names.display_name(str(item.get("parameter")), False)
        if many and item.get("component") is not None:
            name = f"{name} ({int(item['component']) + 1})"
        phrases.append((AT_UPPER if item.get("bound") == "upper" else AT_LOWER).format(name=name))
    return phrases


def bounds_text(solution: dict, particles: Optional[bool] = None) -> str:
    """The values at a bound, in one line ("" when none; ``particles`` as ``bound_phrases``)."""
    return ", ".join(bound_phrases(solution, particles))


def component_estimate(solution, key, index):
    precise = solution.get("least_squares_values") or {}
    name = f"{key}_{index + 1}"
    value = precise.get(name)
    components = solution.get("components") or ()
    if value is None and index < len(components):
        value = components[index].get(key)
    return value


def displayed_estimate(solution, key, index=None):
    """The value and reported 68 % interval in the units of a solution's display field."""
    intervals = solution.get("intervals") or {}
    precise = solution.get("least_squares_values") or {}
    if index is None:
        name = {"sigma_Res": "tail_width", "nu_Res": "tail_exponent",
                "resolution_amplitude": "res_amplitude"}.get(key, key)
        value = (solution.get("globals") or {}).get(key)
        if precise.get(name) is not None:
            value = precise[name]
        return value, _bounds(intervals.get(name) or intervals.get(key), 68)

    value = component_estimate(solution, key, index)
    bounds = interval(solution, key, index)
    if key == "sigma_D" and bounds is None:
        # Predict fits σnn/D. This display field is σD/D = (σnn/D) / √(2π).
        source = f"sigma_nn_{index + 1}"
        scale = math.sqrt(2 * math.pi)
        if precise.get(source) is not None:
            value = precise[source] / scale
        original = _bounds(intervals.get(source), 68)
        if original is not None:
            bounds = tuple(endpoint / scale for endpoint in original)
    return value, bounds


def plain_digits(text: str) -> str:
    """``4.0e+2`` → ``400``, ``1.50e+3`` → ``1500``: sizes in nm read as plain numbers beside ``620`` in one column
    (the rounding stays that of the interval); larger exponents, and every other text, as they are."""
    mantissa, sign, exponent = text.partition("e+")
    if not sign or not exponent.isdigit() or int(exponent) > 4:
        return text
    try:
        return format(Decimal(mantissa).scaleb(int(exponent)), "f")
    except InvalidOperation:
        return text


def component_number(solution, key, index):
    value, bounds = displayed_estimate(solution, key, index)
    return plain_digits(format_number(value) if bounds is None else fit_names.interval_values(value, *bounds)[0])


OPEN_VALUE = "not determined ({value})"
"""A value of the size summary the curve does not determine (``undetermined_values``): the refined value, three
digits, after the words."""


def population_values(solution, key, undetermined=(), mark=OPEN_VALUE):
    """Parameter values in radius order, using each population's original interval; a value in ``undetermined``
    (``(key, index)`` pairs: ``undetermined_values``) as ``mark`` says it, with the refined value to three digits
    (its interval would round it to a precision it does not have)."""
    components = (solution or {}).get("components") or []
    ordered = sorted((i for i, c in enumerate(components) if c.get("R") is not None), key=lambda i: components[i]["R"])
    if not any(components[i].get(key) is not None for i in ordered):
        return "—"
    def said(i):
        if components[i].get(key) is None:
            return "–"
        if (key, i) in undetermined:
            return mark.format(value=format_number(_finite(component_estimate(solution, key, i)), digits=3))
        return component_number(solution, key, i)
    return " / ".join(said(i) for i in ordered)


def sizes(solution: Optional[dict], equals: str = " = ", solutions=(), fit: Optional[dict] = None) -> str:
    """``R = 3.06 / 6.02 nm, D = 49.4 / – nm``: every population's R and D, in radius order; a value the curve does
    not determine (``undetermined_values`` with the run's ``solutions`` and ``fit``) not determined first."""
    undetermined = undetermined_values(solution, solutions, fit)
    radii = population_values(solution, "R", undetermined)
    spacing = population_values(solution, "D", undetermined)
    return f"R{equals}{radii} nm" + ("" if spacing == "—" else f", D{equals}{spacing} nm")


def chance(solution: Optional[dict], solutions=(), *, render=str.format) -> str:
    """The composition's weight, with the solution's own share when the composition has several modes."""
    row = solution or {}
    if row.get("alone"):
        return render(fit_names.ONLY_ONE)
    weight = model_probability(row)
    if math.isnan(weight):
        return ""
    by_bic = fit_names.weight_key(row) == "bic_weight"
    if composition_modes(row, solutions) > 1:
        template = ("model " + fit_names.BIC_WEIGHT + " {weight} (this solution {share})" if by_bic else
                    "model probability {weight} (this solution {share})")
        return render(template, weight=weight_text(weight), share=weight_text(probability(row)))
    template = fit_names.BIC_WEIGHT + " {weight}" if by_bic else "probability {weight}"
    return render(template, weight=weight_text(weight))


def interval(solution: Optional[dict], key: str, component: int = 0, level: int = 68) -> Optional[tuple[float, float]]:
    """``(low, high)`` of the ``level`` % posterior interval of a component's value (``key``: R, h, D; ``component``
    from 0), or ``None`` when the fit gave none."""
    return _bounds(((solution or {}).get("intervals") or {}).get(f"{key}_{component + 1}"), level)


def _estimate_text(value, bounds):
    if bounds is None:
        return f"{format_number(value)} nm (68 % interval unavailable)"
    return fit_names.interval_text(value, *bounds, "nm")


def radius_error(fit: Optional[dict]) -> Optional[float]:
    """The relative error a run states for a radius whose interval is not calibrated at its q_z·R (``qzR_cov``):
    ``GIVEN_SHAPE_RADIUS_ERROR`` when the person gave the shape and the fit is at level 3, else None (such a radius
    is then not determined: with the network's choice of compositions, other fits often place it elsewhere)."""
    fit = fit or {}
    return fit_names.stated_radius_error(fit.get("shape"), fit.get("substrate_level"))


def open_radii(solution: dict, fit: Optional[dict]) -> list[str]:
    """The radii a run leaves undetermined in a population it uses (not ``negligible``): flagged ``qzR_cov`` while the
    run states no ``radius_error`` for them — "R" or "R (n)", n by increasing radius as the flags number them."""
    if radius_error(fit) is not None:
        return []
    components = list(solution.get("components") or ())
    order = sorted((i for i, c in enumerate(components) if c.get("R") is not None), key=lambda i: float(components[i]["R"]))
    names = []
    for flag in solution.get("flags") or ():
        kind, flagged = fit_names.flag_names(flag)
        if kind != "qzR_cov":
            continue
        for name in flagged:
            key, slot = fit_names.split_name(name)
            if key == "R" and slot is not None and slot <= len(order) and not negligible(solution, order[slot - 1]):
                names.append("R" if len(order) == 1 else f"R ({slot})")
    return list(dict.fromkeys(names))


def intensity_share(component: dict) -> float:
    """A population's share of its solution's intensity: the mean over the fitted points of I_p/I that Fitting records
    (``intensity_share``); a record without it, the normalised amplitude ``weight``; NaN when neither is known."""
    value = component.get("intensity_share")
    return _finite(component.get("weight") if value is None else value)


SPREAD_WEIGHT = 0.05
"""A solution with at least this probability (or BIC weight) is one of the probable models over which
``model_spread`` compares the main population's values."""
SPREAD_RELATIVE = 0.02
"""``model_spread`` reports a spread only when it exceeds this share of the reported value and the half-width of its
68 % interval: below that, the models agree within what the fit can tell."""


def main_population(solution: Optional[dict]) -> Optional[int]:
    """The index (from 0) of the population with the largest ``intensity_share`` of a solution: the one that accounts
    for most of the fitted curve; None without populations."""
    components = (solution or {}).get("components") or ()
    candidates = [(intensity_share(component), index) for index, component in enumerate(components)
                  if component.get("R") is not None]
    known = [item for item in candidates if math.isfinite(item[0])]
    return max(known)[1] if known else (candidates[0][1] if candidates else None)


def model_spread(solutions: list[dict], reported: Optional[dict] = None, key: str = "R") -> Optional[dict]:
    """How far the main population's ``key`` (nm) moves with the choice of model: one value per model of weight at
    least ``SPREAD_WEIGHT`` — the reported solution for its own model, for another its most probable solution that is
    not a poor fit (poor fits count only when all solutions are poor) — with that value off its bounds. Given when the
    reported solution's value is among them, they come from two or more models, and their range exceeds both
    ``SPREAD_RELATIVE`` of the reported value and the half-width of its 68 % interval: ``{"low", "high", "models",
    "weight"}`` (weight: the summed weight of those models), else None. Modes of one model are not compared here
    (``undecided_values``)."""
    reported = reported or (solutions[0] if solutions else None)
    if reported is None or main_population(reported) is None or not reported.get("converged", True):
        return None
    groups: dict = {}
    for row in [reported, *(row for row in solutions if row is not reported)]:
        groups.setdefault(row.get("model"), []).append(row)
    all_poor = all(poor_fit(row) for row in [reported, *solutions])
    picks = []
    for model, rows in groups.items():
        if model == reported.get("model"):
            chosen_row = reported
        else:
            usable = [row for row in rows if row.get("converged", True) and (all_poor or not poor_fit(row))]
            if not usable or not _model_weight(rows) >= SPREAD_WEIGHT:
                continue
            chosen_row = max(usable, key=lambda row: probability(row) if math.isfinite(probability(row)) else -1.0)
        value = _off_bounds(chosen_row, key)
        if chosen_row is reported and (not math.isfinite(value) or (poor_fit(reported) and not all_poor)):
            return None  # the reported value itself is not one to compare
        if math.isfinite(value):
            picks.append((value, _model_weight(rows)))
    if len(picks) < 2:
        return None
    index = main_population(reported)
    best = _off_bounds(reported, key)
    low, high = min(value for value, _weight in picks), max(value for value, _weight in picks)
    bounds = interval(reported, key, index)
    half = (bounds[1] - bounds[0]) / 2 if bounds else 0.0
    if high - low <= max(half, SPREAD_RELATIVE * best):
        return None
    weights = [weight for _value, weight in picks if math.isfinite(weight)]
    return {"low": low, "high": high, "models": len(picks), "weight": sum(weights)}


def _model_weight(rows: list[dict]) -> float:
    """The weight of a model from its solutions: the composition's recorded weight, else the sum of theirs."""
    recorded = [model_probability(row) for row in rows if (row.get("diagnostics") or {}).get(
        "composition_" + fit_names.weight_key(row)) is not None]
    if recorded:
        return max(recorded)
    own = [probability(row) for row in rows if math.isfinite(probability(row))]
    return sum(own) if own else math.nan


def _off_bounds(solution: dict, key: str) -> float:
    """The main population's ``key`` of a solution, NaN when it is at a bound of its range or not known."""
    number = main_population(solution)
    if number is None or any(item.get("parameter") == key and item.get("component") == number
                             for item in solution.get("at_bounds") or ()):  # (``component``: from 0, as here)
        return math.nan
    return _finite(component_estimate(solution, key, number))


def negligible(solution: dict, index: int) -> bool:
    """Whether population ``index`` (from 0) has less than ``NEGLIGIBLE_SHARE`` of the solution's intensity
    (``intensity_share``; a solution of one population, or without shares — none, or all 0 as the record keeps missing
    ones — has none)."""
    components = solution.get("components") or ()
    if len(components) < 2 or index >= len(components):
        return False
    shares = [intensity_share(component) for component in components]
    if not any(share > 0 for share in shares):
        return False
    return shares[index] < NEGLIGIBLE_SHARE


def _value_differences(reported, other):
    """``(key, index, name, reported text, other text)`` of each R, h and D whose 68 % intervals do not overlap (not of
    a population negligible in both solutions; one that takes a fair share in the other is a different description)."""
    count = max(len(reported.get("components") or ()), len(other.get("components") or ()), 1)
    for index in range(count):
        if negligible(reported, index) and negligible(other, index):
            continue
        for key in INTERVAL_KEYS:
            first = component_estimate(reported, key, index)
            second = component_estimate(other, key, index)
            if key != "R" and first is None and second is None:
                continue  # h and D exist only for components that fit them
            first, second = _finite(first), _finite(second)
            a, b = interval(reported, key, index), interval(other, key, index)
            if a and b and a[0] <= b[1] and b[0] <= a[1]:  # the 68 % intervals overlap: one mode found twice
                continue
            name = fit_names.display_name(f"{key}_{index + 1}", count > 1)
            yield key, index, name, _estimate_text(first, a), _estimate_text(second, b)


def _mode_bic(solution: dict) -> float:
    return _finite(((solution or {}).get("diagnostics") or {}).get("mode_bic"))


def _compared(solutions: list[dict], reported: dict):
    """The other solutions of the reported composition the curve does not strongly set apart from it
    (``SAME_MODEL_DELTA_BIC``, ``SAME_MODEL_RATIO``)."""
    least = SAME_MODEL_RATIO * probability(reported)
    base = _mode_bic(reported)
    for other in solutions:
        if other is reported or not reported.get("model") or other.get("model") != reported["model"]:
            continue
        weight, delta = probability(other), _mode_bic(other) - base  # NaN without a recorded BIC
        if math.isnan(least):  # an older record without weights: an absolute weight, as then
            close = weight >= ASK_PROBABILITY
        else:
            close = delta <= SAME_MODEL_DELTA_BIC or (weight >= least and not delta > SAME_MODEL_POOR_BIC)
        if close:
            yield other


def compare_same_model(solutions: list[dict], reported: Optional[dict] = None) -> tuple[int, list[tuple[str, str, str]]]:
    """Count solutions consistent with the reported one (including itself), and list differences for the others.

    Every other solution of the reported composition with at least ``SAME_MODEL_RATIO`` of its weight is compared.
    It agrees when, for every refined R, h and D, its 68 % interval overlaps that of the reported solution (two starts
    that ended in one mode); a missing interval counts as a difference. The comparison uses full precision before
    formatting the differences.
    """
    if not solutions:
        return 0, []
    reported = reported or solutions[0]
    overlapping = 1
    differences = []
    for other in _compared(solutions, reported):
        distinct = [(name, first, second) for _key, _index, name, first, second in _value_differences(reported, other)]
        if distinct:
            differences.extend(distinct)
        else:
            overlapping += 1
    return overlapping, differences


def second_search_values(solution: Optional[dict]) -> list[tuple[str, int, float, float]]:
    """``(key, component index, other value, BIC difference)`` of each R or D that the second search of the solution's
    composition places elsewhere (Predict's ``diagnostics["second_search"]``, Physics and Methods 9.13): a solution of
    that search fits about as well with this other value. The BIC difference is the other's minus the solution's."""
    record = (((solution or {}).get("diagnostics") or {}).get("second_search")) or {}
    found = []
    for name, other in (record.get("values") or {}).items():
        key, slot = fit_names.split_name(str(name))
        value = _finite((other or {}).get("value"))
        difference = _finite((other or {}).get("bic_difference"))
        if key in INTERVAL_KEYS and slot and math.isfinite(value) and math.isfinite(difference):
            found.append((key, slot - 1, value, difference))
    return found


def undecided_values(solutions: list[dict], reported: Optional[dict] = None) -> dict[tuple[str, int], list[float]]:
    """``(key, population number from 1)`` → the other solutions' values, for each R, h and D of the reported solution
    that another solution of its composition places elsewhere (``compare_same_model``) or the second search of its
    composition does (``second_search_values``): the curve does not decide these values."""
    found: dict[tuple[str, int], list[float]] = {}
    if not solutions:
        return found
    reported = reported or solutions[0]
    for other in _compared(solutions, reported):
        for key, index, *_text in _value_differences(reported, other):
            value = _finite(component_estimate(other, key, index))
            found.setdefault((key, index + 1), [])
            if math.isfinite(value):
                found[(key, index + 1)].append(value)
    for key, index, value, _difference in second_search_values(reported):
        found.setdefault((key, index + 1), []).append(value)
    return {name: sorted(values) for name, values in found.items()}


UNDETERMINED_RADIUS_FLAGS = frozenset({"unconstrained", "qzR_cov", "qzR_fail", "second_search"})
"""Flags that leave a radius undetermined (as does a radius at a bound of its range); ``qzR_cov`` only while the run
states no ``radius_error``."""


def undetermined_radii(solution: Optional[dict], undecided: Optional[dict] = None,
                       error: Optional[float] = None) -> set[int]:
    """Component indices (from 0) whose R the curve does not determine, as the answer card says: at a bound of its
    range, placed elsewhere by another solution of the composition or by the second search (``undecided``:
    ``undecided_values``), or flagged with one of ``UNDETERMINED_RADIUS_FLAGS`` (``qzR_cov`` not while ``error``, the
    relative error the run states, is given). The flags number the populations by increasing radius."""
    solution = solution or {}
    components = list(solution.get("components") or ())
    order = sorted((i for i, c in enumerate(components) if c.get("R") is not None),
                   key=lambda i: float(components[i]["R"]))
    flags = UNDETERMINED_RADIUS_FLAGS - ({"qzR_cov"} if error is not None else set())
    kinds: dict[int, set] = {}
    for flag in solution.get("flags") or ():
        kind, names = fit_names.flag_names(flag)
        for name in names:
            key, slot = fit_names.split_name(name)
            if key == "R" and slot is not None:
                kinds.setdefault(slot, set()).add(kind)
    ended = set()
    for item in solution.get("at_bounds") or ():
        index = item.get("component")
        if str(item.get("parameter")) == "R" and index is not None and 0 <= int(index) < len(components):
            ended.add(int(index))
    return {index for number, index in enumerate(order, start=1)
            if index in ended or ("R", number) in (undecided or {}) or kinds.get(number, set()) & flags}


def sizeless_distances(solution: Optional[dict], solutions=(), fit: Optional[dict] = None) -> set[int]:
    """Component indices whose D is not determined because their R is not (``undetermined_radii``): a D belongs to
    particles of a size."""
    solution = solution or {}
    solutions = list(solutions or ())
    undecided = undecided_values(solutions, solution) if solutions else {}
    components = solution.get("components") or ()
    return {index for index in undetermined_radii(solution, undecided, radius_error(fit))
            if components[index].get("D") is not None}


SIZE_KEYS = ("R", "h", "D")
OPEN_FLAGS = frozenset({"at_bound", "unconstrained", "second_search"})
"""Flags that leave the value they name undetermined: at a bound of its range, spread over most of it, placed
elsewhere by the second search."""


def flagged_values(solution: Optional[dict]) -> set[tuple[str, int]]:
    """``(key, component index from 0)`` of the values a solution itself leaves undetermined: at a bound of its range,
    spread over most of it or placed elsewhere by the second search (``OPEN_FLAGS``), and a D whose σnn/D ended at
    its upper bound (no neighbour order). The flags number the populations by increasing radius (Predict writes them
    in that order)."""
    solution = solution or {}
    components = list(solution.get("components") or ())
    order = sorted((i for i, c in enumerate(components) if c.get("R") is not None),
                   key=lambda i: float(components[i]["R"]))
    found = set()
    for flag in solution.get("flags") or ():
        kind, names = fit_names.flag_names(flag)
        if kind not in OPEN_FLAGS:
            continue
        for name in names:
            key, slot = fit_names.split_name(name)
            if slot is not None and 0 < slot <= len(order):
                found.add((key, order[slot - 1]))
    for item in solution.get("at_bounds") or ():
        index = item.get("component")
        if index is not None and 0 <= int(index) < len(components):
            found.add((str(item.get("parameter")), int(index)))
            if str(item.get("parameter")) == "sigma_nn" and item.get("bound") == "upper":
                found.add(("D", int(index)))
    found |= {(key, index) for key, index, _value, _difference in second_search_values(solution)}
    return {(key, index) for key, index in found if 0 <= index < len(components)
            and (components[index].get(key) is not None or key not in SIZE_KEYS)}


def undetermined_values(solution: Optional[dict], solutions=(), fit: Optional[dict] = None) -> set[tuple[str, int]]:
    """``(key, component index from 0)`` of the values of a solution the curve does not determine, as the answer card
    and Fitting say them (not determined first): ``flagged_values``, an R ``undetermined_radii`` names (with the run's
    other ``solutions`` and the ``radius_error`` of its ``fit``) and the D of those particles (``sizeless_distances``).
    A D another solution of the composition places elsewhere is not among them: Needs attention compares those, as
    the card does."""
    solutions = list(solutions or ())
    undecided = undecided_values(solutions, solution) if solutions else {}
    return (flagged_values(solution)
            | {("R", index) for index in undetermined_radii(solution, undecided, radius_error(fit))}
            | {("D", index) for index in sizeless_distances(solution, solutions, fit)})


STATED_VALUE = "{value} nm (within about {percent} %: 9 in 10 fits of simulated cuts like this)"
"""A radius of ``stated_radii`` in report.md (its tables, *fit intervals*): two digits and the stated error, as the
answer card and the Methods paragraph say it (its 68 % interval is not calibrated at this q_z·R)."""


def stated_text(solution: dict, index: int, error: float) -> str:
    """``STATED_VALUE`` of a component's R."""
    return STATED_VALUE.format(value=fit_names.two_digits(component_estimate(solution, "R", index)),
                               percent=f"{100 * error:.0f}")


def stated_radii(solution: Optional[dict], solutions=(), fit: Optional[dict] = None) -> dict[int, float]:
    """{component index from 0: relative error} of the radii said with the error the run states
    (``radius_error``, the shape given at level 3), as the answer card says them: flagged ``qzR_cov``, determined
    otherwise (``undetermined_values``), and with a 68 % interval within that error (a wider one is said instead)."""
    error = radius_error(fit)
    if error is None:
        return {}
    solution = solution or {}
    components = list(solution.get("components") or ())
    order = sorted((i for i, c in enumerate(components) if c.get("R") is not None),
                   key=lambda i: float(components[i]["R"]))
    flagged = set()
    for flag in solution.get("flags") or ():
        kind, names = fit_names.flag_names(flag)
        for name in names if kind == "qzR_cov" else ():
            key, slot = fit_names.split_name(name)
            if key == "R" and slot is not None and 0 < slot <= len(order):
                flagged.add(order[slot - 1])
    open_values = undetermined_values(solution, solutions, fit)
    return {index: error for index in sorted(flagged) if ("R", index) not in open_values
            and fit_names.error_holds(component_estimate(solution, "R", index),
                                      *(interval(solution, "R", index) or (None, None)), error)}


def _bounds(found, level):
    if not found:
        return None
    try:
        low, high = float(found[f"low{level}"]), float(found[f"high{level}"])
    except (KeyError, TypeError, ValueError):
        return None
    return (low, high) if math.isfinite(low) and math.isfinite(high) else None


def _chi2(solution: dict) -> float:
    try:
        return float(solution.get("chi2"))
    except (TypeError, ValueError):
        return math.nan


def chosen(fit: Optional[dict]) -> tuple[int, Optional[dict]]:
    """``(index, solution)`` the run reports (``fit["chosen"]``: the most probable, the first; a record without it:
    the first)."""
    solutions = (fit or {}).get("solutions") or []
    if not solutions:
        return 0, None
    try:
        index = int((fit or {}).get("chosen") or 0)
    except (TypeError, ValueError):
        index = 0
    index = index if 0 <= index < len(solutions) else 0
    return index, solutions[index]


def interface_caveat(solution: Optional[dict], cut: Optional[dict]) -> str:
    """``QZ_R`` for a solution whose populations carry the flag ``qzR`` (fitted at q_z = 0, q_z·R of the cut above
    ``QZ_R_LIMIT``), with q_z·R of each; "" without such a flag or without the cut's q_z (``cut``: the fit record's
    ``cut_qz``). The flag numbers the populations in the order of their radii, as the solution's values."""
    qz = (cut or {}).get("q_z_inv_nm")
    if not solution or not qz:
        return ""
    ordered = sorted((c for c in solution.get("components") or () if c.get("R") is not None), key=lambda c: float(c["R"]))
    many = len(solution.get("components") or ()) > 1
    names, values = [], []
    for flag in solution.get("flags") or ():
        kind, flagged = fit_names.flag_names(flag)
        slot = fit_names.split_name(flagged[0])[1] if kind == "qzR" and flagged else None
        if slot is not None and 1 <= slot <= len(ordered):
            names.append(fit_names.display_name(flagged[0], many))
            values.append(f"{float(qz) * float(ordered[slot - 1]['R']):.2f}")
    if not names:
        return ""
    return QZ_R.format(model=solution.get("model"), qz=f"{float(qz):.3g}", values=", ".join(values),
                       names=", ".join(names), limit=f"{QZ_R_LIMIT:g}")


__all__ = ["no_measurement", "ASK_PROBABILITY", "AT_LOWER", "AT_UPPER", "BOUND_NAMES", "INTERVAL_KEYS", "LENGTH_SCALE",
    "ORDERED_LENGTH", "RINGS_LENGTH", "RINGS_NO_FIT", "RISE_REASON",
    "LINEAR_TERMS", "GIVEN_SHAPE_RADIUS_ERROR", "NEGLIGIBLE_SHARE", "ORDERED_NO_FIT", "POOR_CHI2", "PRECISE_SHARE",
    "SPREAD_RELATIVE", "SPREAD_WEIGHT", "negligible", "open_radii", "radius_error", "SAME_MODEL_DELTA_BIC",
    "STATED_VALUE", "stated_radii", "stated_text",
    "second_search_values", "sizeless_distances", "undetermined_radii", "undetermined_values", "flagged_values",
    "OPEN_FLAGS",
    "UNDETERMINED_RADIUS_FLAGS",
    "SAME_MODEL_POOR_BIC", "SAME_MODEL_RATIO", "undecided_values", "QZ_R", "QZ_R_HINT", "QZ_R_LIMIT",
    "bound_phrases", "bounds_text", "chance", "chosen", "compare_same_model", "composition_modes",
    "interface_caveat", "intensity_share", "interval", "main_population", "misfit", "model_spread",
    "model_probability", "poor_fit", "probability", "rivals", "sizes", "weight_text", "zero_terms"]

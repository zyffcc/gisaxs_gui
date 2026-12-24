"""What the single-curve page says of a solution of Predict parameters, in the interface language: its values with
their intervals, its probability, the points its χ²ᵣ is of, its flags and how two solutions of one composition
differ. The names and the flags' sentences are those of ``shared/fit_names`` (the Model table's names), the same
as in the 1D Predict rows and the automatic analysis's report.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared import fit_names
from src.gimap.shared.numbers import format_number

from ...application.fit_uncertainty import disordered_distances
from ...application.solution_export import at_bound_paths, interval_path, intervals_by_path, sizeless_paths
from .solution_texts import numbered_labels

SHOWN = ("R", "sigma_R", "h", "sigma_h", "D", "sigma_nn")
"""The populations' values listed in Fit details."""
SEARCHED_PART = "{name} not determined ({value} {unit} here, {other} {unit} in a second search)"
"""A value of the Values line that the second search places elsewhere (Physics and Methods 9.13)."""
NO_ORDER_PART = "{name} not determined ({value} {unit} here; σnn/D is at its upper limit: no neighbour order)"
"""A D whose σnn/D ended at its upper limit (``fit_uncertainty.disordered_distances``; Physics and Methods 9.5)."""
SIZELESS_PART = "{name} not determined ({value} {unit} here; the radius of these particles is not determined)"
"""A D whose particles' radius is not determined (``solution_export.sizeless_paths``)."""
OWN_PARTS = {"at_bound": "{name} not determined ({value} here; at a bound of its range)",
             "unconstrained": "{name} not determined ({value} here; its 68 % interval spans most of its range)"}
"""A value at a bound of its range, or spread over most of it: not determined first, as the Methods paragraph says it
(the value with its unit, if it has one); a value with both flags is said at its bound."""
VALUES = "Values in Model with their 68 % intervals, extended to include the least-squares value — {values}."
MEDIANS = "Median of the probable values [central 68 % interval] — {values}."
SAMPLING_HEAD = "Sampling details — how thoroughly the probable values were sampled (for a methods section):"
VALUES_BIC = "Values in Model with 68 % intervals from the least-squares errors (refined value [interval]): {values}."
ONLY_ONE = "Only this composition was tried: no probability."
AMONG_ONE = "Probability {p} among the solutions of the one composition that was tried."
RELATIVE = "Probability {p}, relative to the compositions that were tried."
POINTS = "χ²ᵣ is over {points}."
DIFFERS = "Differs from solution {other} in: {values}."
THERE = "{name} {value} (there {other})"
REFINE_POINTS = ("Refine fitted {refined} points; Predict parameters fitted {fitted} of {given} ({why}): the two χ²ᵣ "
                 "are not of the same points.")
P_TIP = ("p: the posterior probability of the solution; probabilities are relative to the compositions that were tried. "
         "A model's probability is the sum of the probabilities of its solutions.")
SIZES_TIP = "Every population's value, in the order of the radii; –: a population without a paracrystal."
NO_ERROR = {
    "bound": "No error: the value is at a bound of its range.",
    "scale": "No error: the Scale of this population is 0, so its values change nothing.",
    "tail": "No error: Tail A is 0, so this value changes nothing.",
    "diffuse": "No error: Diffuse A is 0, so this value changes nothing.",
    "curve": "No error: the curve does not constrain this value.",
}
"""Why a free value has no error after Refine (the ± column shows “–”)."""


def count_solutions(count: int) -> str:
    """“1 solution”, “3 solutions”."""
    return tr("1 solution") if count == 1 else trf("{count} solutions", count=count)


def chi2_definition() -> str:
    return tr(fit_names.CHI2_DEFINITION)


def points_text(points) -> str:
    """“596 of 598 points; 2 below the network's q window” (“” when the solution does not say)."""
    if not points:
        return ""
    fitted, given, below, unusable = (tuple(points) + (0, 0, 0))[:4]
    parts = [trf(fit_names.POINTS, fitted=fitted, given=given)]
    if below:
        parts.append(trf(fit_names.BELOW_WINDOW, count=below))
    if unusable:
        parts.append(trf(fit_names.UNUSABLE, count=unusable))
    return "; ".join(parts)


def points_tuple(points) -> tuple:
    """``Predicted.points`` (a dict) as the session keeps it."""
    if not points or points.get("fitted") is None:
        return ()
    return (int(points["fitted"]), int(points.get("given") or points["fitted"]), int(points.get("below_window") or 0),
            int(points.get("unusable") or 0))


def window_start(points) -> Optional[float]:
    """The lowest q Predict fitted (nm⁻¹) when it left points below the network's q window; ``None`` otherwise."""
    if not points or not points.get("below_window") or points.get("q_min") is None:
        return None
    value = float(points["q_min"])
    return value if np.isfinite(value) and value > 0 else None


def sizes_cells(model, solution=None) -> tuple[str, str]:
    """The R and D cells of the solutions table: every population, in the order of the radii (“3.06 / 6.02”,
    “49.4 / –”)."""
    reported = intervals_by_path(solution) if solution else {}
    def size(index, component, key):
        bounds = reported.get((index, key))
        error = fit_names.interval_half_width(*bounds[2:4]) if bounds else None
        return format_number(component.value(key), error, value_only=True)

    ordered = sorted(enumerate(model.components), key=lambda item: item[1].value("R"))
    if not ordered:
        return "—", "—"
    radii = " / ".join(size(i, c, "R") for i, c in ordered)
    distances = [size(i, c, "D") if c.structure and "D" in c.keys() else "–" for i, c in ordered]
    return radii, " / ".join(distances) if any(value != "–" for value in distances) else "—"


def _shown(solution, many: bool):
    """(internal name, display name, unit, best, low68, high68) of the populations' values."""
    for name, values in solution.intervals:
        key, _slot = fit_names.split_name(name)
        if key not in SHOWN or values[0] is None or values[2] is None or values[3] is None:
            continue
        yield name, fit_names.display_name(name, many, tr), fit_names.unit_of(name), values[0], values[2], values[3]


FIRST_RAIL = {"chi2": "{solutions} · best {model} {chi} {value}",
              "probability": "{solutions} · most probable {model} · {chi} {value}",
              "bic": "{solutions} · highest BIC weight {model} · {chi} {value}"}
FIRST_FOUND = {
    "chi2": "{solutions}; the best, {model} (χ²ᵣ {chi2}), is in Model. Fit again to refine it, or choose another in "
            "Results.",
    "probability": ("{solutions}; the most probable, {model} (χ²ᵣ {chi2}), is in Model. Fit again to refine it, or "
                    "choose another in Results."),
    "bic": ("{solutions}; the one with the highest BIC weight, {model} (χ²ᵣ {chi2}), is in Model. Fit again to refine "
            "it, or choose another in Results.")}
"""The first solution in the Fit step and the status line, named by how the solutions are ordered: "best" beside
χ²ᵣ read as the lowest χ²ᵣ, while Predict orders them by probability."""
LOWER_CHI2 = {
    "probability": "{model} has a lower χ²ᵣ ({value}): a solution's probability counts a model error, which χ²ᵣ leaves "
                   "out, and how much of the range around it fits, not only its best point.",
    "bic": "{model} has a lower χ²ᵣ ({value}): the BIC weight counts a model error of 5 % on every point, which χ²ᵣ "
           "leaves out, and the number of values a solution uses."}


def first_by(solution) -> str:
    """How the solutions are ordered: ``probability`` (Predict), ``bic`` (its fallback) or ``chi2``."""
    if getattr(solution, "probability", None) is None:
        return "chi2"
    kinds = {str(flag).split(":", 1)[0] for flag in getattr(solution, "flags", ()) or ()}
    return "bic" if "bic" in kinds else "probability"


FREED = {("res_amplitude",): "Predict parameters fits a beam tail, which Model held off: solution 1 has Tail A free. "
                             "To fit without it, set Tail A to 0, fixed, and Refine.",
         ("diffuse_amplitude",): "Predict parameters fits diffuse scattering, which Model held off: solution 1 has "
                                 "Diffuse A free. To fit without it, set Diffuse A to 0, fixed, and Refine.",
         ("res_amplitude", "diffuse_amplitude"): "Predict parameters fits a beam tail and diffuse scattering, which "
                                                 "Model held off: solution 1 has Tail A and Diffuse A free. To fit "
                                                 "without them, set them to 0, fixed, and Refine."}
"""What ``freed_note`` says when the solution put in Model frees a term Model held at 0."""


def freed_note(before, after) -> str:
    """The terms (beam tail, diffuse scattering) that Model ``before`` held off (A = 0, fixed) and the solution put in
    Model (``after``) fits, in words; "" when none."""
    keys = tuple(key for key in ("res_amplitude", "diffuse_amplitude")
                 if before is not None and not before.globals[key].free and before.globals[key].value == 0.0
                 and after.globals[key].free)
    return tr(FREED[keys]) if keys else ""


def lower_chi2_note(solutions) -> str:
    """`` <model> has a lower χ²ᵣ …`` when a later solution of a probability order fits with a lower χ²ᵣ ("" else)."""
    if not solutions:
        return ""
    order = first_by(solutions[0])
    first = solutions[0].chi2
    if order == "chi2" or not np.isfinite(first):
        return ""
    lower = [index for index, other in enumerate(solutions) if np.isfinite(other.chi2) and other.chi2 < first]
    if not lower:
        return ""
    best = min(lower, key=lambda index: solutions[index].chi2)
    if f"{solutions[best].chi2:.3g}" == f"{first:.3g}":  # (the same digits read as a contradiction)
        return ""
    return " " + trf(LOWER_CHI2[order], model=numbered_labels(solutions)[best], value=f"{solutions[best].chi2:.3g}")


def probability_line(solution, solutions) -> str:
    if solution.probability is None:
        return ""
    if "bic" in solution.flags:
        return trf("BIC weight {weight} among the solutions compared.", weight=f"{solution.probability:.3g}")
    if solution.tried == 1:
        same = [s for s in solutions if s.tried == 1 and s.probability is not None]
        return tr(ONLY_ONE) if len(same) <= 1 else trf(AMONG_ONE, p=f"{solution.probability:.2f}")
    return trf(RELATIVE, p=f"{solution.probability:.2f}")


def solution_lines(solution, solutions, many: bool) -> list[str]:
    """Fit details of the kept mode, with separate least-squares and sampled estimates. A value the second search
    places elsewhere is said with both values and without its interval (which would read as a measured precision)."""
    flags = tuple(solution.flags)
    by_errors = "bic" in flags
    shown = list(_shown(solution, many))
    searched = (getattr(solution, "diagnostics", None) or {}).get("second_search") or {}
    elsewhere = {name: float(other["value"]) for name, other in (searched.get("values") or {}).items()
                 if isinstance((other or {}).get("value"), (int, float)) and np.isfinite(other["value"])
                 and any(flag.startswith("second_search:") and name in fit_names.flag_names(flag)[1] for flag in flags)}
    model = getattr(solution, "model", None)
    unordered = (set(disordered_distances(model, None, ended=tuple(at_bound_paths(solution))))
                 if model is not None else set())
    unordered = {name for name, *_rest in shown if unordered and interval_path(name, model) in unordered
                 and name not in elsewhere}
    own = {}
    for flag in flags:  # (at a bound before spread over the range, as the Methods paragraph and the table say it)
        kind, names = fit_names.flag_names(flag)
        for name in names if kind in OWN_PARTS else ():
            if name not in elsewhere and name not in unordered and own.get(name) != "at_bound":
                own[name] = kind
    sizeless = set(sizeless_paths(solution)) if model is not None else set()
    unsized = {name for name, *_rest in shown
               if sizeless and name not in own and name not in unordered and interval_path(name, model) in sizeless}
    lines = []
    if shown:
        parts = [trf(SEARCHED_PART, name=label, value=f"{best:.3g}", other=f"{elsewhere[name]:.3g}", unit=unit)
                 if name in elsewhere else
                 trf(NO_ORDER_PART, name=label, value=f"{best:.3g}", unit=unit) if name in unordered else
                 trf(SIZELESS_PART, name=label, value=f"{best:.3g}", unit=unit) if name in unsized else
                 trf(OWN_PARTS[own[name]], name=label, value=f"{best:.3g}" + (f" {unit}" if unit else ""))
                 if name in own else
                 f"{label} {fit_names.interval_text(best, low, high, unit)}"
                 for name, label, unit, best, low, high in shown]
        template = VALUES_BIC if by_errors else VALUES
        if by_errors and any(row[6] is None for _, row in solution.intervals):
            template = "Values in Model with reported 68 % intervals. Least-squares errors are used where available — {values}."
        lines.append(trf(template, values="; ".join(parts)))
    medians = []
    for name, sampled in getattr(solution, "posterior_summary", {}).items():
        if name in elsewhere or name in unsized or name in own or name in unordered:  # (said above, not determined)
            continue
        label = fit_names.display_name(name, many, tr)
        interval = fit_names.interval_text(sampled["median"], sampled["low68"], sampled["high68"], fit_names.unit_of(name))
        medians.append(f"{label} {interval}")
    if medians:
        lines.append(trf(MEDIANS, values="; ".join(medians)))
    chance = probability_line(solution, solutions)
    if chance:
        lines.append(chance)
    diagnostics = fit_names.diagnostic_lines(getattr(solution, "diagnostics", {}), getattr(solution, "ess", None))
    lines.extend(trf(template, **values) for template, values in diagnostics
                 if template not in fit_names.SAMPLING_DETAILS)  # what bears on the values: here
    if solution.points:
        lines.append(trf(POINTS, points=points_text(solution.points)))
    if not by_errors:
        bounded = {name for flag in flags if flag.startswith(("at_bound:", "unconstrained:", "second_search:"))
                   for name in fit_names.flag_names(flag)[1]}
        edged = [label for name, label, _u, best, low, high in shown
                 if name not in bounded and name not in unsized and name not in unordered
                 and fit_names.at_edge(best, low, high)]
        if edged:
            lines.append("⚠ " + trf(fit_names.EDGE, names=", ".join(edged)))
    first, second = fit_names.split_flags(flags)
    lines += ["⚠ " + trf(template, **values) for template, values in fit_names.grouped(first, many, " ↔ ", tr)]
    rest = [trf(template, **values) for template, values in fit_names.grouped(second, many, " ↔ ", tr)]
    if rest:
        lines.append(trf(fit_names.MORE, notes="; ".join(rest)))
    sampling = [trf(template, **values) for template, values in diagnostics if template in fit_names.SAMPLING_DETAILS]
    if sampling:  # how the probable values were sampled: last, for a methods section
        lines += ["", tr(SAMPLING_HEAD), *sampling]
    return lines


def differing_tip(solution, solutions) -> str:
    """For a solution listed next to another of the same composition: the values in which the two differ by more
    than 1 % (σnn/D, σ_q, the tail …), which the table's columns do not show."""
    other = next((s for s in solutions if s is not solution and s.label == solution.label and s.intervals), None)
    if other is None or not solution.intervals:
        return ""
    many = len(solution.model.components) > 1
    there = dict(other.intervals)
    parts = []
    for name, values in solution.intervals:
        mine, theirs = values[0], (there.get(name) or (None,))[0]
        if mine is None or theirs is None:
            continue
        if abs(mine - theirs) > 0.01 * max(abs(mine), abs(theirs), 1e-300):
            unit = fit_names.unit_of(name)
            unit = f" {unit}" if unit else ""
            this_value = fit_names.interval_values(mine, *values[2:4])[0]
            other_value = fit_names.interval_values(theirs, *there[name][2:4])[0]
            parts.append(trf(THERE, name=fit_names.display_name(name, many, tr), value=this_value + unit,
                             other=other_value + unit))
    if not parts:
        return ""
    return trf(DIFFERS, other=list(solutions).index(other) + 1, values="; ".join(parts))


def refine_points_line(result, solutions) -> str:
    """After Predict then Refine: “Refine fitted 598 points; Predict parameters fitted 596 of 598 (2 below the
    network's q window) …” when the two are not of the same points (“” otherwise)."""
    predicted = next((s for s in solutions if s.points), None)
    if predicted is None or result is None or predicted.points[0] == result.points:
        return ""
    fitted, given, below, unusable = predicted.points
    why = [trf(fit_names.BELOW_WINDOW, count=below)] if below else []
    if unusable:
        why.append(trf(fit_names.UNUSABLE, count=unusable))
    return trf(REFINE_POINTS, refined=result.points, fitted=fitted, given=given,
               why="; ".join(why) or tr("another selection of points"))


def no_error_reason(path, parameter, result, model) -> str:
    """Why a free value has no error after a fit (the tooltip of “–” in the ± column)."""
    owner, key = path
    if path in tuple(result.at_bounds):
        return tr(NO_ERROR["bound"])
    if owner != "globals" and owner < len(model.components) and key != "Int" and model.components[owner].value("Int") <= 0:
        return tr(NO_ERROR["scale"])
    if owner == "globals" and key in ("res_width", "res_exponent") and model.globals["res_amplitude"].value <= 0:
        return tr(NO_ERROR["tail"])
    if owner == "globals" and key in ("diffuse_width", "diffuse_hurst") and model.globals["diffuse_amplitude"].value <= 0:
        return tr(NO_ERROR["diffuse"])
    lower, upper = parameter.lower, parameter.upper
    if parameter.value <= lower or parameter.value >= upper:
        return tr(NO_ERROR["bound"])
    return tr(NO_ERROR["curve"])


__all__ = [
    "FIRST_FOUND", "FIRST_RAIL", "FREED", "LOWER_CHI2", "first_by", "freed_note", "lower_chi2_note",
    "MEDIANS", "ONLY_ONE", "P_TIP", "POINTS", "SAMPLING_HEAD", "VALUES", "SIZES_TIP", "chi2_definition", "count_solutions", "differing_tip", "no_error_reason", "points_text",
    "points_tuple", "probability_line", "refine_points_line", "sizes_cells", "solution_lines",
]

"""The populations of the GISAXS solution a run reports, as its outcome line says them.

Each radius is named with the population it belongs to and that population's weight (its share of the scattered
intensity): “R 5.5 nm (upright cylinder, weight 0.028) / 9.1 nm (sphere (S), weight 0.972, not determined)”. The
populations keep their order (that of their radii, as in the results table). A weight is a share of the intensity,
not a measure of how well the curve fixes a value: a small population can scatter little and still have a narrow
interval, so a radius is never called undetermined for its weight.

A radius is marked “not determined”, right beside it, when the report says so of it: its 68 % interval spans most
of its allowed range (Fitting's flag ``unconstrained``), its interval is uncalibrated at this q_z·R (``qzR_cov``; with
the shape given at level 3 the radius is given instead with the error such radii have, ``gisaxs_choice.radius_error``), the
model does not describe this q_z·R (``qzR_fail``: not a measured radius), a second search of the same model places it
elsewhere with a fit about as good (``second_search``: said with the other value, as the other fits of the same model
are), or it ended at a bound of its search range (``at_bounds``). A radius fitted at q_z = 0 beyond what that
treatment holds for (``qzR``) may be biased: said so.
Another value of a population at a bound is said with its number in the population's brackets; values of the whole
curve at a bound (background, beam tail, resolution) are left to the table and Fit details. A population whose Scale ended at 0 (``absent``) is not used by the solution.
When another model has weight of at least ``gisaxs_choice.ASK_PROBABILITY`` (the run then asks to compare them), one
plain sentence says the radius is tentative. No threshold of its own: every mark is a field of the report.

Which population a value belongs to: Predict parameters numbers the populations by increasing radius, in its flags
(``R_2``), its intervals and the components' order alike (``at_bounds`` gives the component's index).
"""

from __future__ import annotations

import math

from src.gimap.app.presentation.i18n import current_language, tr, trf
from src.gimap.shared import fit_names
from src.gimap.shared.numbers import format_number

from ..application.gisaxs_choice import (AT_LOWER, AT_UPPER, NEGLIGIBLE_SHARE, UNDETERMINED_RADIUS_FLAGS,
                                         component_estimate, component_number, intensity_share, interval, rivals,
                                         undetermined_radii)
from .guided_words import words

FAMILY_NAMES = {"sphere": "sphere", "vertical_cylinder": "upright cylinder", "cylinder": "random cylinder",
                "random_cylinder": "random cylinder"}
"""A component's ``type`` → the name Predict parameters gives it in a composition (when the model name cannot be
split into its populations)."""
FIRST = "R {radius} nm ({about})"
NEXT = "{radius} nm ({about})"
"""A population's radius and what is said of it (the first one names R)."""
FIRST_OPEN = "R not determined (this fit {radius} nm; {about})"
NEXT_OPEN = "not determined (this fit {radius} nm; {about})"
"""A radius the curve does not determine: said first, the number after it (as the Results card says it)."""
OTHER_FITS = "other fits of this model give {values} nm"
WEIGHT = "weight {weight}"
SHARE = "{percent} % of the intensity"
"""A population's share of the intensity over the fitted points, said instead of its weight (a normalised Scale,
which a small particle keeps tiny however much it scatters) when the record has it."""
NOT_USED = "not used (Scale 0)"
NOT_DETERMINED = "not determined"
COMPETING = "not determined: other fits of this model give {values} nm"
"""A radius another solution of the same model places elsewhere (``gisaxs_choice.undecided_values``): the reported
value is one of several the curve allows, said with the others (not as a range, which would read as a measured
spread)."""
MAY_BE_BIASED = "may be biased at q_z = 0"
WITHIN = "within about {percent} % (9 in 10 fits of simulated cuts like this)"
"""A radius whose 68 % interval is too narrow at its q_z·R, of a fit with the shape given: the error such radii have."""
VALUE_WITHIN = "{value} {unit}, within about {percent} % (9 in 10 fits of simulated cuts like this)"
"""Such a radius with its value (Fit details): one template, not the value joined to ``WITHIN``."""
SPAN = "68 % interval {span} nm"
"""Such a radius whose 68 % interval is wider than that error: the interval is the larger error, and it is said."""
UNDETERMINED_FLAGS = UNDETERMINED_RADIUS_FLAGS
"""Flags that leave a radius undetermined (as does a radius at a bound of its range)."""
TENTATIVE_TWO = "Two models fit comparably well: treat R as tentative"
TENTATIVE_MANY = "{n} models fit comparably well: treat R as tentative"


def _two_digits(value: float) -> str:
    """Two significant digits, without an exponent (5.3, 25, 110): ``fit_names.two_digits``, as the report says it."""
    return fit_names.two_digits(value)


def _span(low: float, high: float) -> str:
    """“3.0–10.4”: both ends with the decimals two significant digits give the lower one."""
    places = max(1 - math.floor(math.log10(abs(low))), 0) if math.isfinite(low) and low > 0 else 0
    return f"{low:.{places}f}–{high:.{places}f}"


def span_text(low: float, high: float) -> str:
    """``_span`` for the other rows of a population (D)."""
    return _span(low, high)


def _names(solution: dict, count: int) -> list[str]:
    """The name of each population, in the solution's order (the model's own words, never translated)."""
    parts = [part.strip() for part in str(solution.get("model") or "").replace("_", " ").split(" + ")]
    if len(parts) == count and all(parts):
        return parts
    components = solution.get("components") or ()
    return [FAMILY_NAMES.get(str(c.get("type")), str(c.get("type") or "?").replace("_", " ")) for c in components]


def _flagged(solution: dict) -> dict[int, set]:
    """Population number (from 1, by increasing radius) → the kinds of the flags naming its radius, or ``absent``."""
    found: dict[int, set] = {}
    for flag in solution.get("flags") or ():
        kind, names = fit_names.flag_names(flag)
        for name in names:
            key, slot = fit_names.split_name(name)
            if kind == "absent" and str(name).isdigit():
                found.setdefault(int(name), set()).add(kind)
            elif key == "R" and slot is not None:
                found.setdefault(slot, set()).add(kind)
    return found


def _absent(component: dict, kinds: set) -> bool:
    """Whether the solution does not use the population: its Scale ended at 0 (``fit_names.clean_flags``)."""
    if "absent" in kinds:
        return True
    try:
        amplitude = float(component.get("amplitude"))
    except (TypeError, ValueError):
        return False
    return math.isfinite(amplitude) and amplitude <= 0.0


def _weight(component: dict) -> str:
    """The recorded weight (three decimals); one that rounds to 0 is below 0.001."""
    try:
        value = float(component.get("weight"))
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value):
        return ""
    return "< 0.001" if value <= 0.0 else f"{value:g}"


OPEN_DETAIL = "not determined (this fit {value})"
"""A value the curve does not determine (``gisaxs_choice.undetermined_values``) in Fit details and the solutions'
tooltips: the refined value to three digits, with its unit, after the words, as the table's cell and report.md say it
(its interval would round it to a precision it does not have)."""
SHARE_NAME = "share of the intensity"
"""A population's ``intensity_share`` in Fit details and the solutions' tooltips, as the card says it (a record
without it gives the weight, the normalised Scale, which says little: a population of small particles has a weight
near 0 and can carry a tenth of the intensity)."""


def scattered(component: dict):
    """The recorded share of the intensity (``intensity_share``), or None: an older record has only the weight."""
    try:
        value = float(component.get("intensity_share"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def share_percent(share: float) -> str:
    """A share of the intensity in per cent: one decimal below 10 %."""
    value = 100.0 * share
    return f"{value:.1f}" if value < 10 else f"{value:.0f}"


def _bounds(solution: dict, count: int) -> tuple[set, dict[int, list[str]], list[str]]:
    """(indices whose radius is at a bound, index → its other values at a bound with their numbers, the values of
    the whole curve at a bound), in the interface language."""
    radius, others, curve = set(), {}, []
    for item in solution.get("at_bounds") or ():
        template = AT_UPPER if item.get("bound") == "upper" else AT_LOWER
        parameter, index = str(item.get("parameter")), item.get("component")
        if index is None or not 0 <= int(index) < count:
            curve.append(words(template.format(name=fit_names.display_name(parameter, False))))
        elif parameter == "R":
            radius.add(int(index))
        else:
            unit, value = fit_names.unit_of(parameter), component_number(solution, parameter, int(index))
            name = fit_names.display_name(parameter, False)
            shown = name if value == "—" else f"{name} {value}" + (f" {unit}" if unit else "")  # no number: the name
            others.setdefault(int(index), []).append(trf(template, name=shown))
    return radius, others, curve


def population_facts(solution: dict, undecided: dict | None = None, error: float | None = None) -> list[dict]:
    """What is said of each population of ``solution``, by increasing radius: its ``number`` (from 1), ``index`` (in the
    solution's components), ``name``, ``radius`` (as written), ``absent``, ``weight`` (as written, "" unless the
    solution has more than one population with a recorded weight), ``share`` (the weight as a number, or None),
    ``competing`` (the other fits' radii, written), ``undetermined``, ``biased``, ``shape_open`` (an upright cylinder
    that may stand for spheres of a similar radius: the flag ``cyl_sphere``) and ``others`` (its other values at a
    bound, in the interface language), ``within`` (the relative error said with a radius flagged ``qzR_cov``, or
    None) and ``span`` (“3.0–10.4”: the 68 % interval said instead, when it is wider than that error; else ""). ``undecided``: ``gisaxs_choice.undecided_values`` of the run's solutions; ``error``:
    ``gisaxs_choice.radius_error`` of the fit (None: such a radius is not determined)."""
    undecided = undecided or {}
    components = list(solution.get("components") or ())
    names = _names(solution, len(components))
    flagged = _flagged(solution)
    _at_bound, others, _curve = _bounds(solution, len(components))
    open_radii = undetermined_radii(solution, undecided, error)
    zh = current_language() == "zh"
    kinds_of_solution = {fit_names.flag_names(flag)[0] for flag in solution.get("flags") or ()}
    # how the posterior's sampling ended (a least-squares fit that did not converge is the whole fit's doubt)
    unconverged = "bic" if "bic" in kinds_of_solution else "low_ess" if "low_ess" in kinds_of_solution else ""
    order = sorted((i for i, c in enumerate(components) if c.get("R") is not None), key=lambda i: float(components[i]["R"]))
    weighed = len(order) > 1 and any(_weight(components[i]) not in ("", "< 0.001") for i in order)  # weights recorded
    facts = []
    for number, index in enumerate(order, start=1):  # the flags number the populations by their radii
        kinds = flagged.get(number, set())
        competing = undecided.get(("R", number))
        shown = ""
        if competing:
            alike = {f"{value:.2g}": format_number(value, digits=3) for value in reversed(competing)}  # one per mode
            shown = ("、" if zh else ", ").join(sorted(alike.values(), key=float))
        share = intensity_share(components[index])  # of the intensity over the fitted points
        share = share if math.isfinite(share) else None
        within = error if error and "qzR_cov" in kinds else None
        radius, span = component_number(solution, "R", index), ""  # its decimal place from the 68 % interval …
        if within:  # … which is too narrow here: two digits, as the stated error allows
            value = float(component_estimate(solution, "R", index))
            radius = _two_digits(value)
            bounds = interval(solution, "R", index)
            if bounds and max(value - bounds[0], bounds[1] - value) > within * value:  # the larger error is said
                span, within = _span(*bounds), None
        facts.append({
            "number": number, "index": index, "name": names[index],
            "radius": radius,
            "absent": _absent(components[index], kinds),
            "weight": _weight(components[index]) if weighed else "",
            "share": share if share is not None and math.isfinite(share) else None,
            "scattered": scattered(components[index]),  # the share of the intensity itself, when recorded
            "competing": shown,
            "undetermined": not shown and index in open_radii,  # (one rule with the report: ``undetermined_radii``)
            "within": within,
            "span": span,
            # the fit's own 68 % interval, said when neither error above is (``guided_glance._radius``)
            "interval": _span(*bounds) if not (within or span) and (bounds := interval(solution, "R", index)) else "",
            "biased": "qzR" in kinds,
            "shape_open": "cyl_sphere" in kinds,
            "others": list(others.get(index, ())),
            "unconverged": unconverged,  # bic or low_ess: the solution's posterior sampling did not converge
        })
    return facts


def left_aside(fact: dict, count: int) -> bool:
    """A population the solution does not use, or one that scatters a negligible share of the intensity: no radius is
    given for it (its share fixes it hardly at all)."""
    return fact["absent"] or (count > 1 and fact["share"] is not None and fact["share"] < NEGLIGIBLE_SHARE)


def population_text(solution: dict, undecided: dict | None = None, error: float | None = None) -> str:
    """“R 5.5 nm (upright cylinder, weight 0.028; σR/R 0.3 at its upper bound) / not determined (this fit 9.1 nm;
    sphere (S), weight 0.972)”, in the interface language: the populations in use (``left_aside`` ones only when
    there is no other), by radius. ``undecided``: ``gisaxs_choice.undecided_values`` of the run's solutions, whose
    radii are said with the other fits' values."""
    zh = current_language() == "zh"
    comma, semicolon = ("，", "；") if zh else (", ", "; ")
    phrases = []
    facts = population_facts(solution, undecided, error)
    for fact in [fact for fact in facts if not left_aside(fact, len(facts))] or facts:
        about = [fact["name"]]
        if fact["absent"]:
            about.append(tr(NOT_USED))
        elif fact["scattered"] is not None and len(facts) > 1:
            about.append(trf(SHARE, percent=share_percent(fact["scattered"])))
        elif fact["weight"]:
            about.append(trf(WEIGHT, weight=fact["weight"]))
        unsettled = bool(fact["competing"] or fact["undetermined"])
        if fact["competing"]:
            about.append(trf(OTHER_FITS, values=fact["competing"]))
        elif fact["undetermined"]:
            pass  # (said first)
        elif fact["biased"]:
            about.append(tr(MAY_BE_BIASED))
        elif fact["within"]:
            about.append(trf(WITHIN, percent=f"{100 * fact['within']:.0f}"))
        elif fact["span"]:
            about.append(trf(SPAN, span=fact["span"]))
        text = comma.join(about) + "".join(semicolon + phrase for phrase in fact["others"])
        template = (NEXT_OPEN if phrases else FIRST_OPEN) if unsettled else (NEXT if phrases else FIRST)
        phrases.append(trf(template, radius=fact["radius"], about=text))
    return " / ".join(phrases) or "—"


def tentative_text(fit: dict, solution: dict) -> str:
    """The plain sentence when other models fit comparably well (as the run's question on the model); else ""."""
    others = rivals((fit or {}).get("solutions") or [], solution)
    if not others:
        return ""
    return tr(TENTATIVE_TWO) if len(others) == 1 else trf(TENTATIVE_MANY, n=len(others) + 1)


__all__ = ["COMPETING", "FAMILY_NAMES", "FIRST", "FIRST_OPEN", "MAY_BE_BIASED", "NEXT", "NEXT_OPEN",
           "NOT_DETERMINED", "NOT_USED", "OPEN_DETAIL", "OTHER_FITS", "TENTATIVE_MANY", "left_aside", "SHARE", "SPAN",
           "TENTATIVE_TWO", "UNDETERMINED_FLAGS", "VALUE_WITHIN", "WEIGHT", "WITHIN", "population_facts",
           "population_text", "share_percent", "span_text", "tentative_text"]

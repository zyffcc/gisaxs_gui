"""What the single-curve page says of solutions and of the steps of Undo, in the interface language:

* a solution's name, numbered where two have the same composition (``Vertical cylinder + Vertical cylinder #2``);
* its flags in short (``model error; at bound: σ_q``), for the solution selector;
* where the values of a fit came from after Refine These Values (``refined_text``);
* the ± of a value of a Predict solution: half the width of its 68 % interval (``predict_uncertainty``);
* the name of a step of Undo (``step_text``).
"""

from __future__ import annotations

import math
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared import fit_names
from src.gimap.shared.numbers import format_number

from ...application.fit_quality import PRECISE_DATA, precise_data

SHORT_FLAGS = {
    "unconstrained": "not determined: {name}", "at_bound": "at bound: {name}", "correlated": "correlated: {name}",
    "low_ess": "few samples", "bic": "sampling not converged", "model_error": "model error", "large": "large: {name}",
    "qzR_cov": "interval coverage: {name}", "qzR_fail": "level 2 fails: {name}",
    "cyl_sphere": "possible sphere: {name}",
    "small": "small: {name}", "qzR": "q_z·R high: {name}", "absent": "population {name} unused",
    "second_search": "second search: {name}", "inside_layer": "refined inside the layer",
    "not_converged": "not converged",
}
"""A flag in a few words (the selector of solutions; Fit details has the sentences)."""
INCOMPLETE = "incomplete"
SELECTOR = "{number}: {label} · χ²ᵣ {chi2}"
REFINED_ENTRY = "Refined from solution {number} ({method}) · χ²ᵣ {chi2}"
REFINED_FROM = ("Values from a new refinement ({method}) of solution {number}, {label}{edited}: not the values Predict "
                "gave; those and their intervals stay with solution {number} below.")
EDITED = ", edited in Model before the fit"
PLUS_TIP = "± half the width of the 68 % posterior interval [{low}, {high}], extended to include the least-squares value."
PLUS_TIP_BIC = "± half the width of the 68 % interval [{low}, {high}] from the least-squares errors (this solution is compared by BIC)."
LOOSE_TIP = ("The curve says little about {name}: its 68 % interval spans most of its allowed range. Next: fix it at a "
             "value you know (from TEM, SEM or another measurement) or narrow its range in Model, then predict or refine "
             "again.")
LOOSE_TERM_TIP = ("The curve says little about {name}: its 68 % interval spans most of its allowed range. It "
                  "describes the background or the instrument, not the particles: fix it at a value you know (for σ_q "
                  "the instrument's q resolution) or leave its term out, then predict or refine again.")
NO_INTERVAL = "No interval: Predict parameters solves the scales and the background for every sample."
PLUS_HEADER_TIP = ("After Refine or Search, ± gives the least-squares error. For Predict parameters, "
                   "± gives half the width of the reported 68 % interval, or + / − its two sides when the value is far "
                   "from its middle.")
METHODS = {"local": "Refine", "global": "Search the ranges", "predict": "Predict parameters"}


def numbered_labels(solutions) -> list[str]:
    """The solutions' names, ``#1``, ``#2`` … added where two have the same (``Solution.label``)."""
    labels = [solution.label for solution in solutions]
    out, seen = [], {}
    for label in labels:
        if labels.count(label) > 1:
            seen[label] = seen.get(label, 0) + 1
            out.append(f"{label} #{seen[label]}")
        else:
            out.append(label)
    return out


def short_flags(flags, many: bool) -> str:
    """The flags in a few words each, one per kind (``at bound: σ_q, Tail ν; model error``)."""
    order, names = [], {}
    for flag in flags or ():
        kind, values = fit_names.flag_names(flag)
        if kind not in SHORT_FLAGS:
            continue
        if kind not in names:
            order.append(kind)
            names[kind] = []
        joiner = " ~ " if kind == "correlated" else ""
        shown = values[0] if kind == "absent" and values else joiner.join(
            fit_names.display_name(name, many, tr) for name in values)
        if shown and shown not in names[kind]:
            names[kind].append(shown)
    return "; ".join(trf(SHORT_FLAGS[kind], name=", ".join(names[kind])) for kind in order)


def selector_text(index: int, solution, label: str) -> str:
    """An entry of the solution selector: number, name, χ²ᵣ, p, flags and whether it is incomplete."""
    chi2 = f"{solution.chi2:.3g}" if math.isfinite(solution.chi2) else "—"
    parts = [trf(SELECTOR, number=index + 1, label=label, chi2=chi2)]
    if solution.probability is not None:
        label = tr(fit_names.BIC_WEIGHT) if "bic" in solution.flags else "p"
        parts.append(f"{label} {solution.probability:.2f}")
    if getattr(solution, "incomplete", False):
        parts.append(tr(INCOMPLETE))
    flags = short_flags(solution.flags, len(solution.model.components) > 1)
    if flags:
        parts.append("⚠ " + flags)
    return " · ".join(parts)


def refined_entry(refined: dict, result) -> str:
    return trf(REFINED_ENTRY, number=refined["solution"], method=tr(METHODS.get(refined.get("method"), "Refine")),
               chi2=f"{result.chi2_reduced:.3g}")


def refined_text(refined: Optional[dict], solutions) -> str:
    """After a fit that started from a solution: where its values come from (``""`` otherwise)."""
    if not refined or not 1 <= int(refined.get("solution") or 0) <= len(solutions):
        return ""
    number = int(refined["solution"])
    label = numbered_labels(solutions)[number - 1]
    return trf(REFINED_FROM, method=tr(METHODS.get(refined.get("method"), "Refine")), number=number, label=label,
               edited=tr(EDITED) if refined.get("edited") else "")


def predict_uncertainty(solution, values, sampled) -> tuple[Optional[float], str]:
    """The reported half-width for a Predict parameter and its source for the tooltip."""
    if values is None:
        low, high = sampled.get("low68"), sampled.get("high68")
        tip = "Sampled central 68 % interval [{low}, {high}]."
    else:
        low, high = values[2:4]
        kind = fit_names.reported_interval_kind(solution.flags, values[6], solution.diagnostics.get("posterior_kind"))
        tip = PLUS_TIP_BIC if kind == "bic" else PLUS_TIP
        if kind == "network_proposal":
            tip = "± half the width of the reported 68 % interval [{low}, {high}] from the network proposals."
    half = fit_names.interval_half_width(low, high)
    if half is None:
        return None, tr(NO_INTERVAL)
    _, lo_text, hi_text = fit_names.interval_values(None, low, high)
    return half, trf(tip, low=lo_text, high=hi_text)


SIDES_TIP = ("The least-squares value is far from the middle of its 68 % interval [{low}, {high}]: + and − give the "
             "interval's two sides from it (half its width would read as an error the same on both sides).")
LOPSIDED = 0.5
"""An interval whose shorter side from the value is less than this fraction of its longer side is said by its two
sides (``sides_cell``)."""


def sides_cell(value, values, sampled) -> Optional[tuple[str, str]]:
    """``(“+1.03 / −0.00”, tooltip)`` for a Predict parameter whose least-squares ``value`` lies far from the middle of
    its 68 % interval (``LOPSIDED``; the interval is extended to include the value, which can then be one end of it);
    None when ± half the width says it."""
    low, high = (sampled.get("low68"), sampled.get("high68")) if values is None else values[2:4]
    try:
        value, low, high = float(value), float(low), float(high)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(value) and math.isfinite(low) and math.isfinite(high)):
        return None
    low, high = min(low, value), max(high, value)  # (a sampled interval that leaves the value out: extended to it)
    below, above = value - low, high - value
    longer = max(below, above)
    if longer <= 0 or min(below, above) >= LOPSIDED * longer:
        return None
    half = (high - low) / 2  # (the precision of the value beside it, ``value_cells``)
    text = f"+{format_number(above, half, value_only=True)} / −{format_number(below, half, value_only=True)}"
    _, lo_text, hi_text = fit_names.interval_values(None, low, high)
    return text, trf(SIDES_TIP, low=lo_text, high=hi_text)


def step_text(label) -> str:
    """The name of a step of Undo (``Snapshot.label``) in the interface language."""
    if not label:
        return tr("the last change")
    template, values = label
    return trf(template, **{key: tr(value) if isinstance(value, str) else value for key, value in values.items()})


def precise_data_text(result) -> str:
    """``PRECISE_DATA`` in the program's language, or "": a fit beyond the noise but within 1 % of the intensity."""
    percent = precise_data(result)
    return trf(PRECISE_DATA, percent=f"{percent:.2g}") if math.isfinite(percent) else ""


__all__ = ["EDITED", "INCOMPLETE", "LOOSE_TERM_TIP", "LOOSE_TIP",
           "METHODS", "NO_INTERVAL", "PLUS_HEADER_TIP", "PLUS_TIP", "PLUS_TIP_BIC",
           "REFINED_ENTRY", "REFINED_FROM", "SELECTOR", "SHORT_FLAGS", "SIDES_TIP", "sides_cell",
           "numbered_labels", "precise_data_text", "predict_uncertainty",
           "refined_entry", "refined_text", "selector_text", "short_flags", "step_text"]


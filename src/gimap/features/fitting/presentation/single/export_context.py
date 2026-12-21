"""State of the displayed model and input columns for Single analysis exports."""

from __future__ import annotations

import math

from ...application.fit_quality import MISFITS, caution, solution_caution
from ...domain.fit_model import FAMILIES, INTERFERENCES
from .plotting import from_q


CAPTIONS = {
    "unfitted": "Trial model · no fit",
    "stale": "Previous fit out of date · refit needed",
    "candidate": "Candidate model",
    "incomplete": "Incomplete solution",
    "saved": "Saved model · no new fit",
    "unfinished": "Fit stopped or not converged",
    "poor": "Poor fit · check residuals",
    "fitted": "Fitted model",
}


def model_state(session) -> str:
    if session.result_is_current():
        warning = caution(session.result)
        if warning:
            return "poor" if warning in MISFITS else "unfinished"
        return "fitted"
    if session.solutions_are_current():
        for solution in session.solutions:
            if solution.model == session.model:
                if _misses_the_curve(session, solution):  # as Results says it (``FitResultsMixin.solution_caution``)
                    return "poor"
                return "incomplete" if solution.incomplete else "candidate"
    if session.result is not None or session.solutions_searched():
        return "stale"
    if session.saved_fit is not None and session.saved_fit.model == session.model:
        return "saved"
    if any(item.model == session.model for item in session.solutions):
        return "candidate"
    return "unfitted"


def _misses_the_curve(session, solution) -> bool:
    try:
        data = session.data()
    except ValueError:
        return False
    return bool(solution_caution(session.model, from_q(data, solution.q_min), solution.chi2))


def column_details(curve):
    """One-based display numbers. Keep the zero-based mapping in the source record."""
    mapping = curve.columns
    if not mapping:
        return "", ()
    names = mapping.get("column_names") or ()
    used, parts = set(), []
    for key, role in (("q", "q"), ("intensity", "I"), ("sigma", "σ"), ("dq", "dQ")):
        index = mapping.get(key)
        if index is None:
            continue
        used.add(index)
        parts.append(f"{role} {index + 1}")
    count = mapping.get("column_count") or len(names)
    return " · ".join(parts), tuple(i + 1 for i in range(count) if i not in used)


def model_words(model) -> str:
    """The model in a figure's own words (not translated): ``sphere + 1D paracrystal``, components joined by ``&``."""
    parts = []
    for component in model.components:
        label = FAMILIES[component.family][0]
        words = label[:1].lower() + label[1:]
        if component.structure:
            interference = INTERFERENCES[component.interference][0]
            words += " + " + interference[:1].lower() + interference[1:]
        parts.append(words)
    return " & ".join(parts)


def figure_caption(curve, state, model=None, chi2=None):
    """The figure's title: the state of the line drawn and the model; under it, for a fit, its χ²ᵣ and the intensity
    column read."""
    text = CAPTIONS[state]
    if model is not None and model.components:
        text += ": " + model_words(model)
    under = [f"χ²ᵣ {chi2:.3g}"] if chi2 is not None and math.isfinite(chi2) else []
    mapping = curve.columns or {}
    index = mapping.get("intensity")
    if index is not None:
        names = mapping.get("column_names") or ()
        name = " ".join(names[index].split()) if index < len(names) else ""
        if not name or len(name) > 24 or "$" in name:
            name = "I"
        under.append(f"{name} (column {index + 1})")
    return "\n".join([text, " · ".join(under)] if under else [text])

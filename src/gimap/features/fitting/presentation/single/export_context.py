"""State of the displayed model and input columns for Single analysis exports."""

from __future__ import annotations

from ...application.fit_quality import POOR_FIT, caution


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
            return "poor" if warning == POOR_FIT else "unfinished"
        return "fitted"
    if session.solutions_are_current():
        for solution in session.solutions:
            if solution.model == session.model:
                return "incomplete" if solution.incomplete else "candidate"
    if session.result is not None or session.solutions_searched():
        return "stale"
    if session.saved_fit is not None and session.saved_fit.model == session.model:
        return "saved"
    if any(item.model == session.model for item in session.solutions):
        return "candidate"
    return "unfitted"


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


def figure_caption(curve, state):
    text = CAPTIONS[state]
    mapping = curve.columns or {}
    index = mapping.get("intensity")
    if index is None:
        return text
    names = mapping.get("column_names") or ()
    name = " ".join(names[index].split()) if index < len(names) else ""
    if not name or len(name) > 24 or "$" in name:
        name = "I"
    return f"{text}\n{name} (column {index + 1})"

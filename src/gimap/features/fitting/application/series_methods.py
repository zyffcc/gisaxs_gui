"""A Methods and a Results paragraph for an in-situ series fitted in Fitting (Save ▸ Copy Methods Text, the series
report; Physics and Methods 9.8, 14.12).

Built like the paragraphs of one fit (``fit_methods``): English templates with their values, in a fixed order; the
window's ``tr`` translates them (``zh_methods.py``). The model is the start model of the series; how each frame was
started, the objective and the errors are those of the run. Frames are named by their number in the series, never by
file. The frames not fitted (failed, stopped, measured at another angle), those whose fit misses its curve
(``series_fit.poor_fit``) and those with a value the curve does not determine (``flagged_fit``) are said in the Results
paragraph; what to check before quoting follows the paragraphs (``CHECK_FIRST``).
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

from src.gimap.shared.methods_text import Phrase, render
from src.gimap.shared.version import REPOSITORY_URL, SOFTWARE

from .fit_methods import (CHECK_FIRST, ERRORS, ERRORS_LOG, MINIMISED_GLOBAL, MINIMISED_LOCAL, MODEL_NOT_INCLUDED,
                          OBJECTIVE_LOG, OBJECTIVE_POISSON, OBJECTIVE_RELATIVE, OBJECTIVE_SIGMA, _g,
                          _geometry_sentences, _held_sentences, _joined, _model_sentences, _resolution_sentences)
from .fit_quality import POOR_CHI2, POOR_FIT
from .series_fit import flagged_fit, poor_fit, several_exits

FITTED_SERIES = ("A total of {n} curves of the series ({points} points each, within |q| = {low}–{high} nm⁻¹) were "
                 "fitted one after the other with {software} ({url}).")
FITTED_SERIES_RANGE = ("A total of {n} curves of the series ({points} points each) were fitted one after the other "
                       "with {software} ({url}).")
FITTED_ONE = "One curve of the series ({points} points) was fitted with {software} ({url})."
EXIT_PER_FRAME = "Each curve was calculated at the exit angle of its own cut (α_f = {span}°)."
START_PREVIOUS = ("Each fit started from the result of the frame before it, the first from the start values; after a "
                  "failed or unconverged fit, from the start values again.")
START_SAME = "Every fit started from the same start values."
START_STAGES = ("Each fit started from the result of the frame before it, and from the start values at the first "
                "frame of each stage of the series and after a failed or unconverged fit.")
START_CHAIN = ("Each fit started from the result of the frame before it, the first from the start values; where that "
               "chain broke (a failed or unconverged fit, or a jump in χ²ᵣ), from the solution the software's network "
               "(Predict parameters) gave for the frame.")
START_PREDICT = "Each fit started from the solution the software's network (Predict parameters) gave for its curve."
START_PREDICT_FOLLOW = ("Each fit started from the solution the software's network (Predict parameters) gave for its "
                        "curve: of the solutions about as probable, the one closest to the fit of the frame before.")
BACKWARD = ("A second pass then went backward through the series, each frame started from the result of the frame "
            "after it, and the better of the two fits of each frame was kept.")
OBJECTIVE_MIXED = "{sigma} for the curves with point errors, and {log} for those without"
ERRORS_MIXED = ("The uncertainties are 1σ errors from the covariance matrix of each fit, scaled by χ²ᵣ (by the "
                "variance of ln I − ln M for the curves without point errors).")
SERIES_QUALITY = "{ok} of the {n} fits converged; χ²ᵣ ranged from {low} to {high}."
SERIES_QUALITY_ONE = "{ok} of the {n} fits converged, with χ²ᵣ = {chi2}."
SERIES_QUALITY_RMSE = "{ok} of the {n} fits converged; the log RMSE ranged from {low} to {high}."
SERIES_QUALITY_LOG = "{ok} of the {n} fits converged."
SERIES_POOR = ("In frames {frames} χ²ᵣ is above {limit} or the residuals stay on one side along stretches of the "
               "curve: the model does not describe these curves within their uncertainties.")
SERIES_POOR_ONE = ("In frame {frames} χ²ᵣ is above {limit} or the residuals stay on one side along stretches of the "
                   "curve: the model does not describe this curve within its uncertainties.")
SERIES_FLAGGED = ("In frames {frames} a value is not determined by the curve or stops at an end of its range (marked "
                  "in the table).")
SERIES_FLAGGED_ONE = ("In frame {frames} a value is not determined by the curve or stops at an end of its range "
                      "(marked in the table).")
SERIES_UNCONVERGED = "The fits of frames {frames} did not converge; their values are provisional."
SERIES_UNCONVERGED_ONE = "The fit of frame {frames} did not converge; its values are provisional."
SERIES_FAILED = "Frames {frames} could not be fitted."
SERIES_FAILED_ONE = "Frame {frames} could not be fitted."
SERIES_STOPPED = "Frames {frames} were not fitted: the run was stopped."
SERIES_STOPPED_ONE = "Frame {frames} was not fitted: the run was stopped."
SERIES_OTHER_ANGLE = "Frames {frames} were not fitted: they were measured at another incidence angle."
SERIES_OTHER_ANGLE_ONE = "Frame {frames} was not fitted: it was measured at another incidence angle."
SERIES_TABLE = "The values of every fitted frame, with their 1σ errors, are listed in the table of the series."
NO_SERIES_RESULT = "No methods text yet: fit the series first (Start)."

STARTS = {"previous": START_PREVIOUS, "same": START_SAME, "stages": START_STAGES, "chain": START_CHAIN}


def frame_list(numbers: Sequence[int]) -> str:
    """``1–3, 7``: frame numbers (from 1), runs joined by an en dash."""
    runs: list[list[int]] = []
    for number in sorted(set(int(value) for value in numbers)):
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    return ", ".join(str(first) if first == last else f"{first}–{last}" for first, last in runs)


def _numbers(frames) -> list[int]:
    return [frame.index + 1 for frame in frames]


def _frames_phrase(numbers: Sequence[int], many: str, one: str, **values) -> list:
    """The sentence of ``many`` frames, or of ``one``; none without frames."""
    if not numbers:
        return []
    return [Phrase(one if len(numbers) == 1 else many, {"frames": frame_list(numbers), **values})]


def _sigma_objective(result) -> Phrase:
    return Phrase({"poisson": OBJECTIVE_POISSON, "relative": OBJECTIVE_RELATIVE}.get(result.model.weighting,
                                                                                    OBJECTIVE_SIGMA))


def _span(values: Sequence[float], digits: int = 3) -> str:
    low, high = _g(min(values), digits), _g(max(values), digits)
    return low if low == high else f"{low}–{high}"


def _points(fitted) -> str:
    counts = sorted(int(frame.points) for frame in fitted)
    return str(counts[0]) if counts[0] == counts[-1] else f"{counts[0]}–{counts[-1]}"


def _quality(fitted, converged, weighted: bool) -> Phrase:
    """How many fits converged, and the range of their χ²ᵣ (σ-weighted fits) or log RMSE (fits on ln I)."""
    quality = {"ok": len(converged), "n": len(fitted)}
    if weighted:
        values = [float(frame.result.chi2_reduced) for frame in converged if frame.result.weighting == "sigma"]
    else:
        values = [float(frame.result.log_rmse) for frame in converged]
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return Phrase(SERIES_QUALITY_LOG, quality)
    low, high = _g(min(values), 3), _g(max(values), 3)
    if weighted and low == high:  # (one fit, or the same χ²ᵣ in all)
        return Phrase(SERIES_QUALITY_ONE, {**quality, "chi2": low})
    return Phrase(SERIES_QUALITY if weighted else SERIES_QUALITY_RMSE, {**quality, "low": low, "high": high})


def _first_sentence(settings, fitted) -> Phrase:
    values = {"n": len(fitted), "points": _points(fitted), "software": SOFTWARE, "url": REPOSITORY_URL}
    if len(fitted) == 1:
        return Phrase(FITTED_ONE, values)
    if settings.q_range is not None:
        low, high = sorted(float(value) for value in settings.q_range)
        return Phrase(FITTED_SERIES, {**values, "low": _g(low, 3), "high": _g(high, 3)})
    return Phrase(FITTED_SERIES_RANGE, values)


def _fitting_sentences(settings, fitted) -> list:
    """How each fit started, the objective and what the errors are."""
    if settings.method == "predict":
        follows = settings.follow and settings.start != "same"
        sentences = [Phrase(START_PREDICT_FOLLOW if follows else START_PREDICT)]
    else:
        sentences = [Phrase(STARTS.get(settings.start, START_PREVIOUS))]
    if settings.backward:
        sentences.append(Phrase(BACKWARD))
    weighted = [frame for frame in fitted if frame.result.weighting == "sigma"]
    if weighted and len(weighted) < len(fitted):  # (some curves without point errors)
        objective = Phrase(OBJECTIVE_MIXED, {"sigma": _sigma_objective(weighted[0].result),
                                             "log": Phrase(OBJECTIVE_LOG)})
        errors = Phrase(ERRORS_MIXED)
    elif weighted:
        objective, errors = _sigma_objective(weighted[0].result), Phrase(ERRORS)
    else:
        objective, errors = Phrase(OBJECTIVE_LOG), Phrase(ERRORS_LOG)
    template = MINIMISED_GLOBAL if settings.method == "global" else MINIMISED_LOCAL
    return sentences + [Phrase(template, {"objective": objective}), errors, Phrase(MODEL_NOT_INCLUDED)]


def series_methods_sentences(model, settings, frames) -> tuple[list, list]:
    """``(methods, results)``: the sentences of the two paragraphs (both empty without a fitted frame)."""
    ordered = sorted(frames, key=lambda item: item.index)
    fitted = [frame for frame in ordered if frame.fitted]
    if model is None or not fitted:
        return [], []
    methods = [_first_sentence(settings, fitted)]
    methods += _model_sentences(model) + _geometry_sentences(model) + _resolution_sentences(model)
    exits = [float(frame.exit_angle) for frame in fitted if frame.exit_angle is not None]
    if exits and several_exits(fitted, model):
        methods.append(Phrase(EXIT_PER_FRAME, {"span": _span(exits, 3)}))
    methods += _fitting_sentences(settings, fitted) + _held_sentences(model)

    converged = [frame for frame in fitted if frame.result.converged]
    weighted = any(frame.result.weighting == "sigma" for frame in fitted)
    poor = [frame for frame in fitted if poor_fit(frame)]
    results = [_quality(fitted, converged, weighted)]
    results += _frames_phrase(_numbers(poor), SERIES_POOR, SERIES_POOR_ONE, limit=f"{POOR_CHI2:g}")
    results += _frames_phrase(_numbers(f for f in fitted if flagged_fit(f) and f not in poor), SERIES_FLAGGED,
                              SERIES_FLAGGED_ONE)
    results += _frames_phrase(_numbers(f for f in fitted if not f.result.converged), SERIES_UNCONVERGED,
                              SERIES_UNCONVERGED_ONE)
    for state, many, one in (("failed", SERIES_FAILED, SERIES_FAILED_ONE),
                             ("stopped", SERIES_STOPPED, SERIES_STOPPED_ONE),
                             ("other angle", SERIES_OTHER_ANGLE, SERIES_OTHER_ANGLE_ONE)):
        results += _frames_phrase(_numbers(f for f in ordered if f.state == state), many, one)
    results.append(Phrase(SERIES_TABLE))
    return methods, results


def series_methods_text(model, settings, frames, *, translate: Callable[[str], str] = str) -> str:
    """The Methods paragraph and, after a blank line, the Results paragraph (``""`` without a fitted frame); when a
    frame's fit misses its curve, a line apart says what to check before quoting (``CHECK_FIRST``)."""
    methods, results = series_methods_sentences(model, settings, frames)
    if not methods:
        return ""
    poor = any(frame.fitted and poor_fit(frame) for frame in frames)
    note = "\n\n" + render(Phrase(CHECK_FIRST, {"caution": Phrase(POOR_FIT)}), translate) if poor else ""
    return _joined(methods, translate) + "\n\n" + _joined(results, translate) + note


TEMPLATES = (FITTED_SERIES, FITTED_SERIES_RANGE, FITTED_ONE, EXIT_PER_FRAME, START_PREVIOUS, START_SAME, START_STAGES,
             START_CHAIN, START_PREDICT, START_PREDICT_FOLLOW, BACKWARD, OBJECTIVE_MIXED, ERRORS_MIXED, SERIES_QUALITY,
             SERIES_QUALITY_ONE, SERIES_QUALITY_RMSE, SERIES_QUALITY_LOG, SERIES_POOR, SERIES_POOR_ONE, SERIES_FLAGGED,
             SERIES_FLAGGED_ONE, SERIES_UNCONVERGED, SERIES_UNCONVERGED_ONE, SERIES_FAILED, SERIES_FAILED_ONE,
             SERIES_STOPPED, SERIES_STOPPED_ONE, SERIES_OTHER_ANGLE, SERIES_OTHER_ANGLE_ONE, SERIES_TABLE,
             NO_SERIES_RESULT)
"""The templates of this module that need their translation (the shared ones are in ``fit_methods.TEMPLATES``)."""

__all__ = ["NO_SERIES_RESULT", "TEMPLATES", "frame_list", "series_methods_sentences", "series_methods_text"]

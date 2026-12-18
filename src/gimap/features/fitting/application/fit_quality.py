"""Interpret a manual fit separately from the numerical stopping condition."""
from __future__ import annotations

import math

from ..domain.fit_engine import residuals, systematic_misfit

POOR_CHI2 = 10.0
"""The same threshold as in the fitted series. A warning, never a rejection of points."""
POOR_FIT = ("Poor fit. Check the residuals, model and σ before quoting any fitted value "
            "(including size and spacing) or its uncertainty.")
UNFINISHED_FIT = "The optimizer did not converge. Treat all parameters and errors as provisional."
SYSTEMATIC_LIMIT = 1.0
"""``fit_engine.systematic_misfit`` above this: the residuals stay about σ or more on one side along stretches of the
curve (noise alone gives about 0.3; residuals of noise whose σ is too small by a factor k give 0.3 k, above this only
when χ²ᵣ is above about 11, where ``POOR_CHI2`` says it already)."""
SYSTEMATIC_FIT = ("The model misses the curve systematically: the residuals stay on one side along stretches of the "
                  "curve. Check them and the model (particle shape and size distribution; for a GISAXS cut also the "
                  "substrate and the angles) before quoting any fitted value or its uncertainty.")
MISFITS = (POOR_FIT, SYSTEMATIC_FIT)
"""The warnings that say the model does not describe the curve (a poor fit), as against a fit not finished."""


def poor_agreement(weighting, choice, reduced):
    """Only supplied uncertainties give this comparison a noise scale."""
    return (weighting == "sigma" and choice == "file" and reduced is not None
            and math.isfinite(reduced) and reduced > POOR_CHI2)


def systematic_disagreement(weighting, choice, size) -> bool:
    """Only supplied uncertainties put the residuals in units of σ."""
    return (weighting == "sigma" and choice == "file" and size is not None
            and math.isfinite(size) and size > SYSTEMATIC_LIMIT)


def caution(result):
    if result is None:
        return ""
    if result.stopped or not result.converged or getattr(result, "start_kept", False):
        return UNFINISHED_FIT
    if poor_agreement(result.weighting, result.model.weighting, result.chi2_reduced):
        return POOR_FIT
    if systematic_disagreement(result.weighting, result.model.weighting, getattr(result, "systematic", math.nan)):
        return SYSTEMATIC_FIT
    return ""


def solution_caution(model, data, chi2_reduced) -> str:
    """What ``caution`` says of a solution of Predict parameters (which has no fit result): ``POOR_FIT`` or
    ``SYSTEMATIC_FIT`` on ``data``, the points it fitted, with σ from the file; else ""."""
    if data is None or data.sigma is None or not data.q.size:
        return ""
    if poor_agreement("sigma", model.weighting, chi2_reduced):
        return POOR_FIT
    try:
        size = systematic_misfit(residuals(model, data), data.q)
    except (ValueError, FloatingPointError):
        return ""
    return SYSTEMATIC_FIT if systematic_disagreement("sigma", model.weighting, size) else ""

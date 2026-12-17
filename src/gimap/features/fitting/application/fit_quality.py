"""Interpret a manual fit separately from the numerical stopping condition."""
from __future__ import annotations

import math

POOR_CHI2 = 10.0
"""The same threshold as in the fitted series. A warning, never a rejection of points."""
POOR_FIT = ("Poor fit. Check the residuals, model and σ before quoting any fitted value "
            "(including size and spacing) or its uncertainty.")
UNFINISHED_FIT = "The optimizer did not converge. Treat all parameters and errors as provisional."


def poor_agreement(weighting, choice, reduced):
    """Only supplied uncertainties give this comparison a noise scale."""
    return (weighting == "sigma" and choice == "file" and reduced is not None
            and math.isfinite(reduced) and reduced > POOR_CHI2)


def caution(result):
    if result is None:
        return ""
    if result.stopped or not result.converged or getattr(result, "start_kept", False):
        return UNFINISHED_FIT
    if poor_agreement(result.weighting, result.model.weighting, result.chi2_reduced):
        return POOR_FIT
    return ""

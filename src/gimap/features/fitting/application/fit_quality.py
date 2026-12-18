"""Interpret a manual fit separately from the numerical stopping condition."""
from __future__ import annotations

import math

from ..domain.fit_engine import relative_misfit, residuals, systematic_misfit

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
SYSTEMATIC_RELATIVE = 0.01
"""``misfit_share`` above 0 and at or below this: the deviations the noise does not explain are about 1 % of the
intensity or less, the precision of the data (binning, q resolution, the shape of the size distribution), not a model that
misses the curve: ``PRECISE_DATA`` instead of ``POOR_FIT`` or ``SYSTEMATIC_FIT``."""
PRECISE_DATA = ("Where the model departs from the curve by more than the counting noise, it departs by about {percent} % "
                "of the intensity: precise data show small effects the model leaves out (binning, q resolution, the "
                "shape of the size distribution). The values are usable; their ± treat these deviations as noise, so "
                "they may be too small.")
MISFITS = (POOR_FIT, SYSTEMATIC_FIT)
"""The warnings that say the model does not describe the curve (a poor fit), as against a fit not finished."""


def poor_agreement(weighting, choice, reduced, share=math.nan):
    """Only supplied uncertainties give this comparison a noise scale; deviations all within ``SYSTEMATIC_RELATIVE``
    of the intensity (``share``, ``misfit_share``; NaN when not known) are the data's precision, not a poor fit."""
    return _too_large(weighting, choice, reduced, POOR_CHI2) and not _precise(share)


def systematic_disagreement(weighting, choice, size, share=math.nan) -> bool:
    """Only supplied uncertainties put the residuals in units of σ; deviations all within ``SYSTEMATIC_RELATIVE`` of
    the intensity (``share``, ``misfit_share``; NaN when not known) are the data's precision, not a misfit."""
    return _too_large(weighting, choice, size, SYSTEMATIC_LIMIT) and not _precise(share)


def misfit_share(windows, points) -> float:
    """How large the deviations the noise does not explain are, as a fraction of the intensity, from
    ``fit_engine.relative_misfit``'s ``(windows, points)``: the larger of the typical stretch and the largest single
    point; 0 when there is none, NaN when not known (no σ, too few points, or a result saved without it)."""
    if points is None or not math.isfinite(points):
        return math.nan
    return max(points, windows) if windows is not None and math.isfinite(windows) else points


def result_share(result) -> float:
    """``misfit_share`` of a fit result."""
    return misfit_share(getattr(result, "systematic_relative", math.nan), getattr(result, "point_relative", math.nan))


def _too_large(weighting, choice, value, limit) -> bool:
    return (weighting == "sigma" and choice == "file" and value is not None
            and math.isfinite(value) and value > limit)


def _precise(share) -> bool:
    return share is not None and math.isfinite(share) and 0.0 < share <= SYSTEMATIC_RELATIVE


def precise_data(result) -> float:
    """The relative deviation (%) for ``PRECISE_DATA`` when a finished fit is beyond the noise (χ²ᵣ above
    ``POOR_CHI2`` or residuals on one side along stretches of the curve) but its ``misfit_share`` is no more than
    ``SYSTEMATIC_RELATIVE``; else NaN."""
    if result is None or caution(result):
        return math.nan
    weighting, choice = result.weighting, result.model.weighting
    if not (_too_large(weighting, choice, result.chi2_reduced, POOR_CHI2)
            or _too_large(weighting, choice, getattr(result, "systematic", math.nan), SYSTEMATIC_LIMIT)):
        return math.nan
    share = result_share(result)
    return 100.0 * share if _precise(share) else math.nan


def precision_note(result) -> str:
    """``PRECISE_DATA`` with its percentage (English, as records keep it), or "" (``precise_data``)."""
    percent = precise_data(result)
    return PRECISE_DATA.format(percent=f"{percent:.2g}") if math.isfinite(percent) else ""


def caution(result):
    if result is None:
        return ""
    if result.stopped or not result.converged or getattr(result, "start_kept", False):
        return UNFINISHED_FIT
    share = result_share(result)
    if poor_agreement(result.weighting, result.model.weighting, result.chi2_reduced, share):
        return POOR_FIT
    if systematic_disagreement(result.weighting, result.model.weighting, getattr(result, "systematic", math.nan),
                               share):
        return SYSTEMATIC_FIT
    return ""


def solution_caution(model, data, chi2_reduced) -> str:
    """What ``caution`` says of a solution of Predict parameters (which has no fit result): ``POOR_FIT`` or
    ``SYSTEMATIC_FIT`` on ``data``, the points it fitted, with σ from the file; else ""."""
    if data is None or data.sigma is None or not data.q.size:
        return ""
    try:
        size = systematic_misfit(residuals(model, data), data.q)
        share = misfit_share(*relative_misfit(model, data))
    except (ValueError, FloatingPointError):
        size = share = math.nan
    if poor_agreement("sigma", model.weighting, chi2_reduced, share):
        return POOR_FIT
    return SYSTEMATIC_FIT if systematic_disagreement("sigma", model.weighting, size, share) else ""

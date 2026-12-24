"""Interpret a manual fit separately from the numerical stopping condition."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..domain.fit_engine import relative_misfit, residuals, systematic_misfit
from ..domain.fit_model import INFO, evaluate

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
PRECISE_DATA = ("Where the model departs from the curve by more than the counting noise, it departs by up to "
                "{percent} % of the intensity: precise data show small effects the model leaves out (binning, "
                "q resolution, the shape of the size distribution). The values are usable; their ± treat these "
                "deviations as noise, so they may be too small.")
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


def solution_verdict(model, data, chi2_reduced) -> tuple[str, float]:
    """What ``caution`` says of a solution of Predict parameters (which has no fit result), on ``data``, the points it
    fitted, with σ from the file, as a word for records: "poor" (``POOR_FIT``), "systematic" (``SYSTEMATIC_FIT``),
    "precise" (beyond the noise by no more than ``SYSTEMATIC_RELATIVE`` of the intensity: ``PRECISE_DATA``) or "";
    and the size (%) of the deviations the noise does not explain (``misfit_share``; NaN when not known)."""
    if data is None or data.sigma is None or not data.q.size:
        return "", math.nan
    try:
        size = systematic_misfit(residuals(model, data), data.q)
        share = misfit_share(*relative_misfit(model, data))
    except (ValueError, FloatingPointError):
        size = share = math.nan
    percent = 100.0 * share if share is not None and math.isfinite(share) else math.nan
    if poor_agreement("sigma", model.weighting, chi2_reduced, share):
        return "poor", percent
    if systematic_disagreement("sigma", model.weighting, size, share):
        return "systematic", percent
    beyond = (_too_large("sigma", model.weighting, chi2_reduced, POOR_CHI2)
              or _too_large("sigma", model.weighting, size, SYSTEMATIC_LIMIT))
    return ("precise" if beyond and _precise(share) else ""), percent


def solution_caution(model, data, chi2_reduced) -> str:
    """``POOR_FIT``, ``SYSTEMATIC_FIT`` or "" for a solution of Predict parameters (``solution_verdict``)."""
    return {"poor": POOR_FIT, "systematic": SYSTEMATIC_FIT}.get(solution_verdict(model, data, chi2_reduced)[0], "")


PEAK_RISE = math.log(1.25)
"""How much the measured curve must rise into a maximum (in ln I) for ``missed_peak``."""
PEAK_QR = 3.5
"""Highest q·R of such a maximum: below the first maximum of a form factor after its first minimum (q·R ≈ 5–6)."""
PEAK_BELOW = math.log(30.0)
"""How far such a maximum may lie below the highest intensity at smaller q (a bright beam tail): a form factor's
first maximum after its minimum is below 1/58 of I(0)."""


def missed_peak(model, data) -> Optional[float]:
    """q (nm⁻¹) of an interference peak that a model of a horizontal cut without S(q) misses, else None. The measured
    curve (ln I, a running median of seven points) has a maximum (the highest within three points either side, and
    falling by more than 10 % after it) that is not among the first or last 5 % of the points nor below 1.3 q_min (a
    beamstop edge), into which it rises by more than 25 % from points above 2σ, at q·R ≤ ``PEAK_QR`` for the largest
    R of the model (a form factor alone does not rise there) and less than ``PEAK_BELOW`` below the highest intensity
    at smaller q; the model lies more than 10 % and, with σ, more than 3σ below it. None for a vertical cut and when a
    particle has S(q) on."""
    if not model.components or any(c.structure for c in model.components) or getattr(model, "cut", None) is not None:
        return None
    return _peak_missed(model, data)


def lost_peak(model, data) -> Optional[float]:
    """q (nm⁻¹) of an interference peak that a model of a horizontal cut misses although its S(q) washed out (a
    paracrystal with σnn/D of ``WASHED_OUT`` or more, or its distance at a bound), else None: the distance started
    too far from the peak, and the fit washed the peak out instead of moving to it. The peak is found as
    ``missed_peak`` finds one, but at any height below a beam tail at smaller q: with S(q) in the model, q·R ≤
    ``PEAK_QR`` alone keeps a form factor's maxima out. None for a vertical cut."""
    if getattr(model, "cut", None) is not None or not any(_washed_out(c) for c in model.components):
        return None
    return _peak_missed(model, data, below=math.inf)


def _washed_out(component) -> bool:
    """Whether ``component``'s paracrystal S(q) has no peak left: σnn/D of ``WASHED_OUT`` or more, or D at a bound."""
    if not component.structure or "sigma_nn" not in component.params:
        return False
    distance = component.params["D"]
    return (component.value("sigma_nn") >= WASHED_OUT
            or not distance.lower * 1.001 < distance.value < distance.upper / 1.001)


def _peak_missed(model, data, below: float = PEAK_BELOW) -> Optional[float]:
    q, y = np.asarray(data.q, float), np.asarray(data.intensity, float)
    sigma = None if data.sigma is None else np.asarray(data.sigma, float)
    keep = np.isfinite(q) & (q > 0) & np.isfinite(y) & (y > 0)
    if sigma is not None:
        keep &= np.isfinite(sigma) & (sigma > 0)
    order = np.argsort(q[keep])
    q, y = q[keep][order], y[keep][order]
    sigma = None if sigma is None else sigma[keep][order]
    if q.size < 15:
        return None
    ln = np.log(y)
    smooth = np.array([np.median(ln[max(0, k - 3):k + 4]) for k in range(ln.size)])
    clear = np.ones(q.size, bool) if sigma is None else y > 2.0 * sigma  # a trough of noise near zero is no rise
    radius = max(c.value("R") for c in model.components)
    edge = max(3, q.size // 20)
    best = None
    for k in range(edge, q.size - edge):
        if (q[k] * radius > PEAK_QR or q[k] <= 1.3 * q[0] or smooth[k] < smooth[k - 3:k + 4].max()
                or smooth[k] <= smooth[k + 1:].min() + 0.1 or not clear[:k].any()):
            continue
        rise = smooth[k] - smooth[:k][clear[:k]].min()
        if rise > PEAK_RISE and smooth[k] > smooth[:k].max() - below and (best is None or rise > best[1]):
            best = (k, rise)
    if best is None:
        return None
    k = best[0]
    with np.errstate(all="ignore"):
        expected = float(evaluate(model, q[k:k + 1])[0])
    if not (math.isfinite(expected) and expected > 0) or smooth[k] - math.log(expected) <= 0.1:
        return None
    if sigma is not None and math.exp(smooth[k]) - expected <= 3.0 * sigma[k]:
        return None
    return float(q[k])


WASHED_OUT = 0.5
"""σnn/D from which a paracrystal's peak is washed out: ``with_structure_from_peak`` starts it again."""


def with_structure_from_peak(model, peak: float):
    """``model`` with S(q) on for every particle and its distance started from the peak at ``peak`` (nm⁻¹): D = 2π/q
    for the 1D paracrystal, the lattice constant 4π/(√3 q) for the 2D hexagonal one (its first peak at 4π/(√3 a)),
    R_HS = π/q for hard spheres (φ at least 0.2), never below what keeps neighbours apart (2.1 R; R). The distance is
    freed unless it is linked: a value held while S(q) was off was not in use. A σnn/D of ``WASHED_OUT`` or more (no
    peak left) starts again from its default."""
    from dataclasses import replace

    components = []
    for component in model.components:
        params, radius = dict(component.params), component.value("R")
        if component.interference == "hard_sphere" and "R_hs" in params:
            starts = {"R_hs": max(math.pi / peak, radius)}
            if "phi" in params and params["phi"].value < 0.2:
                starts["phi"] = 0.2
        else:
            spacing = 4 * math.pi / (math.sqrt(3) * peak) if component.interference == "hex2d" else 2 * math.pi / peak
            starts = {"D": max(spacing, 2.1 * radius)}
            if "sigma_nn" in params and params["sigma_nn"].value >= WASHED_OUT:
                starts["sigma_nn"] = INFO["sigma_nn"].value
        for key, value in starts.items():
            parameter = params[key]
            params[key] = replace(parameter, value=float(min(max(value, parameter.lower), parameter.upper)),
                                  free=parameter.free or not parameter.tie)
        components.append(replace(component, structure=True, params=params))
    return replace(model, components=tuple(components))


COUPLING_SPREAD = 0.05
"""Smallest σR/R of a population with S(q) for which ``other_coupling`` offers the other coupling: with sizes this
alike LMA and DA give nearly the same curve."""


def other_coupling(model) -> Optional[str]:
    """The coupling (``lma`` / ``da``) to try after a poor fit, else None: the other one than that of the first
    population with S(q), when a population with S(q) has sizes that spread (σR/R ≥ ``COUPLING_SPREAD``). LMA puts
    each size among neighbours of its own size, DA makes sizes independent of positions; near the interference peak
    they differ by tens of per cent, and which one a sample follows is not known beforehand."""
    structured = [c for c in model.components if c.structure and "sigma_R" in c.keys()]
    if not any(c.value("sigma_R") >= COUPLING_SPREAD for c in structured):
        return None
    return "da" if structured[0].coupling == "lma" else "lma"


def inside_layer(model):
    """``model`` with its particles spread through the top layer they sit on, to try after a poor fit, else None: a
    coated substrate (a top layer, or a layer thicker than the beam reaches) with the particles on its surface, shapes
    computed inside a layer (spheres, upright cylinders), and, for a thick layer, absorption (Physics and Methods
    9.21)."""
    from dataclasses import replace

    from ..domain.cut_model.film import FAMILIES

    substrate = model.substrate
    if substrate is None or substrate.placement != "surface" or not (substrate.layers or substrate.under):
        return None
    if not model.components or any(c.family not in FAMILIES for c in model.components):
        return None
    if not substrate.layers:
        try:
            if not substrate.optical(model.globals["wavelength"].value)[1] > 0:
                return None
        except ValueError:
            return None
    return replace(model, substrate=replace(substrate, placement="spread"))


def with_coupling(model, coupling: str):
    """``model`` with ``coupling`` for every population with S(q); the values are kept."""
    from dataclasses import replace

    return replace(model, components=tuple(replace(c, coupling=coupling) if c.structure else c
                                           for c in model.components))

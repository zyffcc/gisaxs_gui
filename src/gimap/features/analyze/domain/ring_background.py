"""The background under a diffraction ring in I(q), and whether a ring stands above it (Physics and Methods 7.7).

A Gaussian and a pseudo-Voigt (its Lorentzian share η free between 0 and 1), each on a straight baseline, are fitted to
I(q) over three window widths around the ring, and the pseudo-Voigt is kept when the corrected Akaike criterion prefers
it: a Gaussian line cannot take a ring's Lorentzian tails, and its baseline then rises under the ring by a few per cent
of the ring's height, which is subtracted at every χ; where the line has no such tails, η free only widens the error of
the baseline. Where the baseline curves (the steep
small-angle tail under a low-q ring, a broad halo under a sharp ring), the straight line passes above or below it at
the ring; a baseline with a quadratic term is kept instead when it fits better by the corrected Akaike criterion and
the quadratic term and the peak each stand above three standard errors. On the curved baseline η stays at the value
of the straight fit, so the curvature cannot stand in for the tails. The peak on the curved baseline is no wider than
twice the window, so the baseline cannot take the ring's top for a halo. Without a peak fit the mean of I(q) beside the
window is the background."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .binning import BinnedMean
from .peak_fit import GAUSSIAN, PSEUDO_VOIGT, fit_peak, shape

BACKGROUND_PEAK = "local linear background of a Gaussian fit to I(q)"
BACKGROUND_CURVED = "local quadratic background of a Gaussian fit to I(q)"
BACKGROUND_PEAK_PV = "local linear background of a pseudo-Voigt fit to I(q)"
BACKGROUND_CURVED_PV = "local quadratic background of a pseudo-Voigt fit to I(q)"
RING_FITS = (BACKGROUND_PEAK, BACKGROUND_CURVED, BACKGROUND_PEAK_PV, BACKGROUND_CURVED_PV)
"""The sources of a background read from a line fitted to I(q)."""
BACKGROUND_FLANKS = "mean of I(q) beside the window"
BACKGROUND_NONE = "none"
CURVED_STANDS = 3.0
"""The quadratic term of the baseline, and the peak on it, are kept when each is more than this many times its
standard error (and the corrected Akaike criterion prefers them)."""
SECTOR_DEG = 15.0
"""The width of the |χ| sectors in which a ring that is narrow in χ is looked for (``ring_excess``)."""


@dataclass(frozen=True)
class RingBackground:
    value: float
    source: str
    sigma: Optional[float] = None
    """The standard error of ``value`` from the fit (``None`` without a fit)."""
    centre: float = math.nan
    """The q of the line fitted to I(q) (NaN without a fit); it may lie outside the window."""
    fwhm: float = math.nan
    """The FWHM of that line (NaN without a fit)."""
    eta: float = 0.0
    """Its Lorentzian share η (0: a Gaussian)."""


ETA_FLOOR = 1e-3
"""A pseudo-Voigt whose Lorentzian share stops below this is the Gaussian."""


def _aicc(chi2: float, parameters: int, points: int) -> float:
    """The corrected Akaike criterion with the scale of the errors free, N ln(χ²/N) + 2K + 2K(K + 1)/(N − K − 1) with
    K = p + 1 (the scale is the extra parameter): a misfit that leaves χ²_red well above 1 (a halo's curvature, a line
    shape no model has) does not then reward every added parameter by the χ² it removes. With χ²_red near 1 it
    compares as χ² + 2K + … Infinite (the model is not preferred) with too few points for the correction."""
    points, k = int(points), parameters + 1
    if points <= k + 1:
        return math.inf
    return points * math.log(max(float(chi2), 1e-300) / points) + 2.0 * k + 2.0 * k * (k + 1) / (points - k - 1)


def _curved(x, y, s, fit, centre: float, low: float, high: float) -> Optional[RingBackground]:
    """The line of ``fit`` (its η fixed) on a quadratic baseline, when it fits better than ``fit`` on a straight one
    (AICc)."""
    from scipy.optimize import curve_fit

    if not (np.isfinite(fit.fwhm) and fit.fwhm > 0) or x.size < 12 or s.size != x.size or not x[-1] > x[0]:
        return None
    slope = fit.background[1] if np.isfinite(fit.background[1]) else 0.0

    eta = float(np.clip(fit.eta, 0.0, 1.0)) if fit.profile == PSEUDO_VOIGT and np.isfinite(fit.eta) else 0.0

    def model(xs, c, w, a, c0, c1, c2):
        offset = xs - centre
        return a * shape(xs, c, w, eta, PSEUDO_VOIGT) + c0 + c1 * offset + c2 * offset**2

    span, width = float(x[-1] - x[0]), high - low
    step = float(np.median(np.diff(x)))
    scale = max(float(np.nanmax(np.abs(y))), 1e-12)
    # The ring's width is bounded by the window, not by the straight fit: on a halo that one takes the halo's top.
    narrowest, widest = 2.0 * step, 2.0 * width
    start = float(np.clip(min(fit.fwhm, width), narrowest, widest))
    p0 = [float(np.clip(fit.center, low, high)), start, max(fit.area, 1e-12), fit.background_center, slope, 0.0]
    lower = [low, narrowest, 0.0, -np.inf, -np.inf, -np.inf]
    upper = [high, widest, np.inf, np.inf, np.inf, np.inf]
    x_scale = [start, start, max(fit.area, 1e-12), scale, scale / span, scale / span**2]
    try:
        popt, pcov = curve_fit(model, x, y, p0=p0, sigma=s, absolute_sigma=True, bounds=(lower, upper),
                               maxfev=20000, x_scale=x_scale)
    except (RuntimeError, ValueError):
        return None
    straight = float(np.sum(((y - fit.fitted) / s) ** 2))
    curved = float(np.sum(((y - model(x, *popt)) / s) ** 2))
    if not _aicc(curved, 6, x.size) < _aicc(straight, 5, x.size):
        return None
    chi2_red = curved / max(1, x.size - 6)
    inflate = max(1.0, chi2_red)
    area_err, curve_err = (math.sqrt(max(0.0, float(pcov[index, index])) * inflate) for index in (2, 5))
    if popt[2] <= 0.0 or not area_err < popt[2] / CURVED_STANDS or not curve_err < abs(popt[5]) / CURVED_STANDS:
        return None
    error = math.sqrt(max(0.0, float(pcov[3, 3])) * inflate)
    return RingBackground(float(popt[3]), BACKGROUND_CURVED_PV if eta > 0.0 else BACKGROUND_CURVED,
                          error if np.isfinite(error) else None, float(popt[0]), float(popt[1]), eta)


BALANCE_SECTOR_DEG = 5.0
"""The χ sectors of ``balanced_radial``."""


@dataclass(frozen=True)
class SectorRadial:
    """I(q) of ``balanced_radial`` with the χ centres (°) and weights (sum 1) of the sectors it averages; both empty
    when it is the mean of all pixels."""
    x: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    sector_chi: np.ndarray
    sector_weights: np.ndarray


def balanced_radial(q, chi, intensity, errors, left: float, right: float, bins: int):
    """``(x, y, sigma)`` of ``sector_radial``."""
    found = sector_radial(q, chi, intensity, errors, left, right, bins)
    return found.x, found.y, found.sigma


def sector_radial(q, chi, intensity, errors, left: float, right: float, bins: int) -> SectorRadial:
    """I(q) over ``left``–``right`` as the weighted mean of the pixel means of the χ sectors that reach every bin, each
    sector with one weight at all q, the inverse of the median variance of its bin means.

    The mean of all pixels of a q bin weighs each χ by its share of the bin's pixels, and that share jumps from bin to
    bin with the pixel grid (a ring a few pixels wide meets the grid differently at each radius). Over a ring whose
    intensity lies in a few degrees of χ (a textured film) the jumps make I(q) jagged, and no line shape fits it; with
    a sector's weight the same at every q the ring keeps its own line shape, and a sector of many pixels still counts
    more than one of few. The baseline is then this weighted mean of the sectors' backgrounds (a sector of higher
    background has the larger variance and the smaller weight), and the side bands are referred to b with the same
    weights (``ring_side_bands.chi_background``). With fewer than three such sectors (a ring cut by the detector edge
    or the missing wedge), the mean of all pixels per bin."""
    q, chi, intensity = (np.asarray(value, dtype=float) for value in (q, chi, intensity))
    edges = np.linspace(float(left), float(right), max(1, int(bins)) + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    means, variances, centres_deg = [], [], []
    for start in np.arange(-90.0, 90.0, BALANCE_SECTOR_DEG):
        chosen = (chi >= start) & (chi < start + BALANCE_SECTOR_DEG)
        if not chosen.any():
            continue
        acc = BinnedMean(edges)
        acc.add(q[chosen], intensity[chosen], errors=errors.subset(chosen))
        x, y, s, _ = acc.result(counts=errors)
        if x.size == centres.size:  # (every bin reached)
            means.append(y)
            variances.append(s ** 2)
            centres_deg.append(start + 0.5 * BALANCE_SECTOR_DEG)
    if len(means) >= 3:
        means, variances = np.asarray(means), np.asarray(variances)
        typical = np.median(variances, axis=1)
        weights = np.where(typical > 0, 1.0 / np.where(typical > 0, typical, 1.0), 0.0)
        if not weights.sum() > 0:
            weights = np.ones(len(means))
        weights = weights / weights.sum()
        return SectorRadial(centres, weights @ means, np.sqrt((weights ** 2) @ variances), np.asarray(centres_deg),
                            weights)
    acc = BinnedMean(edges)
    acc.add(q, intensity, errors=errors)
    x, y, s, _ = acc.result(counts=errors)
    return SectorRadial(x, y, s, np.empty(0), np.empty(0))


def local_background(x, y, sigma, low: float, high: float) -> RingBackground:
    """The background of I(q) at the centre of the window ``low``–``high`` (see the module docstring)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    s = np.ones_like(y) if sigma is None else np.asarray(sigma, dtype=float)
    low, high = sorted((float(low), float(high)))
    centre, half = 0.5 * (low + high), 0.5 * (high - low)
    span = (centre - 3.0 * half, centre + 3.0 * half)
    fit = _preferred_line(x, y, s, span, low, high)
    found = fit.center if fit.ok and np.isfinite(fit.center) else math.nan
    if fit.ok and low <= fit.center <= high and np.isfinite(fit.background_center):
        curved = _curved(fit.x, fit.y, _fitted_sigma(x, y, s, span), fit, centre, low, high)
        if curved is not None:
            return curved
        error = fit.background_center_err
        eta = float(fit.eta) if fit.profile == PSEUDO_VOIGT and np.isfinite(fit.eta) else 0.0
        return RingBackground(float(fit.background_center), BACKGROUND_PEAK_PV if eta > 0.0 else BACKGROUND_PEAK,
                              error if np.isfinite(error) else None, found,
                              float(fit.fwhm) if np.isfinite(fit.fwhm) else math.nan, eta)
    beside = np.isfinite(y) & (((x >= low - half) & (x < low)) | ((x > high) & (x <= high + half)))
    if beside.any():
        return RingBackground(float(np.mean(y[beside])), BACKGROUND_FLANKS, None, found)
    return RingBackground(0.0, BACKGROUND_NONE, None, found)


def _preferred_line(x, y, s, span, low: float, high: float):
    """The Gaussian fit, or the pseudo-Voigt one when both find the ring in the window and the corrected Akaike
    criterion prefers it (one parameter more); the one that finds it when only one does."""
    gaussian = fit_peak(x, y, s, span, profile=GAUSSIAN)
    voigt = fit_peak(x, y, s, span, profile=PSEUDO_VOIGT)
    inside = [fit for fit in (gaussian, voigt) if fit.ok and low <= fit.center <= high]
    if len(inside) < 2:
        return inside[0] if inside else gaussian if gaussian.ok else voigt
    sigma = _fitted_sigma(x, y, s, span)
    if sigma.size != gaussian.y.size or sigma.size != voigt.y.size:
        return gaussian
    scores = [_aicc(float(np.sum(((fit.y - fit.fitted) / sigma) ** 2)), parameters, sigma.size)
              for fit, parameters in ((gaussian, 5), (voigt, 6))]
    return voigt if scores[1] < scores[0] and voigt.eta > ETA_FLOOR else gaussian


def _fitted_sigma(x, y, s, span) -> np.ndarray:
    """The σ of the points ``fit_peak`` fitted, in its order (its ``x`` and ``y`` are sorted and kept)."""
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(s) & (x >= span[0]) & (x <= span[1])
    order = np.argsort(x[keep])
    chosen = s[keep][order]
    return np.where(chosen > 0, chosen, np.nanmedian(chosen[chosen > 0]) if (chosen > 0).any() else 1.0)


def ring_excess(q, abs_chi, signal, errors, low: float, high: float) -> Optional[dict]:
    """How many standard errors the mean pixel of the window stands above the mean of the bands beside it (each
    half the window wide, so the straight line between them is the background at the ring), over all χ and in the
    |χ| sector of ``SECTOR_DEG`` where it stands highest: ``{"sigmas", "chi_deg", "all_sigmas"}``, ``chi_deg`` the
    sector or ``None`` when all χ stand highest. ``None`` when a band has no pixel."""
    low, high = sorted((float(low), float(high)))
    width = high - low
    bands = ((q >= low - 0.5 * width) & (q < low), (q >= low) & (q <= high), (q > high) & (q <= high + 0.5 * width))
    sectors = max(1, int(round(90.0 / SECTOR_DEG)))
    found = []
    for bins in (1, sectors):
        means, sigmas = [], []
        for band in bands:
            acc = BinnedMean.linear(0.0, 90.0, bins)
            acc.add(abs_chi[band], signal[band], errors=errors.subset(band))
            centres, mean, sigma, _ = acc.result(counts=errors)
            full_mean, full_sigma = np.full(bins, np.nan), np.full(bins, np.nan)
            index = np.clip(np.floor(np.asarray(centres) / (90.0 / bins)).astype(int), 0, bins - 1)
            full_mean[index], full_sigma[index] = mean, sigma
            means.append(full_mean)
            sigmas.append(full_sigma)
        excess = means[1] - 0.5 * (means[0] + means[2])
        error = np.sqrt(sigmas[1] ** 2 + 0.25 * (sigmas[0] ** 2 + sigmas[2] ** 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            found.append(np.where(np.isfinite(excess) & (error > 0), excess / error, np.nan))
    whole, sector = found
    if not np.isfinite(whole[0]) and not np.isfinite(sector).any():
        return None
    best = int(np.nanargmax(sector)) if np.isfinite(sector).any() else None
    all_sigmas = float(whole[0]) if np.isfinite(whole[0]) else math.nan
    if best is None or (np.isfinite(all_sigmas) and all_sigmas >= sector[best]):
        return {"sigmas": all_sigmas, "chi_deg": None, "all_sigmas": all_sigmas}
    step = 90.0 / sectors
    return {"sigmas": float(sector[best]), "chi_deg": [best * step, (best + 1) * step], "all_sigmas": all_sigmas}


__all__ = [
    "BACKGROUND_CURVED", "BACKGROUND_CURVED_PV", "BACKGROUND_FLANKS", "BACKGROUND_NONE", "BACKGROUND_PEAK",
    "BACKGROUND_PEAK_PV", "RING_FITS", "RingBackground", "SECTOR_DEG", "SectorRadial", "balanced_radial",
    "sector_radial",
    "local_background", "ring_excess",
]

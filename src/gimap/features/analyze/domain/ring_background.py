"""The background under a diffraction ring in I(q), and whether a ring stands above it (Physics and Methods 7.7).

A Gaussian on a straight baseline is fitted to I(q) over three window widths around the ring. Where the baseline
curves (the steep small-angle tail under a low-q ring, a broad halo under a sharp ring), the straight line passes
above or below it at the ring; a baseline with a quadratic term is kept instead when it fits better by the corrected
Akaike criterion and the quadratic term and the peak each stand above three standard errors. The peak on the curved
baseline is no wider than twice the window, so the baseline cannot take the ring's top for a halo. Without a peak fit the mean of I(q) beside the window is the background."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .binning import BinnedMean
from .peak_fit import GAUSSIAN, fit_peak, shape

BACKGROUND_PEAK = "local linear background of a Gaussian fit to I(q)"
BACKGROUND_CURVED = "local quadratic background of a Gaussian fit to I(q)"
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
    """The q of the Gaussian fitted to I(q) (NaN without a fit); it may lie outside the window."""
    fwhm: float = math.nan
    """The FWHM of that Gaussian (NaN without a fit)."""


def _aicc(chi2: float, parameters: int, points: int) -> float:
    return chi2 + 2.0 * parameters + 2.0 * parameters * (parameters + 1) / max(1, points - parameters - 1)


def _curved(x, y, s, fit, centre: float, low: float, high: float) -> Optional[RingBackground]:
    """The Gaussian on a quadratic baseline, when it fits better than ``fit`` on a straight one (AICc)."""
    from scipy.optimize import curve_fit

    if not (np.isfinite(fit.fwhm) and fit.fwhm > 0) or x.size < 12 or s.size != x.size or not x[-1] > x[0]:
        return None
    slope = fit.background[1] if np.isfinite(fit.background[1]) else 0.0

    def model(xs, c, w, a, c0, c1, c2):
        offset = xs - centre
        return a * shape(xs, c, w, 0.0, GAUSSIAN) + c0 + c1 * offset + c2 * offset**2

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
    return RingBackground(float(popt[3]), BACKGROUND_CURVED, error if np.isfinite(error) else None, float(popt[0]),
                          float(popt[1]))


def local_background(x, y, sigma, low: float, high: float) -> RingBackground:
    """The background of I(q) at the centre of the window ``low``–``high`` (see the module docstring)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    s = np.ones_like(y) if sigma is None else np.asarray(sigma, dtype=float)
    low, high = sorted((float(low), float(high)))
    centre, half = 0.5 * (low + high), 0.5 * (high - low)
    span = (centre - 3.0 * half, centre + 3.0 * half)
    fit = fit_peak(x, y, s, span, profile=GAUSSIAN)
    found = fit.center if fit.ok and np.isfinite(fit.center) else math.nan
    if fit.ok and low <= fit.center <= high and np.isfinite(fit.background_center):
        curved = _curved(fit.x, fit.y, _fitted_sigma(x, y, s, span), fit, centre, low, high)
        if curved is not None:
            return curved
        error = fit.background_center_err
        return RingBackground(float(fit.background_center), BACKGROUND_PEAK, error if np.isfinite(error) else None,
                              found, float(fit.fwhm) if np.isfinite(fit.fwhm) else math.nan)
    beside = np.isfinite(y) & (((x >= low - half) & (x < low)) | ((x > high) & (x <= high + half)))
    if beside.any():
        return RingBackground(float(np.mean(y[beside])), BACKGROUND_FLANKS, None, found)
    return RingBackground(0.0, BACKGROUND_NONE, None, found)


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
    "BACKGROUND_CURVED", "BACKGROUND_FLANKS", "BACKGROUND_NONE", "BACKGROUND_PEAK", "RingBackground", "SECTOR_DEG",
    "local_background", "ring_excess",
]

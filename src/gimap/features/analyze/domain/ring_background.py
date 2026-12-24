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
twice the window, so the baseline cannot take the ring's top for a halo. The background is the baseline's mean over the
window, the same mean that I(χ) takes of the window's pixels.

A sharp ring on the flank of a broad peak of I(q) (an amorphous halo) sits where the baseline turns, and both baselines
can take the broad peak's top for the ring. The frame's broad peaks are therefore fitted on I(q) without the rings on
them (``shared.amorphous_halo``), and a ring narrow beside such a peak and close to its centre gets that peak's
Gaussian, centre and width held, times a free amplitude, plus a straight line; its error adds the larger shift when η
is held 0.2 below and above its fitted value, and the spreads when the broad peak's centre and its width move by their
errors. Without a peak fit whose centre lies in the window, a straight line and a parabola are fitted to I(q) over
three window widths without the window, and the parabola is kept on the same terms as the quadratic baseline under a
ring: the corrected Akaike criterion prefers it and its quadratic term stands above three standard errors. On the
steep small-angle tail the mean of I(q) beside the window lies above the mean under it (the tail is convex), and a
frame without a ring then gets a net intensity below zero at every χ. Otherwise the straight line's mean over the
window is the background (its error enters rDoC's); with fewer than three points on a side of the window, the mean of
I(q) beside it."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np

from .binning import BinnedMean
from .peak_fit import GAUSSIAN, PSEUDO_VOIGT, fit_peak, shape

BACKGROUND_PEAK = "local linear background of a Gaussian fit to I(q)"
BACKGROUND_CURVED = "local quadratic background of a Gaussian fit to I(q)"
BACKGROUND_PEAK_PV = "local linear background of a pseudo-Voigt fit to I(q)"
BACKGROUND_CURVED_PV = "local quadratic background of a pseudo-Voigt fit to I(q)"
BACKGROUND_HALO = "local background of a Gaussian fit to I(q): the broad peak under the ring and a straight line"
BACKGROUND_HALO_PV = "local background of a pseudo-Voigt fit to I(q): the broad peak under the ring and a straight line"
RING_FITS = (BACKGROUND_PEAK, BACKGROUND_CURVED, BACKGROUND_PEAK_PV, BACKGROUND_CURVED_PV, BACKGROUND_HALO,
             BACKGROUND_HALO_PV)
"""The sources of a background read from a line fitted to I(q)."""
BACKGROUND_FLANKS = "mean of I(q) beside the window"
BACKGROUND_FLANKS_LINE = "mean over the window of a straight line fitted to I(q) beside the window"
BACKGROUND_FLANKS_CURVED = "mean over the window of a parabola fitted to I(q) beside the window"
BACKGROUND_NONE = "none"
CURVED_STANDS = 3.0
"""The quadratic term of the baseline, and the peak on it, are kept when each is more than this many times its
standard error (and the corrected Akaike criterion prefers them)."""
SECTOR_DEG = 15.0
"""The width of the |χ| sectors in which a ring that is narrow in χ is looked for (``ring_excess``)."""
HALO_NEAR, HALO_REACH = 1.0, 1.5
"""A ring within ``HALO_NEAR`` FWHM of a broad peak of I(q) has that peak's shape under it; one between ``HALO_NEAR``
and ``HALO_REACH`` FWHM when the broad peak's amplitude there stands above ``HALO_STANDS`` standard errors."""
HALO_NARROW = 0.6
"""Only a ring whose window is narrower than this many FWHM of the broad peak sits on it (not the broad peak itself)."""
HALO_STANDS = 3.0
ETA_MOVE = 0.2
"""On a broad peak the ring's Lorentzian tails and the broad peak's amplitude trade against each other: the larger
shift of b when η is held this far below and above its fitted value (within 0–1) enters b's error."""


@dataclass(frozen=True)
class Baseline:
    """The baseline B(q) fitted under a ring: a polynomial in q − ``origin`` (``coefficients`` from the constant up)
    plus, on a broad peak, ``halo`` = (amplitude, centre, FWHM) times that peak's Gaussian."""
    origin: float
    coefficients: tuple
    halo: Optional[tuple] = None

    def __call__(self, q):
        q = np.asarray(q, dtype=float)
        offset = q - self.origin
        values = np.zeros_like(q)
        for power, coefficient in enumerate(self.coefficients):
            values = values + float(coefficient) * offset**power
        if self.halo is not None:
            amplitude, centre, fwhm = self.halo
            values = values + amplitude * np.exp(-4.0 * math.log(2.0) * ((q - centre) / fwhm) ** 2)
        return values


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
    halo: Optional[object] = None
    """The broad peak of I(q) whose shape is in the baseline (``shared.amorphous_halo.Halo``), when it is."""
    baseline: Optional[Baseline] = None
    """B(q) of the fit; ``value`` is its mean over the window (``None`` without a fit)."""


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
    # (b is the baseline's mean over the window, where I(χ) takes the mean pixel: on a curved baseline that is not its
    # value at the centre)
    offsets = x[(x >= low) & (x <= high)] - centre
    gradient = np.array([0.0, 0.0, 0.0, 1.0, float(np.mean(offsets)), float(np.mean(offsets**2))]) if offsets.size \
        else np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    error = math.sqrt(max(0.0, float(gradient @ pcov @ gradient)) * inflate)
    return RingBackground(float(gradient @ popt), BACKGROUND_CURVED_PV if eta > 0.0 else BACKGROUND_CURVED,
                          error if np.isfinite(error) else None, float(popt[0]), float(popt[1]), eta,
                          baseline=Baseline(centre, tuple(float(value) for value in popt[3:6])))


def _beside(x, y, s, low: float, high: float, centre: float, found: float) -> Optional[RingBackground]:
    """The background from I(q) beside the window over three window widths (``x``, ``y``, ``s``): the mean over the
    window of the parabola when it is kept, else of the straight line (see the module docstring), each with its error
    and as the baseline; with fewer than three points on a side, the mean of the points within half a window of it,
    without an error. ``None`` without such points."""
    half = 0.5 * (high - low)
    beside = np.isfinite(y) & (((x >= low - half) & (x < low)) | ((x > high) & (x <= high + half)))
    if not beside.any():
        return None
    flank = RingBackground(float(np.mean(y[beside])), BACKGROUND_FLANKS, None, found)
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(s) & (s > 0) & (np.abs(x - centre) <= 3.0 * half)
    outside = good & ((x < low) | (x > high))
    if min(np.count_nonzero(outside & (x < low)), np.count_nonzero(outside & (x > high))) < 3:
        return flank
    # (in units of half the window, so that the normal equations stay well conditioned for a narrow window)
    unit, values, weights = (x[outside] - centre) / half, y[outside], 1.0 / s[outside]
    inside = x[np.isfinite(x) & np.isfinite(y) & (x >= low) & (x <= high)]
    inside = (inside - centre) / half
    mean = np.array([1.0, float(np.mean(inside)), float(np.mean(inside**2))]) if inside.size \
        else np.array([1.0, 0.0, 1.0 / 3.0])
    points, fits = int(unit.size), []
    for power in (1, 2):
        design = np.vander(unit, power + 1, increasing=True) * weights[:, None]
        if np.linalg.matrix_rank(design) < power + 1:
            return flank if power == 1 else _flank_line(fits[0], centre, half, found, flank)
        inverse = np.linalg.pinv(design)
        coefficients = inverse @ (values * weights)
        chi2 = float(np.sum((design @ coefficients - values * weights) ** 2))
        covariance = inverse @ inverse.T * max(1.0, chi2 / max(1, points - power - 1))
        gradient = mean[: power + 1]
        fits.append((coefficients, chi2, covariance, float(gradient @ coefficients),
                     float(gradient @ covariance @ gradient)))
    line, parabola = fits
    curvature = float(parabola[2][2, 2])
    kept = (_aicc(parabola[1], 3, points) < _aicc(line[1], 2, points) and math.isfinite(curvature) and curvature > 0
            and math.sqrt(curvature) < abs(float(parabola[0][2])) / CURVED_STANDS and math.isfinite(parabola[4])
            and parabola[4] > 0 and (parabola[3] >= 0 or float(np.min(values)) < 0))
    if kept:
        return RingBackground(parabola[3], BACKGROUND_FLANKS_CURVED, math.sqrt(parabola[4]), found,
                              baseline=_baseline(parabola[0], centre, half))
    return _flank_line(line, centre, half, found, flank)


def _baseline(coefficients, centre: float, half: float) -> Baseline:
    """The polynomial fitted in units of ``half`` about ``centre`` as a ``Baseline`` in q − ``centre``."""
    return Baseline(centre, tuple(float(value) / half**power for power, value in enumerate(coefficients)))


def _flank_line(line, centre: float, half: float, found: float, flank: RingBackground) -> RingBackground:
    coefficients, _, _, value, variance = line
    if not (math.isfinite(value) and math.isfinite(variance) and variance > 0):
        return flank
    return RingBackground(value, BACKGROUND_FLANKS_LINE, math.sqrt(variance), found,
                          baseline=_baseline(coefficients, centre, half))


class _HaloFit(NamedTuple):
    chi2: float
    value: float
    error: float
    centre: float
    fwhm: float
    eta: float
    amplitude: float
    amplitude_error: float
    line: tuple = (0.0, 0.0)
    """c₀ and c₁ of the straight line, about the window centre."""


def _halo_fit(x, y, s, low: float, high: float, halo_q: float, halo_fwhm: float, eta=None) -> Optional[_HaloFit]:
    """A pseudo-Voigt (η free, or held at ``eta``) on ``A`` times the broad peak's Gaussian and a straight line; b is
    that baseline's mean over the window."""
    from scipy.optimize import curve_fit

    centre, width = 0.5 * (low + high), high - low
    step = float(np.median(np.diff(x)))
    if not 0.0 < step < width:
        return None
    inside = (x >= low) & (x <= high)
    halo = np.exp(-4.0 * math.log(2.0) * ((x - halo_q) / halo_fwhm) ** 2)

    def model(q, c, w, a, amplitude, c0, c1, *share):
        level = np.exp(-4.0 * math.log(2.0) * ((q - halo_q) / halo_fwhm) ** 2)
        line = a * shape(q, c, w, share[0] if eta is None else eta, PSEUDO_VOIGT)
        return line + amplitude * level + c0 + c1 * (q - centre)

    best = None
    for start in (max(0.3 * width, 2.0 * step), max(0.6 * width, 2.0 * step)):
        start_eta = 0.3 if eta is None else eta
        # (the linear parameters from least squares with the ring's shape held: a start the fit does not leave for the
        # halo's top)
        columns = np.vstack([shape(x, centre, start, start_eta, PSEUDO_VOIGT), halo, np.ones_like(x), x - centre]).T
        linear, *_ = np.linalg.lstsq(columns / s[:, None], y / s, rcond=None)
        p0 = [centre, start, max(float(linear[0]), 1e-12), max(float(linear[1]), 0.0), *map(float, linear[2:])]
        p0 += [start_eta] if eta is None else []
        # (the broad peak's amplitude is not negative: a trough is not a broad peak)
        lower = [low, 2.0 * step, 0.0, 0.0, -np.inf, -np.inf] + ([0.0] if eta is None else [])
        upper = [high, 2.0 * width, np.inf, np.inf, np.inf, np.inf] + ([1.0] if eta is None else [])
        try:
            popt, pcov = curve_fit(model, x, y, p0=p0, sigma=s, absolute_sigma=True, bounds=(lower, upper),
                                   maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        chi2 = float(np.sum(((y - model(x, *popt)) / s) ** 2))
        if not popt[2] > 0 or (best is not None and chi2 >= best[0]):  # (no ring: the usual baseline decides)
            continue
        inflate = max(1.0, chi2 / max(1, x.size - popt.size))
        gradient = np.zeros(popt.size)
        gradient[3:6] = float(np.mean(halo[inside])), 1.0, float(np.mean(x[inside] - centre))
        error = math.sqrt(max(0.0, float(gradient @ pcov @ gradient)) * inflate)
        best = (chi2, _HaloFit(chi2, float(gradient @ popt), error, float(popt[0]), float(popt[1]),
                               float(popt[6]) if eta is None else float(eta), float(popt[3]),
                               math.sqrt(max(0.0, float(pcov[3, 3])) * inflate), (float(popt[4]), float(popt[5]))))
    return None if best is None else best[1]


def _on_halo(x, y, s, low: float, high: float, halos) -> Optional[RingBackground]:
    """The background of a ring on a broad peak of I(q) (Physics and Methods 7.7, *A ring on a broad peak*): the
    broad peak's shape, fitted on the radial I(q) without the rings, times a free amplitude, plus a straight line,
    under a pseudo-Voigt; ``None`` when no broad peak of ``halos`` is near or the fit fails."""
    centre = 0.5 * (low + high)
    near = [halo for halo in halos if high - low <= HALO_NARROW * halo.fwhm
            and abs(centre - halo.q) <= HALO_REACH * halo.fwhm]
    if not near:
        return None
    halo = min(near, key=lambda item: abs(centre - item.q) / item.fwhm)
    half = 0.5 * (high - low)
    keep = ((x >= centre - 3.0 * half) & (x <= centre + 3.0 * half) & np.isfinite(y) & np.isfinite(s) & (s > 0)
            & np.isfinite(x))
    x, y, s = x[keep], y[keep], s[keep]
    if x.size < 12 or not ((x >= low) & (x <= high)).any():
        return None
    order = np.argsort(x)
    x, y, s = x[order], y[order], s[order]
    fit = _halo_fit(x, y, s, low, high, halo.q, halo.fwhm)
    if fit is None or not fit.amplitude > 1e-6 * float(np.max(np.abs(y))):  # (A at its bound 0: no broad peak there)
        return None
    if abs(centre - halo.q) > HALO_NEAR * halo.fwhm and not fit.amplitude >= HALO_STANDS * fit.amplitude_error > 0:
        return None
    probes = [_halo_fit(x, y, s, low, high, halo.q, halo.fwhm, eta=eta)
              for eta in {max(0.0, fit.eta - ETA_MOVE), min(1.0, fit.eta + ETA_MOVE)}]
    shift = max([abs(probe.value - fit.value) for probe in probes if probe is not None], default=0.0)

    def half_spread(first, second) -> float:
        values = [found.value for found in (_halo_fit(x, y, s, low, high, *first),
                                            _halo_fit(x, y, s, low, high, *second)) if found is not None]
        if len(values) == 2:
            return 0.5 * abs(values[0] - values[1])
        return abs(values[0] - fit.value) if values else 0.0

    moved_q = half_spread((halo.q + halo.q_err, halo.fwhm), (halo.q - halo.q_err, halo.fwhm))
    moved_w = half_spread((halo.q, halo.fwhm + halo.fwhm_err), (halo.q, max(halo.fwhm - halo.fwhm_err, 1e-6)))
    error = math.sqrt(fit.error**2 + shift**2 + moved_q**2 + moved_w**2)
    eta = fit.eta if fit.eta > ETA_FLOOR else 0.0
    return RingBackground(fit.value, BACKGROUND_HALO_PV if eta > 0.0 else BACKGROUND_HALO,
                          error if np.isfinite(error) else None, fit.centre, fit.fwhm, eta, halo,
                          Baseline(centre, fit.line, (fit.amplitude, halo.q, halo.fwhm)))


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


def local_background(x, y, sigma, low: float, high: float, halos=()) -> RingBackground:
    """The background of I(q) under the window ``low``–``high`` (see the module docstring). ``halos``: the broad peaks
    of the frame's radial I(q) fitted without the rings on them (``shared.amorphous_halo.find_halos``)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    s = np.ones_like(y) if sigma is None else np.asarray(sigma, dtype=float)
    low, high = sorted((float(low), float(high)))
    on_halo = _on_halo(x, y, s, low, high, halos) if halos else None
    if on_halo is not None:
        return on_halo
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
        slope = float(fit.background[1]) if np.isfinite(fit.background[1]) else 0.0
        return RingBackground(float(fit.background_center), BACKGROUND_PEAK_PV if eta > 0.0 else BACKGROUND_PEAK,
                              error if np.isfinite(error) else None, found,
                              float(fit.fwhm) if np.isfinite(fit.fwhm) else math.nan, eta,
                              baseline=Baseline(centre, (float(fit.background_center), slope)))
    beside = _beside(x, y, s, low, high, centre, found)
    return beside if beside is not None else RingBackground(0.0, BACKGROUND_NONE, None, found)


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
    "BACKGROUND_CURVED", "BACKGROUND_CURVED_PV", "BACKGROUND_FLANKS", "BACKGROUND_FLANKS_CURVED",
    "BACKGROUND_FLANKS_LINE", "BACKGROUND_HALO", "BACKGROUND_HALO_PV", "BACKGROUND_NONE", "BACKGROUND_PEAK",
    "BACKGROUND_PEAK_PV", "Baseline", "HALO_NEAR", "HALO_REACH", "RING_FITS", "RingBackground", "SECTOR_DEG",
    "SectorRadial", "balanced_radial", "local_background", "ring_excess", "sector_radial",
]

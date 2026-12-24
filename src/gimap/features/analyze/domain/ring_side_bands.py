"""The background under a ring as it changes around the ring (Physics and Methods 7.7).

The background b of ``ring_background`` is the level of I(q) under the ring averaged over χ. Fluorescence or another
flat background divided by the polarisation factor, scattering from the substrate near the sample horizon, or the
edge of a beam stop make that level change around the ring; a constant b then moves intensity between χ and biases
the measured f, the pole figure and rDoC. Here the level is measured beside the ring: two side bands in q, one below
and one above the ring, each split into four slices in q, in sectors of χ. In each sector the straight line
between the means of the two bands gives the level at the ring centre. All sectors are then shifted together so that
their mean equals b, which keeps the curvature of I(q) under the ring that the scalar fit found.

The levels are used only when they differ between sectors beyond their errors (χ² test) and by more than a small
share of b. A sector whose slice means do not lie on the shape the whole ring's bands share (a spot or an arc of
another reflection in a band) is left out, so the straight line between its neighbours stands for it; when a third of
the sectors are, the constant b is kept.

A background changes around the ring in both side bands together; another reflection beside the ring changes one
of them. The means of the lower and the upper band, sector by sector, must therefore lie on one straight line
U = a + c L; the sectors farthest from it are left out until they do, and when that takes more than a third of the
sectors the constant b is kept.

A ring with Lorentzian tails (a pseudo-Voigt line) still adds to the side bands, in proportion to its own intensity in
each sector: a strongly textured ring would make the bands look like a background that changes with χ. The line shape
of the whole ring (the pseudo-Voigt of the background fit, else one fitted over the bands) therefore gives each
sector's slices the tail that its own net ring intensity puts there, taken off before the straight line is drawn.
"""

from __future__ import annotations

import math

import numpy as np

from ....shared.ring_sectors import ChiBackground
from .binning import BinnedMean
from .peak_fit import PSEUDO_VOIGT, fit_peak, shape

SECTOR_DEG = 5.0
"""The width of the χ sectors in which the side bands are averaged (next to the sample horizon the background can fall
by half within 5°)."""
GAP_SIGMAS = 3.0
"""The side bands start this many standard deviations of the fitted ring beyond its centre (never inside the
window), so the ring's own tails add less than 1 % of its height to them."""
BAND_SHARE = 0.5
"""The width of each side band, as a share of the window width (at least ``BAND_STEPS`` radial steps)."""
BAND_STEPS = 4
SLICES = 4
"""Slices in q of each side band; the line through their means gives the level, its residuals show a feature."""
MIN_BAND_PIXELS = 20
"""Pixels a sector needs in each side band and in the window …"""
MIN_SLICE_PIXELS = 4
"""… and in each slice of a band; a sector with fewer is joined with its neighbour, up to ``MAX_JOINED_DEG``. Next to
the sample horizon a low-q ring has a few pixels per slice in 5°, and the background there changes within 5°."""
MAX_JOINED_DEG = 30.0
GATE_P = 1e-3
"""The sector levels are used when their χ² about their mean has a probability below this …"""
GATE_SHARE = 0.05
"""… and the largest sector differs from the mean by more than this share of it and ``GATE_SIGMAS`` times the median
error of a sector."""
GATE_SIGMAS = 3.0
FEATURE_P = 1e-3
FEATURE_SHARE = 0.05
"""A sector's slices hold a feature of their own when they leave the shared shape with this probability and by more
than this share of the sector's level."""
MAX_FEATURE_SHARE = 1.0 / 3.0
AGREE_SHARE = 0.02
"""The two side bands change together when the upper band's sector means lie within their errors, or within this
share of their value, of a straight line through the lower band's."""
MAX_TAIL_SHARE = 0.3
"""When the ring's tails add more than this share of its net intensity to the side bands, the constant b is kept."""
TAIL_ROUNDS = 4

SOURCE = "side bands beside the ring in {width:g}° sectors of χ, shifted to b"


def _band_edges(low, high, centre, fwhm, step=None):
    half = 0.5 * (high - low)
    q0 = centre if centre is not None and math.isfinite(centre) and low <= centre <= high else 0.5 * (low + high)
    # (The background fit holds the ring's FWHM below twice the window width; the pixels reach that far.)
    widest = 2.0 * (high - low)
    sigma = (min(fwhm, widest) / (2.0 * math.sqrt(2.0 * math.log(2.0))) if fwhm is not None and fwhm > 0
             else half / 1.766)
    gap = max(GAP_SIGMAS * sigma, q0 - low, high - q0)
    width = max(BAND_SHARE * (high - low), BAND_STEPS * step if step else 0.0)
    below = np.linspace(q0 - gap - width, q0 - gap, SLICES + 1)
    above = np.linspace(q0 + gap, q0 + gap + width, SLICES + 1)
    return q0, (below, above)


def band_range(low, high, step=None) -> tuple[float, float]:
    """The q range the side bands of this window can reach, for the widest ring the background fit allows."""
    low, high = sorted((float(low), float(high)))
    _, (below, above) = _band_edges(low, high, None, 2.0 * (high - low), step)
    return float(below[0] - 0.5 * (high - low)), float(above[-1] + 0.5 * (high - low))


def _slices(q, chi, signal, errors, ranges, sectors):
    """Per q range (rows) and sector: mean, error, pixels, mean q."""
    count = len(sectors) - 1
    means, sigmas, pixels, qs = (np.full((len(ranges), count), np.nan) for _ in range(4))
    for row, (start, stop) in enumerate(ranges):
        band = (q >= start) & (q < stop) & np.isfinite(signal) & (np.abs(chi) <= 90.0)
        if not band.any():
            continue
        index = np.clip(np.searchsorted(sectors, chi[band], side="right") - 1, 0, count - 1)
        n = np.bincount(index, minlength=count)
        total = np.bincount(index, weights=signal[band], minlength=count)
        squares = np.bincount(index, weights=signal[band] ** 2, minlength=count)
        q_total = np.bincount(index, weights=q[band], minlength=count)
        acc = BinnedMean(sectors)
        acc.add(chi[band], signal[band], errors=errors.subset(band))
        centres, _mean, model, _n = acc.result(counts=errors)
        found = np.clip(np.searchsorted(sectors, centres, side="right") - 1, 0, count - 1)
        model_sigma = np.full(count, np.nan)
        model_sigma[found] = model
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / n
            spread = np.sqrt(np.maximum(squares / n - mean ** 2, 0.0) * n / np.maximum(n - 1, 1))
            empirical = spread / np.sqrt(n)
        occupied = n > 0
        means[row, occupied] = mean[occupied]
        sigmas[row, occupied] = np.fmax(model_sigma, empirical)[occupied]
        pixels[row] = n
        qs[row, occupied] = (q_total / np.maximum(n, 1))[occupied]
    return means, sigmas, pixels, qs


def _join(pixels, sectors):
    """Groups of neighbouring sectors (index lists) with ``MIN_SLICE_PIXELS`` in every slice and ``MIN_BAND_PIXELS``
    in each side band and the window. ``pixels``: the slices of the lower band, those of the upper band, the window.
    Sectors left at the end (next to the horizon at χ = +90°) join the group before them, as those at χ = −90° join
    the group after them, while the two together span at most ``MAX_JOINED_DEG``."""
    groups, current = [], []
    width = float(sectors[1] - sectors[0])
    for index in range(pixels.shape[1]):
        current.append(index)
        counts = np.nan_to_num(pixels[:, current].sum(axis=1))
        bands = (counts[:SLICES].sum(), counts[SLICES:2 * SLICES].sum(), counts[2 * SLICES:].min())
        enough = counts.min() >= MIN_SLICE_PIXELS and min(bands) >= MIN_BAND_PIXELS
        if enough:
            groups.append(current)
            current = []
        elif len(current) * width >= MAX_JOINED_DEG:
            current = []
    if (current and groups and current[0] == groups[-1][-1] + 1 and np.nan_to_num(pixels[:, current]).sum() > 0
            and (current[-1] - groups[-1][0] + 1) * width <= MAX_JOINED_DEG):
        groups[-1] = groups[-1] + current
    return groups


def _combine(means, sigmas, pixels, qs, group):
    n = np.nan_to_num(pixels[:, group])
    total = n.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(means[:, group] * n, axis=1) / total
        sigma = np.sqrt(np.nansum((sigmas[:, group] * n) ** 2, axis=1)) / total
        q = np.nansum(qs[:, group] * n, axis=1) / total
    return mean, sigma, q, total


def _window_mean(means, pixels, group) -> float:
    n = np.nan_to_num(pixels[0, group])
    return float(np.nansum(means[0, group] * n) / n.sum()) if n.sum() else math.nan


def _line(q, mean, sigma, q0):
    """The weighted straight line through the slice means: its value at q0, its error and the residuals."""
    weight = 1.0 / sigma ** 2
    design = np.column_stack([np.ones_like(q), q - q0])
    normal = design.T @ (design * weight[:, None])
    try:
        cov = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        return math.nan, math.nan, np.full_like(q, np.nan)
    coef = cov @ (design.T @ (weight * mean))
    return float(coef[0]), float(math.sqrt(max(cov[0, 0], 0.0))), mean - design @ coef


def _tail_shape(q, signal, errors, low, high, ranges):
    """The ring's line shape in I(q) over the side bands, as the share of its window mean that each q receives:
    a function of q, or ``None`` when no pseudo-Voigt with its centre in the window fits."""
    start, stop = ranges[0][0], ranges[-1][1]
    bins = int(np.clip(round(4 * len(ranges) * (stop - start) / max(high - low, 1e-12)), 24, 400))
    radial = BinnedMean.linear(start, stop, bins)
    keep = (q >= start) & (q <= stop)
    radial.add(q[keep], signal[keep], errors=errors.subset(keep))
    x, y, sigma, _ = radial.result(counts=errors)
    fit = fit_peak(x, y, sigma, (start, stop), profile=PSEUDO_VOIGT)
    if not (fit.ok and low <= fit.center <= high and np.isfinite(fit.fwhm) and fit.fwhm > 0 and fit.area > 0):
        return None
    inside = np.linspace(low, high, 101)
    mean = float(np.mean(shape(inside, fit.center, fit.fwhm, fit.eta, PSEUDO_VOIGT)))
    if not mean > 0:
        return None
    return lambda at: shape(np.asarray(at, dtype=float), fit.center, fit.fwhm, fit.eta, PSEUDO_VOIGT) / mean


def _fitted_tail(low, high, centre, fwhm, eta):
    """The tail shape of ``_tail_shape`` from a line already fitted (``None`` when it is not within the window)."""
    if not (centre is not None and fwhm is not None and eta is not None and math.isfinite(centre)
            and math.isfinite(fwhm) and fwhm > 0 and math.isfinite(eta) and low <= centre <= high):
        return None
    mean = float(np.mean(shape(np.linspace(low, high, 101), centre, fwhm, eta, PSEUDO_VOIGT)))
    if not mean > 0:
        return None
    return lambda at: shape(np.asarray(at, dtype=float), centre, fwhm, eta, PSEUDO_VOIGT) / mean


def _level(mean, sigma, band_q, window, tail, q0):
    """The background at q0 of one sector, with its error, the slice residuals and the slice means, after the ring's
    own tail is taken from each slice: tail(q) times the sector's net window mean, which itself needs the background
    (a few rounds)."""
    net, corrected = 0.0, mean
    for _ in range(TAIL_ROUNDS if tail is not None else 1):
        corrected = mean if tail is None else mean - tail(band_q) * net
        level, error, residual = _line(band_q, corrected, sigma, q0)
        net = max(0.0, window - level)  # a sector without a ring has no tail to take
    if tail is not None and net > 0:
        # The level solves L = L(mean) − t̄ (window − L): its error is that of the line over 1 − t̄.
        error /= max(1.0 - float(np.mean(tail(band_q))), 0.5)
    return level, error, residual, corrected


def _band_means(corrected, sigma):
    """The weighted means of the lower and the upper side band's slices, with their errors."""
    weight = 1.0 / sigma ** 2
    out = []
    for part in (slice(0, SLICES), slice(SLICES, 2 * SLICES)):
        total = float(np.sum(weight[part]))
        out.append((float(np.sum(weight[part] * corrected[part]) / total), 1.0 / math.sqrt(total)))
    return out


BAND_SLOPES = (1.0 / 3.0, 3.0)
"""The ratios of the upper band's change around the ring to the lower band's that count as one background: the
two bands lie less than a few window widths apart in q."""
BAND_P = 0.01
"""Each side band alone must change around the ring with a χ² probability below this when the levels are used."""


def _band_line(lower, lower_sigma, upper, upper_sigma, keep):
    """The straight line U = a + c L, c within ``BAND_SLOPES``, through the kept sectors, with the errors of both bands (the χ² of
    errors in both variables, minimised over c with a its weighted mean): residuals and their variances."""
    from scipy.optimize import minimize_scalar

    def fit(slope):
        variance = upper_sigma ** 2 + slope ** 2 * lower_sigma ** 2
        weight = keep / variance
        offset = float(np.sum(weight * (upper - slope * lower)) / np.sum(weight))
        residual = upper - offset - slope * lower
        return float(np.sum(weight * residual ** 2)), residual, variance

    best = minimize_scalar(lambda slope: fit(slope)[0], bounds=BAND_SLOPES, method="bounded")
    slope = min((*BAND_SLOPES, float(best.x)), key=lambda value: fit(value)[0])
    return fit(slope)


def _spread(values, sigma) -> float:
    """The χ² probability that ``values`` scatter about their weighted mean only by their errors."""
    from scipy.stats import chi2 as chi2_distribution

    weight = 1.0 / sigma ** 2
    mean = float(np.sum(weight * values) / np.sum(weight))
    return float(chi2_distribution.sf(float(np.sum(weight * (values - mean) ** 2)), values.size - 1))


def _bands_disagree(lower, lower_sigma, upper, upper_sigma, limit):
    """The sectors to leave out so that the upper band's means lie on a straight line through the lower band's,
    U = a + c L with c within ``BAND_SLOPES``, within their errors or within ``AGREE_SHARE`` of U; ``None`` when that takes more than
    ``limit`` sectors or leaves fewer than three."""
    from scipy.stats import chi2 as chi2_distribution

    keep = np.ones(lower.size, dtype=bool)
    while keep.sum() >= 3:
        chi2, residual, variance = _band_line(lower, lower_sigma, upper, upper_sigma, keep)
        score = np.where(keep, np.abs(residual) / np.sqrt(variance), 0.0)
        worst = int(np.argmax(score))
        if (chi2_distribution.sf(chi2, int(keep.sum()) - 2) >= FEATURE_P
                or abs(residual[worst]) <= AGREE_SHARE * abs(upper[worst])):
            return np.flatnonzero(~keep)
        keep[worst] = False
        if (~keep).sum() > limit:
            return None
    return None


def chi_background(q, chi, signal, errors, low: float, high: float, *, background: float, centre=None,
                   fwhm=None, ring_chi=None, step=None, eta=None, anchor_chi=None,
                   anchor_weights=None) -> ChiBackground:
    """Sector levels of the background under the ring ``low``–``high`` from the pixels beside it (module docstring).

    ``q``, ``chi`` (signed, degrees) and ``signal`` are the pixels of the frame in the same intensity units as b, with
    their ``errors``; ``centre``, ``fwhm`` and ``eta`` are those of the ring's pseudo-Voigt in I(q) when it was
    fitted (without ``eta`` the tails come from a fit over the side bands). The levels are shifted so that their mean
    with ``anchor_weights`` at ``anchor_chi`` (the χ sectors whose weighted I(q) gave b, ``ring_background``) is b;
    without them, their mean over ``ring_chi`` (the χ of the ring's pixels; else the side bands' pixels).
    ``step``: the radial step of the frame (Å⁻¹), the side bands' least width over ``BAND_STEPS``."""
    from scipy.stats import chi2 as chi2_distribution

    q, chi, signal = (np.asarray(value, dtype=float) for value in (q, chi, signal))
    low, high = sorted((float(low), float(high)))
    q0, (below, above) = _band_edges(low, high, centre, fwhm, step)
    ranges = list(zip(below[:-1], below[1:])) + list(zip(above[:-1], above[1:]))
    sectors = np.arange(-90.0, 90.0 + 0.5 * SECTOR_DEG, SECTOR_DEG)
    means, sigmas, pixels, qs = _slices(q, chi, signal, errors, ranges, sectors)
    window_means, _, window_pixels, _ = _slices(q, chi, signal, errors, [(low, high)], sectors)
    groups = _join(np.vstack([pixels, window_pixels]), sectors)
    if len(groups) < 3:
        return ChiBackground(False, note="fewer than three χ sectors have enough pixels beside the ring")
    tail = _fitted_tail(low, high, centre, fwhm, eta)
    if tail is None:
        tail = _tail_shape(q, signal, errors, low, high, ranges)
    whole = [i for g in groups for i in g]
    whole_mean, whole_sigma, whole_q, _ = _combine(means, sigmas, pixels, qs, whole)
    whole_window = _window_mean(window_means, window_pixels, whole)
    whole_level, _, whole_residual, _ = _level(whole_mean, whole_sigma, whole_q, whole_window, tail, q0)
    if not (math.isfinite(whole_level) and whole_level != 0.0):
        return ChiBackground(False, note="the side bands give no background level")
    if tail is not None:
        share = float(np.mean(tail(whole_q)))
        if share > MAX_TAIL_SHARE:
            return ChiBackground(False, test={"tail_share": share},
                                 note="the ring's own tails reach the side bands")
    levels, errors_s, features, bands = [], [], [], []
    for group in groups:
        mean, sigma, band_q, _ = _combine(means, sigmas, pixels, qs, group)
        window = _window_mean(window_means, window_pixels, group)
        level, error, residual, corrected = _level(mean, sigma, band_q, window, tail, q0)
        bands.append([value for pair in _band_means(corrected, sigma) for value in pair])
        # The shape every sector shares (the curvature of I(q) beside the ring), scaled to this sector's level
        ratio = float(np.clip(level / whole_level, 0.1, 10.0)) if level > 0 and whole_level > 0 else 1.0
        shaped = residual - ratio * whole_residual
        chi2 = float(np.sum((shaped / sigma) ** 2))
        largest = float(np.max(np.abs(shaped)))
        features.append(chi2_distribution.sf(chi2, shaped.size - 2) < FEATURE_P
                        and largest > FEATURE_SHARE * abs(level))
        levels.append(level)
        errors_s.append(error)
    levels, errors_s, features = np.array(levels), np.array(errors_s), np.array(features)
    edges_deg = [(float(sectors[g[0]]), float(sectors[g[-1] + 1])) for g in groups]
    replaced = [edges_deg[i] for i in np.flatnonzero(features)]
    if features.sum() > MAX_FEATURE_SHARE * features.size:
        where = ", ".join(f"{a:g}…{b:g}°" for a, b in replaced)
        return ChiBackground(False, test={"features": [list(item) for item in replaced]},
                             note=f"the side bands hold features of their own in χ {where}")
    clean = ~features & np.isfinite(levels) & np.isfinite(errors_s) & (errors_s > 0)
    if clean.sum() < 3:
        return ChiBackground(False, note="fewer than three χ sectors give a clean background level")
    # Both side bands change together around the ring; another reflection beside it changes one of them.
    bands = np.asarray(bands)
    candidate = bands[clean]
    apart = _bands_disagree(candidate[:, 0], candidate[:, 1], candidate[:, 2], candidate[:, 3],
                            int(MAX_FEATURE_SHARE * features.size) - int(features.sum()))
    candidates = [edges for edges, kept in zip(edges_deg, clean) if kept]
    if apart is None:
        return ChiBackground(False, test={"features": [list(item) for item in replaced]},
                             note="the two side bands change differently around the ring: another reflection lies "
                                  "beside it")
    replaced += [candidates[i] for i in apart]
    clean[np.flatnonzero(clean)[apart]] = False
    if clean.sum() < 3:
        return ChiBackground(False, note="fewer than three χ sectors give a clean background level")
    # Sectors with a feature are left out: the straight line between their clean neighbours stands for them, and
    # only the clean sectors' errors move it.
    levels, errors_s = levels[clean], errors_s[clean]
    edges_deg = [edges for edges, kept in zip(edges_deg, clean) if kept]
    replaced.sort()
    weight = 1.0 / errors_s ** 2
    mean = float(np.sum(weight * levels) / np.sum(weight))
    chi2 = float(np.sum(((levels - mean) / errors_s) ** 2))
    dof = int(levels.size - 1)
    p = float(chi2_distribution.sf(chi2, dof))
    largest = float(np.max(np.abs(levels - mean)))
    threshold = max(GATE_SHARE * abs(mean), GATE_SIGMAS * float(np.median(errors_s)))
    test = {"chi2": chi2, "dof": dof, "p": p, "largest_deviation": largest, "threshold": threshold,
            "features": [list(item) for item in replaced],
            "tail_share": None if tail is None else float(np.mean(tail(whole_q)))}
    if not (p < GATE_P and largest > threshold):
        return ChiBackground(False, test=test, note="the background beside the ring does not change with χ "
                                                     "beyond its errors")
    # A background changes both side bands; another reflection may change only one.
    each = [_spread(*bands[clean][:, 2 * side: 2 * side + 2].T) for side in (0, 1)]
    test["band_p"] = each
    if max(each) >= BAND_P:
        return ChiBackground(False, test=test, note="only one side band changes around the ring: another "
                                                     "reflection lies beside it")
    # Shift the sectors together so that their mean, as b averages χ, is b (the curvature the scalar fit found).
    # The anchor is each sector's share of that mean: one standard error of a sector moves b(χ) by σ_s (w_s − w̄_s).
    found = ChiBackground(True, tuple(edges_deg), tuple(float(v) for v in levels), tuple(float(v) for v in errors_s))
    weights = np.asarray(anchor_weights if anchor_weights is not None else (), dtype=float)
    if weights.size and weights.size == np.size(anchor_chi) and weights.sum() > 0:
        anchor = found.weights(np.asarray(anchor_chi, dtype=float)) @ (weights / weights.sum())
    elif ring_chi is not None and np.size(ring_chi):
        anchor = found.weights(np.asarray(ring_chi, dtype=float)).mean(axis=1)
    else:
        anchor = np.full(levels.size, 1.0 / levels.size)
    shift = float(background) - float(anchor @ levels)
    test["shift"] = shift
    return ChiBackground(True, found.sectors, tuple(float(v) for v in levels + shift), found.sigma, test,
                         SOURCE.format(width=SECTOR_DEG), tuple(float(v) for v in anchor))


__all__ = ["BAND_SHARE", "GAP_SIGMAS", "SECTOR_DEG", "band_range", "chi_background"]

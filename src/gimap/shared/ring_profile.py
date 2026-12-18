"""Inverse-variance folding of a fibre ring's mean pixel intensity onto its polar angle."""

import numpy as np

SHADOW_FRACTION = 0.2
ATTENUATED_FRACTION = 0.25
"""A folded bin whose net density is above this fraction of the ring's median is not dimmed by the horizon."""
HORIZON_FRACTION = 0.05
MONTE_CARLO_SAMPLES = 200


def measured_hermans(chi_deg, counts, sigma=None, seed=0, modes=None):
    """Return (f, statistical σ, mean cos²χ) for measured, signed counts per polar-angle bin.

    Both counts and their errors include sin χ. Trials with nonpositive total have no ratio. ``modes`` (rows × bins)
    are errors shared by several bins (the sector levels of a background that changes around the ring): each row is
    drawn once per trial and moves all its bins together.
    """
    total = np.sum(counts)
    if not total > 0.:
        return None, None, None
    projection = np.cos(np.radians(chi_deg)) ** 2
    cos2 = float(np.sum(counts * projection) / total)
    stat = None
    if sigma is not None:
        rng = np.random.default_rng(seed)
        trials = rng.normal(counts, sigma, size=(MONTE_CARLO_SAMPLES, len(counts)))
        if modes is not None and np.size(modes):
            shared = np.asarray(modes, dtype=float).reshape(-1, len(counts))
            trials = trials + rng.normal(size=(MONTE_CARLO_SAMPLES, shared.shape[0])) @ shared
        totals = trials.sum(axis=1)
        keep = totals > 0.
        if keep.sum() > 10:
            moments = (trials[keep] * projection).sum(axis=1) / totals[keep]
            stat = float(np.std(1.5 * moments - 0.5))
    return 1.5 * cos2 - 0.5, stat, cos2


def _weak_horizon_range(mean, measured, shadow, horizon_chi_deg, fraction, dimmed=None):
    """Edges of the contiguous weak run touching the geometrical exit cut, in folded 1° bins.

    ``dimmed``: the intensity less the ring-averaged background, which judges a bin whose own net density is at most
    ``ATTENUATED_FRACTION`` of the median (a background measured in sectors falls with the ring at the horizon)."""
    usable = measured & ~shadow
    if horizon_chi_deg is None or fraction <= 0 or not usable.any():
        return None
    median = np.median(mean[usable])
    if median <= 0:
        return None
    if dimmed is not None:
        with np.errstate(invalid="ignore"):
            mean = np.where(mean > ATTENUATED_FRACTION * median, mean, dimmed)
    # The last partly accessible bin can be empty on a pixel grid. A detector
    # edge farther from the cut and gaps inside the ring cannot seed the rule.
    last = int(np.flatnonzero(measured)[-1])
    if last + 1 < np.floor(horizon_chi_deg):
        return None
    first = last + 1
    while first and measured[first - 1] and mean[first - 1] <= fraction * median:
        first -= 1
    if first > last or not usable[first:last + 1].any():
        return None
    return first, last + 1


def _folding(chi_deg, intensity, sigma):
    chi = np.asarray(chi_deg, dtype=float)
    value = np.asarray(intensity, dtype=float)
    error = np.asarray(sigma, dtype=float)
    valid = np.isfinite(chi) & (abs(chi) <= 90) & np.isfinite(value) & np.isfinite(error) & (error > 0)
    index = np.clip(np.floor(abs(chi[valid])).astype(int), 0, 89)
    weights = 1.0 / error[valid] ** 2
    return value, valid, index, weights, np.bincount(index, weights=weights, minlength=90)


def fold_levels(chi_deg, intensity, sigma, levels):
    """``levels`` given at each χ of a ring profile (one row, or rows × points) folded as ``fold_ring`` folds the
    intensity, with the same weights: (rows ×) 90 |χ| bins, NaN where no point is measured."""
    _value, valid, index, weights, total = _folding(chi_deg, intensity, sigma)
    rows = np.atleast_2d(np.asarray(levels, dtype=float))
    measured = total > 0
    out = np.full((rows.shape[0], 90), np.nan)
    for row, level in enumerate(rows):
        folded = np.bincount(index, weights=weights * level[valid], minlength=90)
        out[row] = np.divide(folded, total, out=np.full(90, np.nan), where=measured)
    return out if np.ndim(levels) > 1 else out[0]


def fold_ring(chi_deg, intensity, sigma, background, *, horizon_chi_deg=None, horizon_fraction=HORIZON_FRACTION,
              level=None):
    """Fold the net density, retaining its uncertainty, measured and shadow masks, and weak horizon range.

    ``background`` is b, or b at each χ of the profile (an array like ``intensity``). The shadow test compares the
    intensity of each |χ| bin with b averaged over the ring, ``level`` (else the mean of the folded b): next to the
    sample horizon the background falls together with the ring, and a bin far below the ring's average background
    stays unmeasured whatever is subtracted there. A bin of the weak-horizon run that is itself dim is judged on the
    same footing, its intensity less ``level``."""
    value, valid, index, weights, total = _folding(chi_deg, intensity, sigma)
    varying = np.ndim(background) > 0
    subtracted = np.asarray(background, dtype=float)[valid] if varying else background
    counts = np.bincount(index, weights=weights * (value[valid] - subtracted), minlength=90)
    measured = total > 0
    mean = np.divide(counts, total, out=np.full(90, np.nan), where=measured)
    spread = np.divide(1., np.sqrt(total), out=np.full(90, np.nan), where=measured)
    if varying:
        local = fold_levels(chi_deg, intensity, sigma, background)
        if level is None:
            level = float(np.nanmean(local[measured])) if measured.any() else 0.0
        with np.errstate(invalid="ignore"):
            core = (level > 0) & measured & (mean + local < SHADOW_FRACTION * level)
        dimmed = mean + local - level
    else:
        core = (background > 0) & measured & (mean + background < SHADOW_FRACTION * background)
        dimmed = None
    shadow = measured & (np.convolve(core.astype(int), [1, 1, 1], mode="same") > 0)
    horizon = _weak_horizon_range(mean, measured, shadow, horizon_chi_deg, horizon_fraction, dimmed)
    measured &= ~shadow
    if horizon is not None:
        measured[slice(*horizon)] = False
    return np.arange(90) + 0.5, mean, spread, measured, shadow, horizon

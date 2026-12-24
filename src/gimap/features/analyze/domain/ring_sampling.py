"""How the pixels of each 1° χ bin sample a ring across its q window (Physics and Methods 7.7).

A ring a few pixels wide in q is caught by a few tens of pixels per 1° bin near the beam, and where those pixels
fall across its radial profile changes from bin to bin: one bin's pixels lie mostly at the ring's top, the next
one's mostly on its flanks. The bin means then scatter about the orientation distribution by several per cent, more
than the counting error of a strong ring, and a model that describes the ring fails its χ² test. The net intensity
of each bin is divided by the mean, over its pixels, of the ring's radial shape (the pseudo-Voigt fitted to I(q)
under the window, ``ring_background``) relative to the mean of that shape over the window. Bins whose pixels lie on
the ring's tails (that mean below 1/``MOST`` of the window's) are left unmeasured: their mean depends on how well the
fitted line follows the ring's tails. A bin of one or two pixels is corrected like any other: its error, scaled by
the same factor, is large. The correction assumes the ring's centre and radial shape are the same at every χ.
Without a line fitted to I(q) the profile stays as it is.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .peak_fit import PSEUDO_VOIGT, shape as line_shape

MOST = 4.0
"""The largest factor a bin's net intensity is multiplied by; a bin that needs more is unmeasured. Over a window of
±0.75 FWHM a bin whose pixels sample the ring evenly needs 1, one whose pixels all lie at its top 0.65, one whose
pixels all lie at the window's edges 3.1: such bins lie where a detector edge or gap cuts the ring's top, and are
kept (a cut at 2 dropped them and left their partly cut neighbours to the fit: the public P08 frame fits worse). A
window much wider than the ring can need more."""


def radial_sampling(q, chi, centre: float, fwhm: float, low: float, high: float, azimuth,
                    step: float = 1.0, eta: float = 0.0) -> Optional[np.ndarray]:
    """The factor of each bin whose centre is in ``azimuth`` (bins of ``step`` degrees from −90°, as the azimuthal
    reduction makes them): the window's mean of the pseudo-Voigt of ``centre``, ``fwhm`` and ``eta`` (0: a Gaussian)
    over the mean of it at the bin's pixels (``q``, ``chi``; those outside [``low``, ``high``] are not counted); NaN
    for a bin that would need more than ``MOST``. ``None`` without a fitted line."""
    if not (math.isfinite(centre) and math.isfinite(fwhm) and fwhm > 0.0 and high > low):
        return None
    q, chi = np.asarray(q, dtype=float), np.asarray(chi, dtype=float)

    mixing = float(np.clip(eta, 0.0, 1.0)) if math.isfinite(eta) else 0.0

    def shape(x):
        return line_shape(np.asarray(x, dtype=float), centre, fwhm, mixing, PSEUDO_VOIGT)

    window = float(np.mean(shape(np.linspace(low, high, 401))))
    edges = np.linspace(-90.0, 90.0, int(round(180.0 / step)) + 1)
    size = edges.size - 1
    index = np.searchsorted(edges, chi, side="right") - 1
    index[chi == edges[-1]] = size - 1
    keep = np.isfinite(q) & (q >= low) & (q <= high) & (index >= 0) & (index < size)
    counts = np.bincount(index[keep], minlength=size)
    sums = np.bincount(index[keep], weights=shape(q[keep]), minlength=size)
    bins = np.clip(np.floor((np.asarray(azimuth, dtype=float) + 90.0) / step).astype(int), 0, size - 1)
    mean = np.divide(sums[bins], counts[bins], out=np.zeros(bins.size), where=counts[bins] > 0)
    return np.where(MOST * mean >= window, window / np.maximum(mean, 1e-300), np.nan)


def resampled(means, sigma, levels, factor):
    """``means`` and ``sigma`` of a ring profile with the net intensity (``means`` less ``levels``, b or b at each
    point) multiplied by ``factor``; unchanged without one."""
    if factor is None:
        return means, sigma
    means, sigma = np.asarray(means, dtype=float), np.asarray(sigma, dtype=float)
    return levels + (means - levels) * factor, sigma * factor


def sampling_record(factor) -> Optional[dict]:
    """The range of the factors applied and the number of bins left unmeasured, for the curve's region."""
    if factor is None:
        return None
    finite = np.asarray(factor, dtype=float)[np.isfinite(factor)]
    return {"factor_range": [float(finite.min()), float(finite.max())] if finite.size else None,
            "unmeasured_bins": int(np.sum(~np.isfinite(factor)))}

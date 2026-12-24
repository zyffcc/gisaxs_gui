"""The starting peaks and the default window of Curves ▸ Fit Peaks in Window…: the significant maxima in a window
of one I(q) curve (``find_seeds``, ``seed_search``) and the window drawn about the strongest (``default_window``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .peak_window import HALO_MIN_FWHM, WindowCurve


SEED_SIGNIFICANCE = 5.0
"""A starting peak stands at least this many σ above the envelope of the curve."""
SEED_SHARE = 0.01
"""… and at least this share of the most prominent peak of the window (the rest: click to add). The weak higher
reflections of an ordered film (the √3 of cylinders, the fifth order of silver behenate) are 1–2 % of its first."""


def default_window(curve: WindowCurve) -> Optional[tuple[float, float]]:
    """The window a curve opens with: all of it; on a cut along qy, qy > 0 from the first minimum beyond the central
    peak, whose specular reflection and beam tail are no peaks of the window (None: no points)."""
    from scipy.ndimage import gaussian_filter1d

    good = np.isfinite(curve.q) & np.isfinite(curve.intensity) & ((curve.q > 0) if curve.lateral else True)
    order = np.argsort(curve.q[good])
    q, y = curve.q[good][order], curve.intensity[good][order]
    if not q.size:
        return None
    if not curve.lateral or q.size < 7:
        return float(q[0]), float(q[-1])
    smooth = gaussian_filter1d(y, max(2.0, q.size / 60.0))
    rising = np.flatnonzero(np.diff(smooth) > 0)
    start = int(rising[0]) if rising.size and rising[0] < q.size - 7 else 0
    return float(q[start]), float(q[-1])


SEED_SEPARATION = 0.5
"""A maximum closer than this × the FWHM of a more prominent one (and at least ``SEED_MIN_BINS``) is its flank, not a
peak of its own; half the FWHM, as for peaks that are not resolved, keeps real doublets."""
SEED_MIN_BINS = 3


BROAD_HUMP = HALO_MIN_FWHM / 2.0
"""Å⁻¹: a maximum whose FWHM above the envelope is this wide (half the narrowest halo) is the top of a halo, not a
peak: ``find_seeds`` starts no peak on it when the fit has a halo, and ``seed_search`` reports it otherwise."""


@dataclass(frozen=True)
class SeedSearch:
    """What Find Peaks found in a window: the starting peaks (Å⁻¹) and the maxima as broad as a halo
    (``BROAD_HUMP``; left out of ``seeds`` when the fit has a halo)."""

    seeds: tuple[float, ...] = ()
    broad: tuple[float, ...] = ()


def _envelope_size(y: np.ndarray, points: int) -> int:
    """Points of the grey opening under the curve: a twelfth of the window, and at least three FWHM of its most
    prominent peak (measured above a coarse envelope), so that a peak a narrow window holds few FWHM of is not
    followed by the envelope and lost; at most a quarter of the window, so that a halo filling it stays background."""
    from scipy.ndimage import grey_opening
    from scipy.signal import find_peaks as local_maxima, peak_widths

    least, most = max(7, points // 12), max(7, points // 4)
    coarse = y - grey_opening(y, size=most)
    found, properties = local_maxima(coarse, prominence=0.0)
    if not found.size:
        return least
    top = found[int(np.argmax(properties["prominences"]))]
    width = float(peak_widths(coarse, [top], rel_height=0.5)[0][0])
    return int(min(most, max(least, round(3.0 * width))))


def find_seeds(curve: WindowCurve, window: tuple[float, float], *, max_peaks: int = 8,
               halo: bool = False) -> tuple[float, ...]:
    """The starting peaks of ``seed_search``."""
    return seed_search(curve, window, max_peaks=max_peaks, halo=halo).seeds


BROAD_TOP_ENDS = 3
"""Points averaged at each end of the window for the line ``_broad_top`` measures a maximum against."""


def _broad_top(x: np.ndarray, y: np.ndarray, noise: float) -> Optional[float]:
    """The highest point of the curve (smoothed over two points) above the straight line through the means of its
    ``BROAD_TOP_ENDS`` first and last points, when it stands ``SEED_SIGNIFICANCE`` × ``noise`` above that line, away
    from the ends, and is a maximum: the smoothed curve rises to it and falls after it by as much (a falling curve
    that bends, as a Guinier roll-off does, lies above that line too and has no peak); ``None`` otherwise."""
    from scipy.ndimage import gaussian_filter1d

    if x.size < 4 * BROAD_TOP_ENDS or not x[-1] > x[0]:
        return None
    smooth = gaussian_filter1d(y, 2.0)
    left, right = float(smooth[:BROAD_TOP_ENDS].mean()), float(smooth[-BROAD_TOP_ENDS:].mean())
    above = smooth - (left + (right - left) * (x - x[0]) / (x[-1] - x[0]))
    index = int(np.argmax(above))
    inside = 2 * BROAD_TOP_ENDS <= index < x.size - 2 * BROAD_TOP_ENDS
    if not inside or above[index] < SEED_SIGNIFICANCE * noise:
        return None
    rise, fall = smooth[index] - smooth[:index + 1].min(), smooth[index] - smooth[index:].min()
    return float(x[index]) if min(rise, fall) >= SEED_SIGNIFICANCE * noise else None


def seed_search(curve: WindowCurve, window: tuple[float, float], *, max_peaks: int = 8,
                halo: bool = False) -> SeedSearch:
    """Starting peaks in ``window``: the local maxima of the curve above its lower envelope (a grey opening over a
    twelfth of the window's points or three FWHM of its most prominent peak, ``_envelope_size``, smoothed) by
    ``SEED_SIGNIFICANCE`` σ and by ``SEED_SHARE`` of the most prominent and not on the flank of a more prominent one
    (``SEED_SEPARATION``), the ``max_peaks`` most prominent of them, by q. The envelope follows a broad halo, so
    peaks on it are found as well as peaks on a flat background; the top of a tall halo, which an envelope narrower
    than the halo cuts off, stands above it as a maximum ``BROAD_HUMP`` wide or more: with ``halo`` (the fit has
    one) it gets no peak. Without a halo, and nothing found, a maximum of the curve itself above the line through the
    window's ends (``_broad_top``) is the starting peak: a peak wider than the envelope, which follows it (the
    correlation peak of particles on an in-plane cut often fills the window it is fitted in)."""
    from scipy.ndimage import gaussian_filter1d, grey_opening
    from scipy.signal import find_peaks as local_maxima, peak_widths

    low, high = sorted(float(value) for value in window)
    good = np.isfinite(curve.q) & np.isfinite(curve.intensity) & (curve.q >= low) & (curve.q <= high)
    order = np.argsort(curve.q[good])
    x, y = curve.q[good][order], curve.intensity[good][order]
    if x.size < 7:
        return SeedSearch()
    sigma = None if curve.sigma is None else np.asarray(curve.sigma, dtype=float)[good][order]
    size = _envelope_size(y, x.size)
    net = y - gaussian_filter1d(grey_opening(y, size=size), size / 3.0)
    if sigma is not None and np.isfinite(sigma).any() and np.nanmedian(sigma) > 0:
        noise = float(np.nanmedian(sigma))
    else:
        noise = float(1.4826 * np.median(np.abs(np.diff(net)))) / math.sqrt(2.0) or 1.0
    found, properties = local_maxima(net, prominence=SEED_SIGNIFICANCE * noise, height=SEED_SIGNIFICANCE * noise)
    if not found.size:
        top = None if halo else _broad_top(x, y, noise)
        if top is None:
            return SeedSearch()
        return SeedSearch((top,), () if curve.lateral or curve.box is not None else (top,))
    prominence = properties["prominences"]
    widths = peak_widths(net, found, rel_height=0.5)[0]  # in points
    step = float(np.median(np.diff(x))) if x.size > 1 else 0.0
    wide = widths * step >= BROAD_HUMP
    broad = tuple(sorted(float(x[index]) for index in found[wide]))
    # (with a halo in the fit, the top of the halo gets no peak, and neither do the wiggles on its flanks)
    tops = [(int(index), float(width)) for index, width in zip(found[wide], widths[wide])] if halo else []
    if halo:
        found, prominence, widths = found[~wide], prominence[~wide], widths[~wide]
    if not found.size:
        return SeedSearch((), broad)
    keep = prominence >= SEED_SHARE * prominence.max()
    found, prominence, widths = found[keep], prominence[keep], widths[keep]
    best: list[tuple[int, float]] = []
    for order in np.argsort(prominence)[::-1]:  # the most prominent first; a flank of a kept one is left out
        index, width = int(found[order]), float(widths[order])
        if all(abs(index - other) > max(SEED_MIN_BINS, SEED_SEPARATION * other_width)
               for other, other_width in (*tops, *best)):
            best.append((index, width))
        if len(best) == max_peaks:
            break
    return SeedSearch(tuple(sorted(float(x[index]) for index, _width in best)), broad)


__all__ = [
    "BROAD_HUMP", "BROAD_TOP_ENDS", "SEED_MIN_BINS", "SEED_SEPARATION", "SEED_SHARE", "SEED_SIGNIFICANCE", "SeedSearch",
    "default_window", "find_seeds", "seed_search",
]

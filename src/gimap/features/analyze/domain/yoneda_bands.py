"""A second Yoneda band in the side-band profile of ``locate_yoneda`` (Physics and Methods 6.7, 8.1).

A film on a substrate can show two Yoneda bands, at the critical angle of the film and at that of the substrate.
αc grows with the electron density (αc = λ √(r_e ρ_e / π)): the lower band belongs to the layer of lower electron
density, which is the film for a polymer or hybrid film on silicon and the substrate for a dense film (a perovskite, a
metal) on glass. Structures inside a film scatter most at the film's band. The brightest band stays the automatic cut;
a second one is reported only when it is clear and the only one:

- a local maximum of the profile at least ``MIN_SEPARATION_ROWS`` rows from the brightest, whose prominence is six
  standard errors of the profile and ``MIN_DIP`` of its rise above the profile's floor (a dip between the bands);
- above the horizon (αf > ``MIN_EXIT_DEG``), off the specular reflection (``SPECULAR_GAP_DEG``, at least three rows),
  and at an exit angle a critical angle can have at this wavelength (``CRITICAL_DEG_PER_A`` · λ, the densest metals,
  plus ``CRITICAL_MARGIN_DEG`` for an αi a little off);
- with measured rows on both sides (a detector gap is bridged linearly, so its edge is no maximum), and in both
  halves of the side bands, left and right of the specular rod;
- the only such maximum anywhere in the search (whatever its exit angle; maxima closer than the separation are one
  flat top, since a median of counts steps by whole counts): thickness fringes and the oscillations of a form factor
  give several, and then none is reported.

Nothing is reported without αi, or when the brightest band itself lies outside the range a critical angle can have.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

MIN_SEPARATION_ROWS = 4
MIN_DIP = 0.15
"""Smallest prominence of the second band, as a share of its rise above the floor of the profile."""
MIN_EXIT_DEG = 0.02
SPECULAR_GAP_DEG = 0.03
CRITICAL_DEG_PER_A = 0.42
"""The largest critical angle per Å of wavelength (Au, Pt, Os: about 0.37–0.40°·λ/Å)."""
CRITICAL_MARGIN_DEG = 0.05


def row_level(window: np.ndarray) -> np.ndarray:
    """The level of each row of a window (NaN for a row without a finite value): its median, and for whole counts the
    median of grouped data, m − ½ + (n/2 − below)/equal (n values, ``below`` of them under the median m, ``equal`` at
    it). The second is not held to whole numbers: in frames of one or two counts per pixel a plain median takes the
    same value on many rows, and the brightest of them is the first, not the middle of the band. Both ignore up to
    half of the pixels of a row as outliers (hot pixels along a module edge, the edge of a beam stop)."""
    values = np.asarray(window, dtype=float)
    finite = np.isfinite(values)
    level = np.full(values.shape[0], np.nan)
    has = finite.any(axis=1)
    if not has.any():
        return level
    part, seen = values[has], finite[has]
    part = np.where(seen, part, np.nan)
    median = np.nanmedian(part, axis=1)
    level[has] = median
    measured = part[seen]
    if np.array_equal(measured, np.round(measured)):
        below = np.sum(seen & (part < median[:, None]), axis=1)
        equal = np.sum(seen & (part == median[:, None]), axis=1)
        grouped = median - 0.5 + (seen.sum(axis=1) / 2 - below) / np.maximum(equal, 1)
        level[has] = np.where(equal > 0, grouped, median)
    return level


def nan_smooth(values: np.ndarray, width: int) -> np.ndarray:
    """A running mean over ``width`` rows that skips NaN."""
    if width <= 1:
        return values
    finite = np.isfinite(values)
    kernel = np.ones(int(width))
    sums = np.convolve(np.where(finite, values, 0.0), kernel, mode="same")
    counts = np.convolve(finite.astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def profile_noise(profile: np.ndarray) -> float:
    """The standard error of one row of the profile, from the scatter of neighbouring rows (robust to the band)."""
    values = profile[np.isfinite(profile)]
    if values.size < 4:
        return math.nan
    differences = np.diff(values)
    return float(1.4826 * np.median(np.abs(differences - np.median(differences))) / math.sqrt(2))


def second_band(window: np.ndarray, window_valid: np.ndarray, profile: np.ndarray, smoothed: np.ndarray, peak: int,
                exit_deg: Callable[[int], float], *, incidence_deg: float, wavelength_A: float, deg_per_row: float,
                smooth_rows: int) -> Optional[int]:
    """The index (in ``profile``) of a second Yoneda band, or ``None``. ``window``: the side-band pixels (rows of the
    search × columns, NaN where not valid); ``profile`` their median per row and ``smoothed`` its running mean;
    ``peak`` the brightest row; ``exit_deg(index)`` the exit angle of a row of the profile."""
    from scipy.signal import find_peaks

    finite = np.isfinite(smoothed)
    if finite.sum() < 2 * MIN_SEPARATION_ROWS or not np.isfinite(wavelength_A) or wavelength_A <= 0:
        return None
    highest = CRITICAL_DEG_PER_A * wavelength_A + CRITICAL_MARGIN_DEG
    if not incidence_deg > 0 or not MIN_EXIT_DEG < exit_deg(peak) <= highest:
        return None  # no exit angles without αi; a brightest row no critical angle can have is no Yoneda band
    floor = float(np.nanmin(smoothed))
    rows = np.arange(len(smoothed))
    filled = np.interp(rows, rows[finite], smoothed[finite])  # gaps bridged: a gap's edge is no maximum
    candidates, properties = find_peaks(filled, prominence=0.0)
    reach = max(2, int(smooth_rows))
    noise = profile_noise(profile)
    if not math.isfinite(noise):
        return None
    specular = max(SPECULAR_GAP_DEG, 3.0 * deg_per_row)
    separation = max(MIN_SEPARATION_ROWS, 2 * smooth_rows)
    clear = []  # every clear maximum above the horizon and off the specular reflection, at any exit angle
    for index, prominence in zip(candidates, properties["prominences"]):
        index = int(index)
        if abs(index - peak) < separation or not finite[index]:
            continue
        if not (finite[max(0, index - reach):index].any() and finite[index + 1:index + reach + 1].any()):
            continue  # beside a gap or the end of the search: not seen falling on both sides
        alpha = exit_deg(index)
        if alpha <= MIN_EXIT_DEG or abs(alpha - incidence_deg) < specular:
            continue
        if prominence < max(6.0 * noise, MIN_DIP * (filled[index] - floor), 1e-12):
            continue
        if _in_both_halves(window, window_valid, index, smooth_rows):
            if clear and index - clear[-1] < separation:  # one flat top (a median of counts steps by whole counts)
                if filled[index] > filled[clear[-1]]:
                    clear[-1] = index
                continue
            clear.append(index)
    if len(clear) != 1 or exit_deg(clear[0]) > highest:  # fringes give several; one beyond any αc is no band
        return None
    return clear[0]


def _in_both_halves(window: np.ndarray, window_valid: np.ndarray, index: int, smooth_rows: int) -> bool:
    """The band is a local maximum within a few rows of ``index`` in each half of the measured columns."""
    observed = np.flatnonzero(window_valid.any(axis=0))
    if len(observed) < 8:
        return False
    reach = max(2, int(smooth_rows))
    for subset in np.array_split(observed, 2):
        covered = window_valid[:, subset].sum(axis=1) >= len(subset) / 2
        half = np.full(window.shape[0], np.nan)
        if covered.any():
            half[covered] = row_level(window[covered][:, subset])
        half = nan_smooth(half, smooth_rows)
        low, high = max(0, index - 2 * reach), min(len(half), index + 2 * reach + 1)
        part = half[low:high]
        if not np.isfinite(part).any():
            return False
        top = low + int(np.nanargmax(part))
        if abs(top - index) > reach or top in (low, high - 1):
            return False
    return True


__all__ = ["CRITICAL_DEG_PER_A", "MIN_DIP", "MIN_SEPARATION_ROWS", "nan_smooth", "profile_noise", "row_level",
           "second_band"]

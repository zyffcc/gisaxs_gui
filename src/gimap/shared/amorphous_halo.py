"""The broad peaks of a radial I(q) under which sharp rings sit (an amorphous halo, a liquid or a broad ring of small
crystallites), for the background under those rings (Physics and Methods 7.7, *A ring on a broad peak*).

The radial peak search fits each peak in its own window; a halo with rings on it is fitted there together with them
(its reduced χ² is then hundreds or thousands), and its centre and width are biased by them. The halo is fitted again
here as a Gaussian on a straight line over its centre ± 1.5 FWHM, without the points within 1.5 FWHM of every
sharp peak and every candidate the search left beyond its cap, of the radial I(q) and of the in-plane and out-of-plane
sector curves (a ring that stands out on one sector only, under which the whole ring's I(q) shows only the halo)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .profiles import Profile
from .radial_peaks import BROAD_RELATIVE_WIDTH, DEFAULT_BACKGROUND_WINDOW, PeakSearch, find_peaks

HALO_SPAN = 1.5
"""The halo is fitted over its centre ± this many of its FWHM."""
RING_MASK = 1.5
"""Points within this many FWHM of a sharp peak's centre are left out of the halo's fit."""
LEAST_POINTS = 12
"""The halo is not fitted with fewer points left than this."""


@dataclass(frozen=True)
class Halo:
    """A broad peak of I(q) fitted without the rings on it: centre and FWHM in Å⁻¹, with their standard errors."""
    q: float
    fwhm: float
    q_err: float
    fwhm_err: float

    def shape(self, q) -> np.ndarray:
        """Its Gaussian, 1 at its centre."""
        return np.exp(-4.0 * math.log(2.0) * ((np.asarray(q, dtype=float) - self.q) / self.fwhm) ** 2)

    def record(self) -> dict:
        return {"q": self.q, "fwhm": self.fwhm, "q_err": self.q_err, "fwhm_err": self.fwhm_err}


def _refit(x, y, s, broad, masks) -> Optional[Halo]:
    from scipy.optimize import curve_fit

    centre, width = float(broad.q), float(broad.fwhm)
    step = float(np.median(np.diff(x))) if x.size > 1 else 0.0
    keep = ((x >= centre - HALO_SPAN * width) & (x <= centre + HALO_SPAN * width) & np.isfinite(y) & np.isfinite(s)
            & (s > 0))
    for q, fwhm in masks:
        if not np.isfinite(q):
            continue
        keep &= np.abs(x - q) > RING_MASK * max(float(fwhm) if np.isfinite(fwhm) else 0.0, 3.0 * step)
    if keep.sum() < LEAST_POINTS:
        return None
    xs, ys, ss = x[keep], y[keep], s[keep]

    def model(q, c, w, a, c0, c1):
        return a * np.exp(-4.0 * math.log(2.0) * ((q - c) / w) ** 2) + c0 + c1 * (q - centre)

    scale = max(float(np.nanmax(np.abs(ys))), 1e-12)
    p0 = [centre, width, max(float(np.ptp(ys)), 1e-12), float(np.min(ys)), 0.0]
    bounds = ([centre - 0.5 * width, 0.5 * width, 0.0, -np.inf, -np.inf],
              [centre + 0.5 * width, 2.0 * width, np.inf, np.inf, np.inf])
    try:
        popt, pcov = curve_fit(model, xs, ys, p0=p0, sigma=ss, absolute_sigma=True, bounds=bounds, maxfev=20000,
                               x_scale=[width, width, scale, scale, scale / width])
    except (RuntimeError, ValueError):
        return None
    chi2_red = float(np.sum(((ys - model(xs, *popt)) / ss) ** 2)) / max(1, xs.size - 5)
    errors = np.sqrt(np.clip(np.diag(pcov), 0.0, None) * max(1.0, chi2_red))
    if not (popt[2] > 0 and np.all(np.isfinite(errors[:2]))):
        return None
    return Halo(float(popt[0]), float(popt[1]), float(errors[0]), float(errors[1]))


def _sharp(search) -> list[tuple[float, float]]:
    """The centres and widths of a search's peaks that are not broad, and of its candidates beyond the cap."""
    return ([(float(peak.q), float(peak.fwhm)) for peak in search.peaks if "broad" not in peak.flags]
            + [(float(q), float(width)) for q, width in getattr(search, "unfitted", ())])


def _search(x, y, s) -> Optional[PeakSearch]:
    try:
        return find_peaks(Profile(x, y, s, np.ones_like(x)), background_window=DEFAULT_BACKGROUND_WINDOW)
    except (ValueError, RuntimeError, FloatingPointError):
        return None


def is_halo(peak) -> bool:
    """A peak of the search that is broad (FWHM above ``BROAD_RELATIVE_WIDTH`` of its q), was fitted, and is not cut
    off at the end of the data."""
    flags = set(peak.flags)
    return ("broad" in flags and not flags & {"fit_failed", "at_edge"} and np.isfinite(peak.fwhm)
            and peak.fwhm > BROAD_RELATIVE_WIDTH * peak.q)


def _sorted(x, y, sigma):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    s = np.ones_like(y) if sigma is None else np.asarray(sigma, dtype=float)
    order = np.argsort(x)
    order = order[np.isfinite(x[order])]
    return x[order], y[order], s[order]


def find_halos(x, y, sigma, search: Optional[PeakSearch] = None, others=()) -> tuple[Halo, ...]:
    """The broad peaks of the radial I(q) ``x``, ``y``, ``sigma``, each fitted again without the rings on it, by q;
    none when the curve has no broad peak or a refit fails. ``search``: its peak search, when already made (else the
    search of Run Automatic Analysis, ``DEFAULT_BACKGROUND_WINDOW``). ``others``: the ``(x, y, sigma)`` of the frame's
    sector curves, whose sharp peaks are left out too (a ring that stands out on one sector only, under which the
    whole ring's I(q) shows only the halo)."""
    x, y, s = _sorted(x, y, sigma)
    if x.size < LEAST_POINTS or s.size != x.size:
        return ()
    search = search if search is not None else _search(x, y, s)
    if search is None:
        return ()
    masks = _sharp(search)
    for curve in others:
        cx, cy, cs = _sorted(*curve)
        found = _search(cx, cy, cs) if cx.size >= LEAST_POINTS and cs.size == cx.size else None
        masks += _sharp(found) if found is not None else []
    found = [_refit(x, y, s, peak, masks) for peak in search.peaks if is_halo(peak)]
    return tuple(sorted((halo for halo in found if halo is not None), key=lambda halo: halo.q))


__all__ = ["HALO_SPAN", "Halo", "LEAST_POINTS", "RING_MASK", "find_halos", "is_halo"]

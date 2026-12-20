"""Size averages beyond the q where they have no oscillation left, interpolated between exact points.

A size distribution damps the oscillations of a form factor by about e^(−2(qσ)²), σ the width of the radii weighted
by intensity: from q σ ≈ ``SMOOTH`` on, P̂ and C change smoothly with ln q. There they are taken at
``ANCHORS_PER_DECADE`` points per decade and interpolated (cubic splines against ln q, of ln P̂ and of C); the
interpolation is checked at the middle of the first two intervals, where the curve still changes most, and of every
``CHECK_EVERY``-th; if any check misses by more than ``TOLERANCE`` of P̂, every point is computed. Used by the
hemispheroid and the lying cylinder (Physics and Methods 9.14).
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from .cut_model import sizes

SMOOTH = 6.0
"""q σ from which a size average has no oscillation left, σ = R_I rel/(1 + rel) the absolute width of the radii
weighted by intensity, taken towards their lower end."""
ANCHORS_PER_DECADE = 32
CHECK_EVERY = 4
TOLERANCE = 1e-5
SMOOTH_LAWS = ("lognormal_median", "schulz", "lognormal")
"""Laws whose tails are smooth; a Gaussian cut at R ± 4σ rings at large q, and is cheap anyway."""

Averages = tuple[np.ndarray, Optional[np.ndarray]]


def smooth_from(law: str, radius: float, spread: float, power: float) -> float:
    """The q from which P̂ and C may be interpolated (``averages``); inf: nowhere. ``power``: V² ∝ R^power."""
    if law not in SMOOTH_LAWS or not spread > 0:
        return math.inf
    mean, rel = sizes.size_report(law, radius, spread, power)["intensity"]
    sigma = mean * rel / (1.0 + rel)
    return SMOOTH / sigma if sigma > 0 else math.inf


def averages(q: np.ndarray, start: float, exact: Callable[[np.ndarray], Averages]) -> Averages:
    """(P̂, C or None), each (1, len(q)), at ``q`` (≥ 0): ``exact(points)`` gives them, each (1, n), at any points;
    beyond ``start`` they are interpolated where the checks allow it."""
    far = q >= start
    top = float(q.max()) if q.size else 0.0
    if not far.any() or not top > 1.05 * start:
        return exact(q)
    count = max(8, math.ceil(ANCHORS_PER_DECADE * math.log10(top / start)) + 1)
    if far.sum() < 2 * count:
        return exact(q)
    anchors = np.geomspace(start, top, count)
    middles = np.sqrt(anchors[:-1] * anchors[1:])
    checks = middles[sorted({0, 1, *range(CHECK_EVERY // 2, middles.size, CHECK_EVERY)})]
    near = ~far
    form, coh = exact(np.concatenate([q[near], anchors, checks]))
    form, coh = form[0], (None if coh is None else coh[0])
    n_near, n_anchor = int(near.sum()), anchors.size
    at_anchor = slice(n_near, n_near + n_anchor)
    at_check = slice(n_near + n_anchor, None)
    if not (np.all(form[at_anchor] > 0) and np.all(form[at_check] > 0)):
        return exact(q)
    from scipy.interpolate import CubicSpline

    spline = CubicSpline(np.log(anchors), np.log(form[at_anchor]))
    miss = np.abs(np.exp(spline(np.log(checks))) - form[at_check]) / form[at_check]
    coherent_spline = None if coh is None else CubicSpline(np.log(anchors), coh[at_anchor])
    if coherent_spline is not None:
        miss = np.maximum(miss, np.abs(coherent_spline(np.log(checks)) - coh[at_check]) / form[at_check])
    if not np.all(miss <= TOLERANCE):
        return exact(q)
    out = np.empty(q.size)
    out[near] = form[:n_near]
    out[far] = np.exp(spline(np.log(q[far])))
    if coherent_spline is None:
        return out[None, :], None
    out_c = np.empty(q.size)
    out_c[near] = coh[:n_near]
    out_c[far] = coherent_spline(np.log(q[far]))
    return out[None, :], out_c[None, :]


__all__ = ["SMOOTH", "TOLERANCE", "averages", "smooth_from"]

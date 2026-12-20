"""A run of points well below zero in a curve after a background frame was subtracted (Physics and Methods 4.6).

Noise alone puts a point below −3σ with probability 0.13 %; five in a row with probability about 10⁻¹⁴. Such a run
says the background subtracted holds more than the frame does there: a scale too large (dose ratio, transmissions),
a background measured under other conditions, a substrate attenuated by the film in grazing incidence, or, for
particles in a solvent, the solvent the particles displace (a small negative constant at high q, which is real).
The bins next to the beam stop are not looked at: the first bins with data of a curve, or on a signed cut (q from
negative to positive) those nearest q = 0 on each side. A bin without data ends a run (a gap, the beam stop).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

RUN = 5
"""Points in a row below −SIGMAS·σ."""
SIGMAS = 3.0
EDGE_BINS = 3
"""Bins with data at the beam stop's edge not looked at (at the start of a curve; on each side of 0 for a signed
cut)."""


@dataclass(frozen=True)
class BelowZero:
    """The longest run of a curve: its title, the x range (in the curve's unit), the points and the lowest I/σ."""

    curve: str
    x_label: str
    x_from: float
    x_to: float
    points: int
    lowest: float


def _edge(x: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The bins with data at the beam stop's edge: the first ``EDGE_BINS`` of a curve, or on a signed cut the
    ``EDGE_BINS`` nearest 0 on each side."""
    edge = np.zeros(x.shape, bool)
    index = np.flatnonzero(keep)
    if index.size and x[index].min() < 0 < x[index].max():
        for side in (index[x[index] < 0], index[x[index] > 0]):
            edge[side[np.argsort(np.abs(x[side]))[:EDGE_BINS]]] = True
    else:
        edge[index[:EDGE_BINS]] = True
    return edge


def below_zero(curve) -> Optional[BelowZero]:
    """The longest run of at least ``RUN`` adjacent bins, all with data, whose intensity is below −``SIGMAS``·σ, away
    from the beam stop's edge; ``None`` when there is none."""
    x = np.asarray(curve.x, dtype=float)
    intensity = np.asarray(curve.intensity, dtype=float)
    sigma = np.asarray(curve.sigma, dtype=float)
    if x.ndim != 1 or not (x.shape == intensity.shape == sigma.shape):
        return None
    keep = np.isfinite(x) & np.isfinite(intensity) & np.isfinite(sigma) & (sigma > 0)
    with np.errstate(invalid="ignore"):
        low = keep & ~_edge(x, keep) & (intensity < -SIGMAS * sigma)
    best, start = (0, 0), None
    for i, flag in enumerate(np.append(low, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    if best[1] - best[0] < RUN:
        return None
    run = slice(*best)
    return BelowZero(str(curve.title), str(curve.x_label), float(x[run].min()), float(x[run].max()),
                     best[1] - best[0], float(np.min(intensity[run] / sigma[run])))


def first_below_zero(curves, *, q_only: bool = True) -> Optional[BelowZero]:
    """The first curve with such a run (``q_only``: curves along q, not angular profiles)."""
    for curve in curves:
        if q_only and "q" not in str(getattr(curve, "x_label", "")).lower():
            continue
        found = below_zero(curve)
        if found is not None:
            return found
    return None


__all__ = ["EDGE_BINS", "RUN", "SIGMAS", "BelowZero", "below_zero", "first_below_zero"]

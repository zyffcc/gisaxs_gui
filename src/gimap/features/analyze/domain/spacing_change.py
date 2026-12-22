"""The spacing d = 2π/q of a peak and its change along a series (Physics and Methods, section 11.20).

In situ papers follow a lattice as d (Å) or as its relative change Δd/d₀ (%), not as q. The reference d₀ is the
first row with a value. With the standard error σ_q of a fitted centre,

    σ_d = d σ_q / q,
    Δd/d₀ = 100 (d / d₀ − 1),
    σ(Δd/d₀) = 100 √( (σ_d / d₀)² + (d σ_d₀ / d₀²)² )   (rows other than the reference; the reference: 0 ± 0).

The reference row's own error enters every other row (the two are not independent of the choice of d₀): a change
smaller than σ(Δd/d₀) is not resolved.

At grazing incidence a sample whose surface rises or sinks by Δz meets the beam Δz / tan αi further up or down the
beam, which changes the sample–detector distance L by as much; at small scattering angles every q, and d, then moves
by about Δz / (L tan αi) (``height_shift``). That is an upper bound: at a scattering angle 2θ the factor cos²θ cos 2θ
enters, and a sample shorter than the beam's footprint is lit whole, its own position setting L.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


def spacing(q) -> np.ndarray:
    """d = 2π/|q| (the unit of 1/q, e.g. Å for q in Å⁻¹); NaN where q is 0 or not a number."""
    q = np.abs(np.asarray(q, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(q) & (q > 0), 2.0 * math.pi / q, math.nan)


def spacing_error(q, sigma_q) -> np.ndarray:
    """σ_d = d σ_q / |q| (NaN where either is not known)."""
    q = np.abs(np.asarray(q, dtype=float))
    sigma_q = np.asarray(sigma_q, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(sigma_q) & (sigma_q >= 0), spacing(q) * sigma_q / q, math.nan)


def height_shift(height_m: float, distance_m: float, incidence_deg: float) -> float:
    """|Δd/d| ≈ Δz / (L tan αi): the relative shift of every d at small angles when the sample's surface moves by
    ``height_m`` at the incidence angle ``incidence_deg`` and the sample–detector distance ``distance_m`` (NaN when
    either is not positive)."""
    try:
        height, distance, angle = float(height_m), float(distance_m), math.radians(float(incidence_deg))
    except (TypeError, ValueError):
        return math.nan
    if not (math.isfinite(height) and math.isfinite(distance) and math.isfinite(angle)) or distance <= 0 or angle <= 0:
        return math.nan
    return abs(height) / (distance * math.tan(angle))


@dataclass(frozen=True)
class SpacingChange:
    """Δd/d₀ of every row, in percent."""

    percent: np.ndarray
    """100 (d/d₀ − 1); NaN where the row has no d."""
    error: Optional[np.ndarray]
    """Its standard error in percent (``None``: no error of d was given)."""
    reference: int
    """The row of d₀ (the first with a value, of a peak that stands out when one does), or −1 when no row has one."""
    d0: float
    d0_error: float = math.nan


def spacing_change(d, sigma_d=None, usable=None) -> SpacingChange:
    """Δd/d₀ of ``d`` (with its error from ``sigma_d``) against the first row that has a d — the first of the rows
    ``usable`` marks (a peak that stands out) when there is one, and of those the first whose d has an error (a d₀
    without one would take the error of every change)."""
    d = np.asarray(d, dtype=float)
    found = np.flatnonzero(np.isfinite(d) & (d > 0))
    if usable is not None and found.size and np.asarray(usable, dtype=bool)[found].any():
        found = found[np.asarray(usable, dtype=bool)[found]]
    if sigma_d is not None and found.size and np.isfinite(np.asarray(sigma_d, dtype=float)[found]).any():
        found = found[np.isfinite(np.asarray(sigma_d, dtype=float)[found])]
    if not found.size:
        return SpacingChange(np.full(d.shape, math.nan), None, -1, math.nan)
    ref = int(found[0])
    d0 = float(d[ref])
    percent = np.where(np.isfinite(d) & (d > 0), 100.0 * (d / d0 - 1.0), math.nan)
    if sigma_d is None:
        return SpacingChange(percent, None, ref, d0)
    sigma = np.asarray(sigma_d, dtype=float)
    s0 = float(sigma[ref])
    if not math.isfinite(s0):  # d₀ without an error: no row's change has one
        return SpacingChange(percent, np.full(d.shape, math.nan), ref, d0, s0)
    with np.errstate(invalid="ignore"):
        error = 100.0 * np.sqrt((sigma / d0) ** 2 + (d * s0 / d0 ** 2) ** 2)
    error = np.where(np.isfinite(percent), error, math.nan)
    error[ref] = 0.0  # (the reference against itself)
    return SpacingChange(percent, error, ref, d0, s0)


__all__ = ["SpacingChange", "height_shift", "spacing", "spacing_change", "spacing_error"]

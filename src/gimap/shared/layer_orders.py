"""The orders of one layer spacing among measured peak positions: q_h = h q₁, D = 2π/q₁ (Physics and Methods 7.4,
"Layer period"; Fit Peaks' widths against the order, 7.14).

Seeds for q₁: each of the three lowest peaks as the first order, the lowest as the second, and the distance from the
lowest peak to each of the next two. From each seed the orders are taken one after the other, h = 1 (2 for the
second-order seed) up to HIGHEST_ORDER: the peak nearest h q₁ within COARSE·q₁, then q₁ fitted through the origin to
the orders so far, q₁ = Σ h q_h / Σ h² (unweighted: a bright peak with a small error does not pull the others), so
that a high order is predicted from the lower ones and does not pull q₁ itself. Then the order furthest beyond
min(COARSE·q₁, max(APPROXIMATE·q₁, 3σ_h)) from h q₁ is dropped and q₁ fitted again, until every order is within it.
The tolerance is a share of the spacing, the same at every order, so a high order is not matched more easily than a
low one.

A series has at least LEAST_ORDERS orders, the lowest at most 2, at least DENSITY of the orders from its lowest to
its highest (1, 2, 4 and 1, 3, 5 are series; 1, 5, 9 is none), no two missing orders in a row (it ends before them:
1, 2, 5 is none), and no common factor (2, 4, 6 of q₁ are the orders 1, 2,
3 of 2q₁). Of the seeds' series the one with most orders is kept, then a strict one (below), then the one with fewer
orders missing between its lowest and highest, then the one with the larger q₁ (not a sub-multiple of it), then the
smaller largest deviation.

The series is strict when every |q_h − h q₁| ≤ min(APPROXIMATE·q₁, max(STRICT·q₁, 3σ_h)): D = 2π/q₁ ± 2π σ(q₁)/q₁²,
σ(q₁) the larger of the propagated error √(Σ h² σ_h²)/Σ h² and the scatter s/√(Σ h²), s² = Σ (q_h − h q₁)²/(N − 1).
Otherwise the orders do not lie at one spacing within their errors and only the range of 2π h/q_h is given. With
four or more orders a line q_h = c + h b is fitted as well, σ(c) and σ(b) the larger of the scatter about the line
and the peaks' errors propagated; when |c| > 3σ(c) and the line is a strict series, every order is shifted by c (the
refraction of the incident beam, the beam centre), which the line through the origin cannot take up: D = 2π/b, and the
deviations and spacings 2π h/(q_h − c) are taken about the line.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

STRICT = 0.02
APPROXIMATE = 0.05
COARSE = 0.10
"""Shares of q₁: strict series, series, and the first look from a seed."""
LEAST_ORDERS = 3
HIGHEST_ORDER = 10
DENSITY = 0.6
MOST_MISSING = 1
"""Orders missing in a row inside a series: it ends before two (a peak near 5q₁ without 3q₁ and 4q₁ is not taken as
the fifth order); a single order may be missing, as a layer's form factor can extinguish it."""
OFFSET_ORDERS = 4
OFFSET_SIGMA = 3.0
OFFSET_FLOOR = 1e-6
"""A shift smaller than this share of the spacing is the rounding of exact positions, not a shift."""


@dataclass(frozen=True)
class LayerOrders:
    """A series of orders q_h = h q₁ among the peaks given (``find_orders``); q in Å⁻¹, lengths in Å."""
    orders: tuple[int, ...]
    peaks: tuple[int, ...]
    """The peaks taken as those orders (indices into the positions given)."""
    q1: float
    q1_err: float
    deviation: float
    """The largest |q_h − h q₁| / q₁."""
    strict: bool
    spacings_A: tuple[float, ...]
    """2π h / q_h of each order."""
    offset: float = math.nan
    offset_err: float = math.nan
    slope: float = math.nan
    slope_err: float = math.nan
    from_slope: bool = False
    """Every order shifted by one offset c (|c| > 3σ(c), four or more orders): D from the slope b of q_h = c + h b,
    and the deviations and spacings 2π h/(q_h − c) about that line."""

    @property
    def spacing(self) -> tuple[float, float]:
        """The reciprocal spacing D is from and its error: b of the shifted line, else q₁ through the origin."""
        return (self.slope, self.slope_err) if self.from_slope else (self.q1, self.q1_err)

    @property
    def period_A(self) -> float:
        return 2.0 * math.pi / self.spacing[0]

    @property
    def period_err_A(self) -> float:
        value, error = self.spacing
        return 2.0 * math.pi * error / value ** 2

    def record(self) -> dict:
        record = {"orders": list(self.orders), "q1_A^-1": self.spacing[0], "q1_err_A^-1": self.spacing[1],
                  "strict": self.strict, "largest_deviation_of_q1": self.deviation,
                  "period_from": "slope of q_h = c + h b" if self.from_slope else "q_h = h q1 through the origin",
                  "order_spacings_nm": [value / 10.0 for value in self.spacings_A]}
        if self.strict:
            record["period_nm"], record["period_err_nm"] = self.period_A / 10.0, self.period_err_A / 10.0
        else:
            record["period_range_nm"] = [min(self.spacings_A) / 10.0, max(self.spacings_A) / 10.0]
        if self.from_slope:
            record["offset_A^-1"], record["offset_err_A^-1"] = self.offset, self.offset_err
            record["q1_through_origin_A^-1"] = self.q1
        return record


def _reach(q1: float, sigma: float, share: float) -> float:
    """How far from h q₁ an order may lie: ``share``·q₁, or 3σ when larger (at most COARSE·q₁)."""
    return min(COARSE * q1, max(share * q1, 3.0 * sigma))


def _through_origin(q: np.ndarray, assigned: dict[int, int]) -> float:
    h = np.array(sorted(assigned), dtype=float)
    values = q[[assigned[int(order)] for order in h]]
    return float(np.dot(h, values) / np.dot(h, h))


def _grow(q: np.ndarray, sigma: np.ndarray, seed: float, first: int) -> dict[int, int]:
    """Orders from ``first`` up, each the peak nearest h q₁ within COARSE·q₁, q₁ refitted after each: a high order
    is predicted from the lower ones and cannot pull q₁ itself."""
    assigned: dict[int, int] = {}
    q1 = seed
    for order in range(first, HIGHEST_ORDER + 1):
        target = order * q1
        if target > q[-1] + COARSE * q1:
            break
        nearest = int(np.argmin(np.abs(q - target)))
        if abs(q[nearest] - target) <= COARSE * q1 and nearest not in assigned.values():
            assigned[order] = nearest
            q1 = _through_origin(q, assigned)
    return assigned


def _before_gap(assigned: dict[int, int]) -> dict[int, int]:
    """The orders up to the first run of more than MOST_MISSING missing orders."""
    orders = sorted(assigned)
    for low, high in zip(orders, orders[1:]):
        if high - low > MOST_MISSING + 1:
            return {order: assigned[order] for order in orders if order <= low}
    return assigned


def _from_seed(q: np.ndarray, sigma: np.ndarray, seed: float, first: int) -> Optional[tuple[float, dict[int, int]]]:
    if not seed > 0:
        return None
    assigned = _grow(q, sigma, seed, first)
    for _ in range(HIGHEST_ORDER):  # the orders further than the series' own reach from h q₁ go, one at a time
        assigned = _before_gap(assigned)
        if len(assigned) < LEAST_ORDERS:
            return None
        q1 = _through_origin(q, assigned)
        misses = {order: abs(q[index] - order * q1) - _reach(q1, sigma[index], APPROXIMATE)
                  for order, index in assigned.items()}
        worst = max(misses, key=misses.get)
        if misses[worst] <= 0:
            break
        del assigned[worst]
    orders = sorted(assigned)
    if len(orders) < LEAST_ORDERS or orders[0] > 2 or len(orders) < DENSITY * (orders[-1] - orders[0] + 1):
        return None
    if math.gcd(*orders) > 1:  # (2, 4, 6 of q₁ are 1, 2, 3 of 2q₁: that series, not this one)
        return None
    return _through_origin(q, assigned), assigned


def _better(new: tuple, old: Optional[tuple]) -> bool:
    """(q₁, orders, largest deviation, strict) against the best so far: most orders, a strict series, fewer orders
    missing, the larger q₁ (not a sub-multiple), the smaller deviation."""
    if old is None:
        return True
    (q1, assigned, miss, strict), (old_q1, old_assigned, old_miss, old_strict) = new, old
    if len(assigned) != len(old_assigned):
        return len(assigned) > len(old_assigned)
    if strict != old_strict:
        return strict
    density, old_density = (len(a) / (max(a) - min(a) + 1) for a in (assigned, old_assigned))
    if abs(density - old_density) > 1e-9:
        return density > old_density
    if abs(q1 - old_q1) > COARSE * max(q1, old_q1):
        return q1 > old_q1
    return miss < old_miss


def find_orders(positions: Sequence[float], errors: Sequence[float] = (), below: float = math.inf,
                data_from: Optional[float] = None) -> Optional[LayerOrders]:
    """The series of orders among ``positions`` (Å⁻¹, with their errors; ``None`` without one) whose q₁ lies below
    ``below``; with ``data_from``, the q where the data start, a series without its first order only when q₁ lies
    below it (else the first order was measured and is not there). See the module text."""
    q = np.asarray(positions, dtype=float)
    sigma = np.zeros_like(q) if not len(errors) else np.nan_to_num(np.abs(np.asarray(errors, dtype=float)), nan=0.0)
    usable = np.flatnonzero(np.isfinite(q) & (q > 0))
    if usable.size < LEAST_ORDERS:
        return None
    order = usable[np.argsort(q[usable], kind="stable")]
    q_sorted, sigma_sorted = q[order], sigma[order]
    low = q_sorted[:3]
    seeds = [(value, 1) for value in low] + [(q_sorted[0] / 2.0, 2)] + [
        (value - q_sorted[0], 1) for value in q_sorted[1:3]]
    best = None
    for seed, first in seeds:
        found = _from_seed(q_sorted, sigma_sorted, float(seed), first)
        if found is None or not found[0] < below:
            continue
        if data_from is not None and min(found[1]) > 1 and found[0] >= data_from:
            continue
        q1, assigned = found
        h = np.array(sorted(assigned), dtype=float)
        residual = q_sorted[[assigned[int(o)] for o in h]] - h * q1
        errors_h = sigma_sorted[[assigned[int(o)] for o in h]]
        candidate = (q1, assigned, float(np.max(np.abs(residual))) / q1, _strict(residual, errors_h, q1))
        if _better(candidate, best):
            best = candidate
    if best is None:
        return None
    q1, assigned, miss, strict = best
    orders = tuple(sorted(assigned))
    h = np.array(orders, dtype=float)
    values = q_sorted[[assigned[o] for o in orders]]
    errors_h = sigma_sorted[[assigned[o] for o in orders]]
    residual = values - h * q1
    scatter = math.sqrt(float(np.sum(residual ** 2)) / (h.size - 1)) / math.sqrt(float(np.dot(h, h)))
    propagated = math.sqrt(float(np.dot(h ** 2, errors_h ** 2))) / float(np.dot(h, h))
    spacings = tuple(float(2.0 * math.pi * o / v) for o, v in zip(orders, values))
    offset = offset_err = slope = slope_err = math.nan
    shifted = False
    if h.size >= OFFSET_ORDERS:
        n, sh, shh = float(h.size), float(h.sum()), float(np.dot(h, h))
        det = n * shh - sh * sh
        slope = float((n * np.dot(h, values) - sh * values.sum()) / det)
        offset = float((shh * values.sum() - sh * np.dot(h, values)) / det)
        about_line = values - offset - slope * h
        line = math.sqrt(float(np.sum(about_line ** 2)) / (n - 2))
        w_offset, w_slope = (shh - sh * h) / det, (n * h - sh) / det  # (exact for unequal errors: Σ w² σ²)
        offset_err = max(line * math.sqrt(shh / det), math.sqrt(float(np.dot(w_offset ** 2, errors_h ** 2))))
        slope_err = max(line * math.sqrt(n / det), math.sqrt(float(np.dot(w_slope ** 2, errors_h ** 2))))
        # A shift is taken only when it is significant, above the rounding of exact positions, and the line with it
        # is a strict series: a line that misses as much as the line through the origin says nothing of a shift.
        shifted = bool(slope > 0 and abs(offset) > max(OFFSET_SIGMA * offset_err, OFFSET_FLOOR * slope)
                       and _strict(about_line, errors_h, slope))
        if shifted:
            strict, miss = True, float(np.max(np.abs(about_line))) / slope
            spacings = tuple(float(2.0 * math.pi * o / v) for o, v in zip(orders, values - offset))
    return LayerOrders(orders, tuple(int(order[assigned[o]]) for o in orders), q1, max(scatter, propagated),
                       float(miss), strict, spacings, offset, offset_err, slope, slope_err, shifted)


def _strict(residual: np.ndarray, errors: np.ndarray, unit: float) -> bool:
    """Every order within min(APPROXIMATE·unit, max(STRICT·unit, 3σ)) of its place."""
    return bool(np.all(np.abs(residual) <= np.minimum(APPROXIMATE * unit, np.maximum(STRICT * unit, 3.0 * errors))))

__all__ = ["APPROXIMATE", "COARSE", "DENSITY", "HIGHEST_ORDER", "LEAST_ORDERS", "LayerOrders", "STRICT",
           "find_orders"]

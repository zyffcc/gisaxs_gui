"""How the width of a series of harmonic peaks (q_h = h q₁: the orders of a layer spacing d = 2π/q₁) grows with the
order, and what that says: Williamson–Hall (strain) or paracrystal (cumulative disorder of the spacing).

Each order's integral breadth (Å⁻¹: area over height) follows from its FWHM w and the mixing η of the fit's
pseudo-Voigt, the sum of a unit-area Lorentzian (η) and Gaussian (1 − η) of the same FWHM,

    β = w / [ (2/π) η + 2 √(ln 2 / π) (1 − η) ] = w / [ 0.6366 η + 0.9394 (1 − η) ],

and two straight lines are fitted to β, each point weighted by 1/σ_β²:

    Williamson–Hall   β_h = 2π/L₀ + 2ε q_h            (ε: the apparent strain; its rms is ε √(2/π) when Gaussian)
    paracrystal       β_h = 2π/L₀ + π² g² q₁ h²       (= 2π/L₀ + 2π³ g² h² / d; g: the relative spread of d)

When even the better line leaves χ²/ν above 9, neither describes the widths. Otherwise a slope not larger than
twice its error says the widths do not grow with the order: the broadening is from the size alone, and L₀ = 2π/β̄
from the weighted mean breadth. One line is preferred only with four or more orders and a χ² at least 4 lower than
the other's (in units of the better line's χ²/ν when that is above 1); with three orders either describes them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

LORENTZ_HEIGHT = 2.0 / math.pi
GAUSS_HEIGHT = 2.0 * math.sqrt(math.log(2.0) / math.pi)
"""The heights of a unit-area Lorentzian and Gaussian of unit FWHM."""
LEAST_ORDERS = 3
CHOOSE_ORDERS = 4
CHOOSE_CHI2 = 4.0
SCATTERED_CHI2 = 9.0
"""χ²/ν of the better line above which neither describes the widths."""
SLOPE_SIGMA = 2.0
ORDER_TOLERANCE = 0.02
"""An order lies within this share of h q₁ (or three of its errors, but never more than ``MOST_REACH``) of it."""
MOST_REACH = 0.12
HIGHEST_ORDER = 10

WILLIAMSON_HALL = "Williamson–Hall"
PARACRYSTAL = "paracrystal"
SIZE_ONLY = "size only"
BOTH = "both"
SCATTERED = "scattered"


def integral_breadth(fwhm: float, eta: float) -> float:
    """β (same unit as the FWHM) of a unit-area pseudo-Voigt of mixing η (0: Gaussian, 1: Lorentzian)."""
    eta = min(max(float(eta), 0.0), 1.0)
    return float(fwhm) / (LORENTZ_HEIGHT * eta + GAUSS_HEIGHT * (1.0 - eta))


@dataclass(frozen=True)
class Line:
    """β = a + b x fitted with weights 1/σ²."""
    intercept: float
    intercept_err: float
    slope: float
    slope_err: float
    chi2: float

    points: int = 0

    @property
    def grows(self) -> bool:
        return self.slope > SLOPE_SIGMA * self.slope_err

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / max(self.points - 2, 1)


def _line(x, y, sigma) -> Optional[Line]:
    x, y, w = (np.asarray(v, dtype=float) for v in (x, y, 1.0 / np.asarray(sigma, dtype=float) ** 2))
    s, sx, sxx = w.sum(), (w * x).sum(), (w * x * x).sum()
    sy, sxy = (w * y).sum(), (w * x * y).sum()
    det = s * sxx - sx * sx
    if not det > 0:
        return None
    b = (s * sxy - sx * sy) / det
    a = (sxx * sy - sx * sxy) / det
    chi2 = float((w * (y - a - b * x) ** 2).sum())
    scale = math.sqrt(max(1.0, chi2 / max(x.size - 2, 1)))  # (scattered more than the errors: errors scaled)
    return Line(float(a), scale * math.sqrt(sxx / det), float(b), scale * math.sqrt(s / det), chi2, int(x.size))


@dataclass(frozen=True)
class OrderSeries:
    """The harmonic orders found among the peaks of a window and what their widths give (``analyse_orders``)."""
    orders: tuple[int, ...] = ()
    peaks: tuple[int, ...] = ()
    """The peaks (0-based, in the fit's order) taken as those orders."""
    q1: float = math.nan
    breadth: tuple[float, ...] = ()
    breadth_err: tuple[float, ...] = ()
    williamson_hall: Optional[Line] = None
    paracrystal: Optional[Line] = None
    verdict: str = ""
    """``SIZE_ONLY``, ``WILLIAMSON_HALL``, ``PARACRYSTAL``, ``BOTH`` or ``SCATTERED`` (empty: fewer than three
    orders)."""
    size_nm: float = math.nan
    size_err_nm: float = math.nan
    """L₀ of the size-only case (2π over the weighted mean breadth)."""
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return bool(self.verdict)

    def strain(self) -> tuple[float, float]:
        """ε and its error (``nan`` while the slope is not positive)."""
        line = self.williamson_hall
        if line is None or not line.slope > 0:
            return math.nan, math.nan
        return line.slope / 2.0, line.slope_err / 2.0

    def disorder(self) -> tuple[float, float]:
        """g and its error (``nan`` while the slope is not positive)."""
        line = self.paracrystal
        if line is None or not line.slope > 0 or not self.q1 > 0:
            return math.nan, math.nan
        g = math.sqrt(line.slope / (math.pi ** 2 * self.q1))
        return g, 0.5 * g * line.slope_err / line.slope

    @staticmethod
    def size(line: Optional[Line]) -> tuple[float, float]:
        """L₀ (nm) and its error from a line's intercept (``nan`` while the intercept is not above its error: the line
        meets β = 0 within its error, and the size is not determined)."""
        if line is None or not line.intercept > line.intercept_err:
            return math.nan, math.nan
        size = 2.0 * math.pi / line.intercept / 10.0
        return size, size * line.intercept_err / line.intercept

    def record(self) -> dict:
        if not self.ok:
            return {}
        record = {"orders": list(self.orders), "q1_A^-1": self.q1, "integral_breadth_A^-1": list(self.breadth),
                  "integral_breadth_err_A^-1": list(self.breadth_err), "verdict": self.verdict}
        for name, line in (("williamson_hall", self.williamson_hall), ("paracrystal", self.paracrystal)):
            if line is not None:
                size, size_err = self.size(line)
                record[name] = {"L0_nm": size, "L0_err_nm": size_err, "slope": line.slope,
                                "slope_err": line.slope_err, "chi2": line.chi2}
        record["williamson_hall"]["strain"], record["williamson_hall"]["strain_err"] = self.strain()
        record["paracrystal"]["g"], record["paracrystal"]["g_err"] = self.disorder()
        if self.verdict == SIZE_ONLY:
            record["L0_nm"], record["L0_err_nm"] = self.size_nm, self.size_err_nm
        return record


def harmonic_orders(centres: Sequence[float], errors: Sequence[float]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The peaks at q_h = h q₁ (h = 1 for the lowest, each h once): their orders and indices."""
    if not centres:
        return (), ()
    centres = np.asarray(centres, dtype=float)
    errors = np.nan_to_num(np.asarray(errors, dtype=float), nan=0.0)
    first = int(np.argmin(centres))
    q1 = centres[first]
    if not q1 > 0:
        return (), ()
    taken: dict[int, int] = {}
    for index in np.argsort(centres):
        ratio = centres[index] / q1
        order = int(round(ratio))
        reach = min(MOST_REACH, max(ORDER_TOLERANCE * order,
                                    3.0 * math.hypot(errors[index], order * errors[first]) / q1))
        if 1 <= order <= HIGHEST_ORDER and abs(ratio - order) <= reach and order not in taken:
            taken[order] = int(index)
    orders = tuple(sorted(taken))
    return orders, tuple(taken[order] for order in orders)


def analyse_orders(centres, centre_errors, fwhm, fwhm_errors, eta: float) -> OrderSeries:
    """``centres``, ``fwhm`` (Å⁻¹) of the usable peaks of one fit (significant, resolved, the crystallites' own width)
    and its η."""
    orders, peaks = harmonic_orders(list(centres), list(centre_errors))
    if len(orders) < LEAST_ORDERS:
        return OrderSeries()
    fwhm, fwhm_errors = np.asarray(fwhm, dtype=float)[list(peaks)], np.asarray(fwhm_errors, dtype=float)[list(peaks)]
    if not (np.all(fwhm > 0) and np.all(np.isfinite(fwhm_errors)) and np.all(fwhm_errors > 0)):
        return OrderSeries()
    beta = np.array([integral_breadth(w, eta) for w in fwhm])
    beta_err = beta * fwhm_errors / fwhm
    h = np.asarray(orders, dtype=float)
    q = np.asarray(centres, dtype=float)[list(peaks)]
    q1 = float(np.dot(q, h) / np.dot(h, h))  # (the first order from all of them: q_h = h q₁ by least squares)
    wh, pc = _line(q, beta, beta_err), _line(h * h, beta, beta_err)
    if wh is None or pc is None:
        return OrderSeries()
    weights = 1.0 / beta_err ** 2
    mean = float((weights * beta).sum() / weights.sum())
    spread = float((weights * (beta - mean) ** 2).sum()) / (beta.size - 1)  # (scattered more than the errors: scaled)
    mean_err = math.sqrt(max(1.0, spread) / weights.sum())
    size, size_err = (2.0 * math.pi / mean / 10.0, 2.0 * math.pi / mean / 10.0 * mean_err / mean) if mean > 0 else (
        math.nan, math.nan)
    better, other = (wh, pc) if wh.chi2 <= pc.chi2 else (pc, wh)
    if better.reduced_chi2 > SCATTERED_CHI2:
        verdict = SCATTERED
    elif not wh.grows and not pc.grows:
        verdict = SIZE_ONLY
    elif (len(orders) >= CHOOSE_ORDERS and better.grows
          and (other.chi2 - better.chi2) / max(1.0, better.reduced_chi2) > CHOOSE_CHI2):
        verdict = WILLIAMSON_HALL if better is wh else PARACRYSTAL
    else:
        verdict = BOTH
    return OrderSeries(orders, peaks, q1, tuple(beta.tolist()), tuple(beta_err.tolist()), wh, pc, verdict, size,
                       size_err)


__all__ = ["BOTH", "PARACRYSTAL", "SCATTERED", "SIZE_ONLY", "WILLIAMSON_HALL", "Line", "OrderSeries", "analyse_orders",
           "harmonic_orders", "integral_breadth"]

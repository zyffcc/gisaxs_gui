"""Numbers of an isotropic SAXS curve I(q) that need no particle model (Physics and Methods 6.12).

* ``guinier`` — I(q) = I₀ exp(−q² R_g²/3) on the lowest-q points: a weighted straight line through ln I against q²
  over the widest window of at least ``GUINIER_POINTS`` points that starts within the first ``GUINIER_SKIP`` points,
  ends at q·R_g ≤ ``QRG_MAX``, starts at q·R_g ≤ ``QRG_START`` and shows no curvature (a q⁴ term below
  ``CURVATURE_SIGMA`` of its error). A rise of I towards a peak at low q (interference between particles) leaves R_g
  undetermined.
* ``power_law`` — I = A q^−p + B on the points above the Guinier window (or the upper ``POWER_SHARE`` of log q): the
  Porod exponent p of the interfaces, mass fractals or chains.
* ``peak`` — the most prominent significant local maximum of I(q), or of the Lorentz-corrected I·q²: the repeat
  distance d = 2π/q*. Three or more significant maxima at integer multiples of one q (orders 1:2:3 … of a stack of
  layers, at least two of the orders 2, 3, 4) give d from all of them.
* ``invariant`` — Q = ∫ I q² dq over the measured q (trapezoids), without extrapolation.

q in Å⁻¹; lengths in Å. Each result says why it is not determined, in words the interface shows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

GUINIER_POINTS = 8
"""Fewest points of a Guinier window."""
GUINIER_SKIP = 10
"""A Guinier window starts within this many of the lowest points (the first ones can sit on the beam-stop edge)."""
QRG_MAX = 1.3
"""Highest q·R_g of a Guinier window (globular particles; Guinier & Fournet, 1955)."""
QRG_START = 1.0
"""Highest q·R_g at the start of a window: above it the curve no longer shows the Guinier region."""
CURVATURE_SIGMA = 3.0
"""A q⁴ term of ln I larger than this many standard errors means the window is not a straight line in q²."""
RISE_SIGMA = 3.0
"""A rise of I towards a maximum by more than this many σ at low q is a peak (Guinier not applicable)."""
POWER_SHARE = 0.4
"""Without a Guinier window the power law is fitted over this upper share of the log q range."""
POROD_QRG = 4.0
"""With R_g known, the power law starts at q·R_g = this (the form factor's Porod regime)."""
POWER_DECADES = 0.3
"""Fewest decades of q a power-law window must span."""
POWER_RANGE = (0.5, 6.0)

FEW_POINTS = "too few points"
RISES = "I rises with q up to q = {q} Å⁻¹ (interference between particles, or the edge of the beam stop)"
TOO_LARGE = ("the lowest q is too high for the size: q·R_g ≈ {qrg} at the first points (structures larger than about "
             "{size} nm)")
CURVED = "ln I against q² is curved at low q (a broad size distribution or aggregates)"
NOT_FALLING = "ln I does not fall with q² at low q"
NO_REGION = "no straight low-q region in ln I against q²"
ENDS_BEFORE_POROD = "the curve ends at q·R_g = {end}, before the Porod region (q·R_g ≥ {start}) is wide enough"
SHORT_RANGE = "the high-q range spans less than {decades} decades"
NOT_CONVERGED = "the fit did not converge"
AT_BOUND = "the exponent ended at a bound of the fit"
BACKGROUND = "the constant background dominates the high-q points"
UNCERTAIN = "the exponent is uncertain by ±{error}"
MAXIMUM_IN_RANGE = ("the range q = {low}–{high} Å⁻¹ of the slope holds a peak at q = {q} Å⁻¹ (Bragg peaks, or the "
                    "form-factor oscillations of particles of one size)")
SLOPE_UNSTABLE = "the slope changes too much along the high-q range (the upper half ends at a bound of the fit)"
NO_PEAK = "no peak in I or in I·q²"
PARTICLE_MAXIMUM = "no peak in I; the maximum of I·q² is that of the particles"
"""Why a number is not determined: English templates the interface translates (``reason_values`` fill them)."""
SLOPE_CHANGE = 0.3
"""Exponents of the whole power-law window and of its upper half further apart than this: no single power law."""
FORM_FACTOR_QRG = 3.0
"""A maximum of I at q·R_g at or above this lies where the form factor of the particles oscillates."""
PEAK_SIGMA = 3.0
MAX_ORDER = 8
ORDER_TOLERANCE = 0.015
"""Orders of layers: n·q₁ up to the 8th order, each within 1.5 % (or half a bin) of n·q₁."""
"""A local maximum counts as a peak when it stands this many σ above the lower of the minima on either side."""


@dataclass(frozen=True)
class Guinier:
    ok: bool
    reason: str = ""
    """Why R_g is not determined: an English template (``reason_values`` fill it; ``why`` is the sentence)."""
    rg: float = math.nan
    rg_err: float = math.nan
    i0: float = math.nan
    i0_err: float = math.nan
    q_low: float = math.nan
    q_high: float = math.nan
    points: int = 0
    chi2_red: float = math.nan
    line: tuple = ()
    """``(q², ln I)`` of the fitted window for the Guinier plot."""
    reason_values: dict = field(default_factory=dict)

    @property
    def why(self) -> str:
        return self.reason.format(**self.reason_values)

    def record(self) -> dict:
        return {"ok": self.ok, "reason": self.why, "rg_A": _finite(self.rg), "rg_err_A": _finite(self.rg_err),
                "i0": _finite(self.i0), "i0_err": _finite(self.i0_err), "q_window_inv_A": [_finite(self.q_low),
                _finite(self.q_high)], "qrg": [_finite(self.q_low * self.rg), _finite(self.q_high * self.rg)],
                "points": self.points, "reduced_chi2": _finite(self.chi2_red)}


@dataclass(frozen=True)
class PowerLaw:
    ok: bool
    reason: str = ""
    exponent: float = math.nan
    exponent_err: float = math.nan
    amplitude: float = math.nan
    background: float = math.nan
    q_low: float = math.nan
    q_high: float = math.nan
    points: int = 0
    chi2_red: float = math.nan
    upper_exponent: float = math.nan
    """The exponent fitted over the upper half (in log q) of the window alone: the slope still changing when it
    differs by more than ``SLOPE_CHANGE``."""
    reason_values: dict = field(default_factory=dict)

    @property
    def why(self) -> str:
        return self.reason.format(**self.reason_values)

    @property
    def exponent_range(self) -> Optional[tuple[float, float]]:
        """The exponents of the whole window and of its upper half when they differ by more than ``SLOPE_CHANGE``."""
        if not (math.isfinite(self.exponent) and math.isfinite(self.upper_exponent)):
            return None
        low, high = sorted((self.exponent, self.upper_exponent))
        return (low, high) if high - low > SLOPE_CHANGE else None

    def record(self) -> dict:
        return {"ok": self.ok, "reason": self.why, "exponent": _finite(self.exponent),
                "exponent_err": _finite(self.exponent_err), "upper_half_exponent": _finite(self.upper_exponent),
                "amplitude": _finite(self.amplitude),
                "background": _finite(self.background), "q_window_inv_A": [_finite(self.q_low), _finite(self.q_high)],
                "points": self.points, "reduced_chi2": _finite(self.chi2_red)}


@dataclass(frozen=True)
class Peak:
    ok: bool
    reason: str = ""
    q: float = math.nan
    """The most significant maximum of I(q) (NaN: none)."""
    q_lorentz: float = math.nan
    """The most significant maximum of the Lorentz-corrected I·q² (NaN: none): a stack of layers."""
    significance: float = math.nan
    form_factor: bool = False
    """The maximum of I lies at q·R_g ≥ ``FORM_FACTOR_QRG``: likely an oscillation of the particle form factor."""
    q_err: float = math.nan
    """σ of ``q``: half the local bin spacing for one maximum, the scatter about n·q₁ for orders."""
    orders: tuple = ()
    """The orders n of a stack of layers found at n·q (``q`` is then q₁ fitted to all of them)."""

    @property
    def spacing(self) -> float:
        return 2.0 * math.pi / self.q if self.q > 0 else math.nan

    @property
    def spacing_err(self) -> float:
        return self.spacing * self.q_err / self.q if self.q > 0 and math.isfinite(self.q_err) else math.nan

    @property
    def long_period(self) -> float:
        return 2.0 * math.pi / self.q_lorentz if self.q_lorentz > 0 else math.nan

    def record(self) -> dict:
        return {"ok": self.ok, "reason": self.reason, "q_inv_A": _finite(self.q), "q_err_inv_A": _finite(self.q_err),
                "d_A": _finite(self.spacing), "d_err_A": _finite(self.spacing_err), "orders": list(self.orders),
                "q_lorentz_inv_A": _finite(self.q_lorentz), "long_period_A": _finite(self.long_period),
                "significance_sigma": _finite(self.significance), "form_factor_region": self.form_factor}


@dataclass(frozen=True)
class Invariant:
    value: float
    error: float
    q_low: float
    q_high: float

    def record(self) -> dict:
        return {"value": _finite(self.value), "error": _finite(self.error),
                "q_range_inv_A": [_finite(self.q_low), _finite(self.q_high)], "extrapolated": False}


@dataclass(frozen=True)
class ModelFree:
    guinier: Guinier
    power_law: PowerLaw
    peak: Peak
    invariant: Optional[Invariant]
    points: int = 0
    q_range: tuple = (math.nan, math.nan)
    notes: tuple = field(default_factory=tuple)

    def record(self) -> dict:
        return {"guinier": self.guinier.record(), "power_law": self.power_law.record(), "peak": self.peak.record(),
                "invariant": None if self.invariant is None else self.invariant.record(), "points": self.points,
                "q_range_inv_A": [_finite(v) for v in self.q_range], "unit_q": "1/Å", "unit_length": "Å"}


def _finite(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def clean(q, intensity, sigma=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The usable points sorted by q: finite, q > 0; σ > 0 (σ missing or zero: the scatter of neighbours)."""
    q, intensity = np.asarray(q, dtype=float), np.asarray(intensity, dtype=float)
    sigma = np.full(q.shape, np.nan) if sigma is None else np.asarray(sigma, dtype=float)
    keep = np.isfinite(q) & np.isfinite(intensity) & (q > 0)
    q, intensity, sigma = q[keep], intensity[keep], sigma[keep]
    order = np.argsort(q)
    q, intensity, sigma = q[order], intensity[order], sigma[order]
    bad = ~np.isfinite(sigma) | (sigma <= 0)
    if bad.any():
        scatter = np.abs(np.diff(intensity, prepend=intensity[:1], append=intensity[-1:]))
        local = 0.5 * (scatter[:-1] + scatter[1:]) / math.sqrt(2.0)
        floor = max(float(np.nanmedian(np.abs(intensity))) * 1e-3, 1e-30) if intensity.size else 1e-30
        sigma = np.where(bad, np.maximum(local, floor), sigma)
    return q, intensity, sigma


# -- peaks ---------------------------------------------------------------------------------------------------------

def _smooth(y: np.ndarray) -> tuple[np.ndarray, int]:
    window = max(1, y.size // 100)
    padded = np.pad(y, window, mode="edge")
    return np.convolve(padded, np.ones(2 * window + 1) / (2 * window + 1), mode="valid"), window


def _peaks(y: np.ndarray, s: np.ndarray) -> list[tuple[int, float]]:
    """Interior local maxima of the smoothed ``y`` whose prominence (height above the higher of the lowest points
    between it and a higher maximum on either side) is at least ``PEAK_SIGMA`` σ of the smoothed curve there:
    ``(index, prominence in σ)``, most prominent first."""
    if y.size < 8:
        return []
    smooth, window = _smooth(y)
    indices, properties = find_peaks(smooth, prominence=0.0)
    found = []
    for index, prominence in zip(indices, properties["prominences"]):
        if index < window + 2 or index >= y.size - window - 2:
            continue
        noise = float(np.median(s[max(0, index - window): index + window + 1])) / math.sqrt(2 * window + 1)
        significance = float(prominence) / noise if noise > 0 else 0.0
        if significance >= PEAK_SIGMA:
            found.append((int(index), significance))
    return sorted(found, key=lambda item: -item[1])


def _best_peak(y: np.ndarray, s: np.ndarray) -> tuple[Optional[int], float]:
    """Index of the most prominent significant maximum of ``y`` and its prominence in σ (``_peaks``)."""
    found = _peaks(y, s)
    return found[0] if found else (None, math.nan)


def _half_bin(q: np.ndarray, index: int) -> float:
    low, high = max(0, index - 1), min(q.size - 1, index + 1)
    return 0.5 * float(q[high] - q[low]) / max(1, high - low)


def _orders(q: np.ndarray, y: np.ndarray, s: np.ndarray) -> tuple[tuple, float, float]:
    """The orders of a stack of layers: three or more significant maxima at n·q₁ (n ≤ ``MAX_ORDER``, within
    ``ORDER_TOLERANCE`` of n·q₁ or half a bin), with the first order and at least two of the orders 2–4. Returns
    ``(orders, q₁, σ(q₁))`` from the least-squares line q_n = n·q₁ (``((), nan, nan)`` when there are none)."""
    positions = sorted(_vertex(q, y, index) for index, _significance in _peaks(y, s))
    best: tuple = ((), math.nan, math.nan)
    for first in positions:
        matched: dict[int, float] = {}
        for other in positions:
            n = int(round(other / first))
            if 1 <= n <= MAX_ORDER and abs(other - n * first) <= max(ORDER_TOLERANCE * n * first,
                                                                       _half_bin(q, int(np.searchsorted(q, other)))):
                if n not in matched or abs(other - n * first) < abs(matched[n] - n * first):
                    matched[n] = other
        if 1 not in matched or len(matched) < 3 or len({2, 3, 4} & set(matched)) < 2:
            continue
        orders = np.array(sorted(matched), dtype=float)
        at = np.array([matched[int(n)] for n in orders])
        q1 = float(np.sum(orders * at) / np.sum(orders ** 2))
        scatter = math.sqrt(float(np.sum((at - orders * q1) ** 2)) / max(1, orders.size - 1) / float(np.sum(orders ** 2)))
        floor = _half_bin(q, int(np.searchsorted(q, q1))) / math.sqrt(float(np.sum(orders ** 2)))
        if len(orders) > len(best[0]):
            best = (tuple(int(n) for n in orders), q1, max(scatter, floor))
    return best


def peak(q, intensity, sigma=None) -> Peak:
    """The most prominent maximum of I(q) and of I·q², or the orders of a stack of layers (module docstring)."""
    q, y, s = clean(q, intensity, sigma)
    if q.size < 8:
        return Peak(False, FEW_POINTS)
    index, significance = _best_peak(y, s)
    lorentz, _ = _best_peak(y * q ** 2, s * q ** 2)
    if index is None and lorentz is None:
        return Peak(False, NO_PEAK)
    orders, q1, q1_err = _orders(q, y, s)
    if orders:
        return Peak(True, "", q1, math.nan, significance, q_err=q1_err, orders=orders)
    position = _vertex(q, y, index)
    return Peak(True, "", position, _vertex(q, y * q ** 2, lorentz), significance,
                q_err=_half_bin(q, index) if index is not None else math.nan)


def _vertex(q: np.ndarray, y: np.ndarray, index: Optional[int]) -> float:
    """q of a maximum found on the smoothed curve, refined on the measured points: the highest point within the
    smoothing window, then the vertex of the parabola through it and its two neighbours."""
    if index is None:
        return math.nan
    window = max(1, y.size // 100)
    low, high = max(1, index - window), min(y.size - 1, index + window + 1)
    top = low + int(np.argmax(y[low:high]))
    if top <= 0 or top >= y.size - 1:
        return float(q[index])
    x0, x1, x2 = q[top - 1: top + 2]
    y0, y1, y2 = y[top - 1: top + 2]
    denominator = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denominator
    b = (x2 ** 2 * (y0 - y1) + x1 ** 2 * (y2 - y0) + x0 ** 2 * (y1 - y2)) / denominator
    if not a < 0:
        return float(q[top])
    vertex = -b / (2 * a)
    return float(vertex) if x0 <= vertex <= x2 else float(q[top])


# -- Guinier --------------------------------------------------------------------------------------------------------

def _line(x, y, w, *, quadratic=False):
    columns = [np.ones_like(x), x] + ([x ** 2] if quadratic else [])
    design = np.column_stack(columns) * w[:, None]
    target = y * w
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coef
    dof = max(1, x.size - len(columns))
    chi2 = float(residual @ residual) / dof
    try:
        cov = np.linalg.inv(design.T @ design) * max(1.0, chi2)
    except np.linalg.LinAlgError:
        cov = np.full((len(columns), len(columns)), np.nan)
    return coef, cov, chi2


def _rise(q: np.ndarray, y: np.ndarray, s: np.ndarray) -> Optional[int]:
    """Index of the highest point of the low-q third when it stands ``RISE_SIGMA`` above the first points: I rises
    with q (interference between particles, or the edge of the beam stop)."""
    low = max(GUINIER_POINTS + GUINIER_SKIP, q.size // 3)
    smooth, window = _smooth(y[:low])
    width = 2 * window + 1
    top = int(np.argmax(smooth))
    if top < max(3, width):
        return None
    head = float(np.mean(y[:width]))
    noise_head = math.sqrt(float(np.sum(np.square(s[:width])))) / width
    noise_top = float(np.median(s[max(0, top - window): top + window + 1])) / math.sqrt(width)
    rise = smooth[top] - head
    return top if rise > RISE_SIGMA * math.hypot(noise_head, noise_top) else None


def _stops(start: int, size: int) -> np.ndarray:
    """Window ends to try from ``start``: every length up to 40 points, then about 60 lengths spaced by ratio."""
    longest = size - start
    lengths = np.unique(np.concatenate([np.arange(GUINIER_POINTS, 41),
                                        np.geomspace(GUINIER_POINTS, max(GUINIER_POINTS, longest), 60).round()]))
    return (start + lengths[lengths <= longest]).astype(int)


def guinier(q, intensity, sigma=None) -> Guinier:
    """R_g and I₀ from the widest valid low-q window (module docstring); the reason when there is none."""
    q, y, s = clean(q, intensity, sigma)
    if q.size < GUINIER_POINTS + 2:
        return Guinier(False, FEW_POINTS)
    top = _rise(q, y, s)
    if top is not None:
        return Guinier(False, RISES, reason_values={"q": f"{q[top]:.3g}"})
    positive = y > 0
    best: Optional[Guinier] = None
    first_fit: Optional[float] = None
    curved = rising = False
    for start in range(min(GUINIER_SKIP, q.size - GUINIER_POINTS + 1)):
        for stop in _stops(start, q.size):
            part = slice(start, stop)
            if not positive[part].all():
                break
            x, ln, weight = q[part] ** 2, np.log(y[part]), y[part] / s[part]
            coef, cov, chi2 = _line(x, ln, weight)
            slope = coef[1]
            if not slope < 0:
                rising = rising or stop == start + GUINIER_POINTS
                continue
            rg = math.sqrt(-3.0 * slope)
            rg_err = 1.5 * math.sqrt(max(cov[1, 1], 0.0)) / rg
            if first_fit is None and rg_err < 0.3 * rg:
                first_fit = float(q[start]) * rg
            if q[stop - 1] * (rg - 3.0 * rg_err) > QRG_MAX:
                break
            if q[stop - 1] * rg > QRG_MAX or q[start] * rg > QRG_START:
                continue
            quad, quad_cov, _ = _line(x, ln, weight, quadratic=True)
            if abs(quad[2]) > CURVATURE_SIGMA * math.sqrt(max(quad_cov[2, 2], 0.0)):
                curved = True
                continue
            n = stop - start
            if best is None or n > best.points or (n == best.points and q[start] < best.q_low):
                i0 = math.exp(coef[0])
                best = Guinier(True, "", rg, rg_err, i0, i0 * math.sqrt(max(cov[0, 0], 0.0)), float(q[start]),
                               float(q[stop - 1]), n, chi2, (x, coef[0] + coef[1] * x))
    if best is not None:
        return best
    if first_fit is not None and first_fit > QRG_START:
        return Guinier(False, TOO_LARGE, reason_values={"qrg": f"{first_fit:.2g}", "size": f"{QRG_MAX / q[0] / 10.0:.3g}"})
    if curved:
        return Guinier(False, CURVED)
    if rising:
        return Guinier(False, NOT_FALLING)
    return Guinier(False, NO_REGION)


# -- power law -----------------------------------------------------------------------------------------------------

def power_law(q, intensity, sigma=None, *, rg: Optional[float] = None) -> PowerLaw:
    """I = A q^−p + B over the high-q points: from q·R_g = ``POROD_QRG`` when ``rg`` is known, else over the upper
    ``POWER_SHARE`` of log q."""
    q, y, s = clean(q, intensity, sigma)
    if q.size < 8:
        return PowerLaw(False, FEW_POINTS)
    log_q = np.log10(q)
    start = log_q[-1] - POWER_SHARE * (log_q[-1] - log_q[0])
    if rg is not None and math.isfinite(rg) and rg > 0:
        start = math.log10(POROD_QRG / rg)
        if q[-1] * rg < POROD_QRG * 10 ** POWER_DECADES:
            return PowerLaw(False, ENDS_BEFORE_POROD, reason_values={"start": f"{POROD_QRG:g}",
                                                                    "end": f"{q[-1] * rg:.2g}"})
    keep = log_q >= start
    if int(keep.sum()) < 8 or log_q[-1] - log_q[keep][0] < POWER_DECADES:
        return PowerLaw(False, SHORT_RANGE, reason_values={"decades": f"{POWER_DECADES:g}"})
    x, yy, ss = q[keep], y[keep], s[keep]
    fit, err, chi2 = _power_fit(x, yy, ss)
    amplitude, exponent, background = math.exp(fit.x[0]), float(fit.x[1]), float(fit.x[2])
    upper = np.log10(x) >= 0.5 * (np.log10(x[0]) + np.log10(x[-1]))
    upper_fit = _power_fit(x[upper], yy[upper], ss[upper]) if int(upper.sum()) >= 8 else None
    law = amplitude * x ** (-exponent)
    result = dict(exponent=exponent, exponent_err=err, amplitude=amplitude, background=background,
                  q_low=float(x[0]), q_high=float(x[-1]), points=int(x.size), chi2_red=chi2,
                  upper_exponent=float(upper_fit[0].x[1]) if upper_fit is not None and upper_fit[0].success
                  else math.nan)
    if not fit.success or not math.isfinite(err):
        return PowerLaw(False, NOT_CONVERGED, **result)
    if any(abs(exponent - bound) < 0.05 for bound in POWER_RANGE):
        return PowerLaw(False, AT_BOUND, **result)
    inside, _significance = _best_peak(yy, ss)
    if inside is not None:
        return PowerLaw(False, MAXIMUM_IN_RANGE, **result, reason_values={
            "q": f"{x[inside]:.3g}", "low": f"{x[0]:.3g}", "high": f"{x[-1]:.3g}"})
    if any(abs(result["upper_exponent"] - bound) < 0.05 for bound in POWER_RANGE):
        return PowerLaw(False, SLOPE_UNSTABLE, **result)
    half = x <= math.sqrt(x[0] * x[-1])
    if not np.all(law[half] > 2.0 * abs(background)):
        return PowerLaw(False, BACKGROUND, **result)
    if err > 0.5:
        return PowerLaw(False, UNCERTAIN, **result, reason_values={"error": f"{err:.2g}"})
    return PowerLaw(True, "", **result)


def _power_fit(x: np.ndarray, y: np.ndarray, s: np.ndarray):
    """``(least-squares result, σ of p, χ²_red)`` of I = A q^−p + B (parameters ln A, p, B)."""
    slope = np.polyfit(np.log(x[y > 0]), np.log(y[y > 0]), 1)[0] if (y > 0).sum() >= 3 else -3.0
    p0 = float(np.clip(-slope, POWER_RANGE[0] + 0.1, POWER_RANGE[1] - 0.1))
    a0 = max(float(np.median(np.abs(y) * x ** p0)), 1e-30)

    def residuals(v):
        return (math.exp(v[0]) * x ** (-v[1]) + v[2] - y) / s

    fit = least_squares(residuals, [math.log(a0), p0, 0.0], bounds=([-np.inf, POWER_RANGE[0], -np.inf],
                        [np.inf, POWER_RANGE[1], np.inf]), x_scale="jac")
    chi2 = float(fit.fun @ fit.fun) / max(1, x.size - 3)
    try:
        err = math.sqrt(max(np.linalg.inv(fit.jac.T @ fit.jac)[1, 1] * max(1.0, chi2), 0.0))
    except np.linalg.LinAlgError:
        err = math.nan
    return fit, err, chi2


POWER_WORDS = (
    (4.3, "above 4: interfaces graded rather than sharp"),
    (3.7, "near 4 (Porod): smooth, sharp interfaces"),
    (3.0, "between 3 and 4: rough interfaces (surface fractal, D_s = 6 − p)"),
    (2.2, "between 2 and 3: a branched network or mass fractal (D_m = p)"),
    (1.6, "near 2: Gaussian chains or thin sheets"),
    (1.2, "between 1 and 2: open networks or chains"),
    (0.0, "near 1: thin rods"),
)
"""What a Porod exponent p usually means (Hammouda, J. Appl. Cryst. 43, 716 (2010)); the lower ends."""


def power_words(exponent: float) -> str:
    return next(text for low, text in POWER_WORDS if exponent >= low)


# -- invariant -----------------------------------------------------------------------------------------------------

def invariant(q, intensity, sigma=None) -> Optional[Invariant]:
    """Q = ∫ I q² dq over the measured q by trapezoids (no extrapolation), with σ propagated."""
    q, y, s = clean(q, intensity, sigma)
    if q.size < 3:
        return None
    dq = np.diff(q)
    weights = np.zeros_like(q)
    weights[:-1] += 0.5 * dq
    weights[1:] += 0.5 * dq
    terms = weights * q ** 2
    return Invariant(float(np.sum(terms * y)), float(math.sqrt(np.sum((terms * s) ** 2))), float(q[0]), float(q[-1]))


def model_free(q, intensity, sigma=None) -> ModelFree:
    """All four for one isotropic curve."""
    cq, cy, cs = clean(q, intensity, sigma)
    found = guinier(cq, cy, cs)
    law = power_law(cq, cy, cs, rg=found.rg if found.ok else None)
    maximum = peak(cq, cy, cs)
    if found.ok:  # particles: a maximum of I·q² beyond the Guinier region is theirs (Kratky), not a long period
        lorentz = maximum.q_lorentz if maximum.q_lorentz * found.rg < 1.0 else math.nan
        maximum = replace(maximum, q_lorentz=lorentz,
                          form_factor=not maximum.orders and maximum.q * found.rg >= FORM_FACTOR_QRG)
        if not math.isfinite(maximum.q) and not math.isfinite(lorentz):
            maximum = replace(maximum, ok=False, reason=PARTICLE_MAXIMUM)
    return ModelFree(found, law, maximum, invariant(cq, cy, cs), int(cq.size),
                     (float(cq[0]), float(cq[-1])) if cq.size else (math.nan, math.nan))


__all__ = ["CURVATURE_SIGMA", "FORM_FACTOR_QRG", "GUINIER_POINTS", "Guinier", "Invariant", "ModelFree", "POROD_QRG",
           "Peak", "PowerLaw", "QRG_MAX", "QRG_START", "clean", "guinier", "invariant", "model_free", "peak", "power_law",
           "power_words"]

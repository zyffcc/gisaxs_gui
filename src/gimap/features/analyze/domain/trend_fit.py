"""A model fitted to the trend of one parameter along a series (Physics and Methods 11.21).

Four models, each fitted to the points between ``x_from`` and ``x_to``:

    line            y = a + b x
    exponential     y = y∞ + (y₀ − y∞) exp(−(x − x₁)/τ)                    x₁: the first x fitted
    Avrami (JMAK)   y = y_a + (y_b − y_a) X,  X = 1 − exp(−ln 2 · ((x − t₀)/t½)ⁿ) for x > t₀, else 0
    power law       y = A (x − x₀)^β                                       points with x ≤ x₀ left out

Each point is weighted by 1/σ² when every point fitted has an error above 0; otherwise the fit is unweighted and the
covariance is taken from the scatter of the residuals. The covariance of a weighted fit is scaled by max(1, χ²_ν).
Avrami's t₀ and the power law's x₀ are given, not fitted (they trade off with n and β); t½ rather than the rate
k = ln 2 / t½ⁿ is fitted, the two being far less correlated. What the points cannot settle is refused with the
reason (``why``), and what may mislead is noted beside the numbers (``notes``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

LINE, EXPONENTIAL, AVRAMI, POWER_LAW = "line", "exponential", "avrami", "power law"
MODELS = (LINE, EXPONENTIAL, AVRAMI, POWER_LAW)
PARAMETERS = {LINE: ("a", "b"), EXPONENTIAL: ("y0", "y_inf", "tau"), AVRAMI: ("y_a", "y_b", "t_half", "n"),
              POWER_LAW: ("A", "beta")}
MIN_POINTS = 6
"""At least this many points, and three more than the model's parameters."""
CHI2_NOTE = 5.0
"""Above this χ²_ν the residuals exceed the points' errors: said beside the numbers."""
CHI2_TIGHT = 0.2
"""Below this χ²_ν the points scatter about the model much less than their errors: said beside the numbers (the
errors given rest on the points' errors, which the covariance is not scaled down to)."""
R2_MIN = 0.5
"""A curved model that explains less than half of the scatter (weighted R²) does not describe the trend."""
N_BOUNDS = (0.25, 6.0)
N_USUAL = (0.5, 4.5)
PLATEAU = 0.85
"""Avrami: X at the last point fitted below this: the end of the transformation is not in the data."""
FIRST_STEP = 0.25
"""Avrami: X at the first point after t₀ above this: the start of the transformation is not in the data."""
STEP_SIGMAS = 5.0
FLAT = (0.05, 0.58)
"""Avrami: points after t₀ within 5 % of the step from y_a for longer than 0.58 t½: a delay (a JMAK curve without one,
n ≤ 4, passes 5 % by 0.52 t½)."""
ORIGIN_SIGMAS = 2.0
"""Avrami refitted with t₀ free: a t₀ more than this many σ (and more than one step between points) from the one
entered is said with the n and t½ it gives."""
TAU_SPAN = (0.3, 2.0)
"""Exponential: τ below 0.3 of the smallest step between points, or above twice the span fitted (or with an error
above half its value): the points cannot tell the approach from a jump or from a straight line."""
POWER_SPAN = 2.0
"""Power law: (x_max − x₀)/(x_min − x₀) at least this."""

# reasons (``why``) and notes: codes; the page words them
FEW, FEW_X, NOT_CONVERGED, AT_BOUND, POOR = "few", "few x", "not converged", "at bound", "poor"
NO_PLATEAU, JUMP, NO_STEP = "no plateau", "jump", "no step"
TAU_LONG, TAU_SHORT = "tau long", "tau short"
NONPOSITIVE, SHORT_RANGE = "nonpositive", "short range"
CHI2, N_UNUSUAL, DELAY, UNWEIGHTED, ORIGIN = "chi2", "n unusual", "delay", "unweighted", "origin"
TIGHT = "tight"
PHYSICAL_BOUNDS = ("n", "beta")
"""Parameters whose limits are physical: stopping at one is a refusal. The others' limits only keep the solver in
range (A > 0, τ and t½ within 10⁻⁹–10³ of the span)."""


@dataclass(frozen=True)
class TrendFit:
    """The fit of ``model`` to a trend: ``ok`` false with ``why`` when refused (``parameters`` may still hold the
    values found, for the record); ``parameters`` name → (value, 1σ); ``origin``: Avrami's t₀ or the power law's
    x₀; ``skipped``: points left out (x ≤ x₀ of a power law); ``curve``: the model drawn over the range fitted."""

    model: str
    ok: bool
    why: str = ""
    parameters: dict = field(default_factory=dict)
    chi2r: float = math.nan
    r2: float = math.nan
    weighted: bool = False
    points: int = 0
    skipped: int = 0
    x_range: tuple[float, float] = (math.nan, math.nan)
    origin: float = math.nan
    notes: tuple[str, ...] = ()
    curve: tuple = (np.empty(0), np.empty(0))
    covariance: Optional[np.ndarray] = None
    free_origin: dict = field(default_factory=dict)
    """Avrami refitted with t₀ free (when that refit is valid): name → (value, 1σ) of t0, n and t_half; the note
    ``ORIGIN`` says its t₀ differs from the one entered."""

    def value(self, name: str) -> float:
        return float(self.parameters.get(name, (math.nan, math.nan))[0])

    def error(self, name: str) -> float:
        return float(self.parameters.get(name, (math.nan, math.nan))[1])

    def record(self) -> dict:
        return {"model": self.model, "ok": self.ok, "why": self.why or None,
                "parameters": {name: {"value": value, "error": error}
                               for name, (value, error) in self.parameters.items()},
                "chi2_reduced": self.chi2r, "r2_weighted": self.r2, "weighted": self.weighted, "points": self.points,
                "skipped": self.skipped, "x_range": list(self.x_range), "origin": self.origin,
                "notes": list(self.notes),
                "free_origin": {name: {"value": value, "error": error}
                                for name, (value, error) in self.free_origin.items()} or None}


def model_values(model: str, x, parameters: dict, origin: float = math.nan, first: float = math.nan) -> np.ndarray:
    """The model at ``x`` (``first``: the exponential's x₁)."""
    x = np.asarray(x, dtype=float)
    p = {name: value for name, (value, _error) in parameters.items()}
    if model == LINE:
        return p["a"] + p["b"] * x
    if model == EXPONENTIAL:
        return p["y_inf"] + (p["y0"] - p["y_inf"]) * np.exp(-(x - first) / p["tau"])
    if model == AVRAMI:
        return p["y_a"] + (p["y_b"] - p["y_a"]) * _transformed(x, origin, p["t_half"], p["n"])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(x > origin, p["A"] * np.abs(x - origin) ** p["beta"], np.nan)


def transformed_fraction(fit: "TrendFit", x) -> np.ndarray:
    """Avrami's X at ``x`` for a fit (NaN for another model)."""
    if fit.model != AVRAMI:
        return np.full(np.shape(x), math.nan)
    return _transformed(x, fit.origin, fit.value("t_half"), fit.value("n"))


def _transformed(x, t0: float, t_half: float, n: float) -> np.ndarray:
    after = np.clip(np.asarray(x, dtype=float) - t0, 0.0, None)
    return 1.0 - np.exp(-math.log(2.0) * (after / t_half) ** n)


def _function(model: str, origin: float, first: float):
    if model == EXPONENTIAL:
        return lambda x, y0, y_inf, tau: y_inf + (y0 - y_inf) * np.exp(-(x - first) / tau)
    if model == AVRAMI:
        return lambda x, y_a, y_b, t_half, n: y_a + (y_b - y_a) * _transformed(x, origin, t_half, n)
    return lambda x, amplitude, beta: amplitude * (x - origin) ** beta


def _solve(function, x, y, weight, starts, lower, upper):
    """The best of the least-squares fits from ``starts``: (parameters, Jacobian, residuals, converged)."""
    best = None
    with np.errstate(invalid="ignore"):  # (±inf bounds stay ±inf)
        inner_low = np.where(np.isfinite(lower), lower + 1e-9 * np.abs(lower) + 1e-300, -np.inf)
        inner_high = np.where(np.isfinite(upper), upper - 1e-9 * np.abs(upper), np.inf)
    for start in starts:
        start = np.minimum(np.maximum(np.asarray(start, dtype=float), inner_low), inner_high)
        try:
            found = least_squares(lambda p: (function(x, *p) - y) * weight, start, bounds=(lower, upper),
                                  x_scale="jac", max_nfev=4000)
        except (ValueError, FloatingPointError):
            continue
        if not np.all(np.isfinite(found.fun)):
            continue
        if best is None or found.cost < best.cost:
            best = found
    if best is None:
        return None
    return best.x, best.jac, best.fun, bool(best.success)


def _at_bound(names, values, lower, upper) -> bool:
    """A parameter at a limit: within 10⁻⁶ of the width of a physical range (n, β), or within 0.1 % of a limit that
    only keeps the solver in range."""
    for name, value, low, high in zip(names, values, lower, upper):
        if name in PHYSICAL_BOUNDS and math.isfinite(low) and math.isfinite(high):
            if min(value - low, high - value) <= 1e-6 * (high - low):
                return True
        elif (math.isfinite(low) and value - low <= 1e-3 * abs(low)) or (
                math.isfinite(high) and high - value <= 1e-3 * abs(high)):
            return True
    return False


def fit_trend(model: str, x, y, sigma=None, *, x_from: float = -math.inf, x_to: float = math.inf,
              origin: Optional[float] = None) -> TrendFit:
    """Fit ``model`` to the finite points with ``x_from ≤ x ≤ x_to``. ``origin``: Avrami's t₀ (default: the first x
    fitted) or the power law's x₀ (default 0)."""
    if model not in MODELS:
        raise ValueError(f"Unknown trend model {model!r}; expected one of {MODELS}.")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    sigma = np.full(x.shape, math.nan) if sigma is None else np.asarray(sigma, dtype=float)
    low, high = (min(x_from, x_to), max(x_from, x_to))
    inside = np.isfinite(x) & np.isfinite(y) & (x >= low) & (x <= high)
    order = np.argsort(x[inside], kind="stable")
    x, y, sigma = x[inside][order], y[inside][order], sigma[inside][order]
    skipped = 0
    if model == AVRAMI:
        origin = float(x[0]) if origin is None and x.size else float(origin if origin is not None else math.nan)
    elif model == POWER_LAW:
        origin = 0.0 if origin is None else float(origin)
        after = x > origin
        skipped = int(np.count_nonzero(~after))
        x, y, sigma = x[after], y[after], sigma[after]
    else:
        origin = math.nan
    names = PARAMETERS[model]
    span = (float(x[0]), float(x[-1])) if x.size else (math.nan, math.nan)
    base = {"model": model, "points": int(x.size), "skipped": skipped, "x_range": span, "origin": origin}
    if x.size < max(MIN_POINTS, len(names) + 3):
        return TrendFit(ok=False, why=FEW, **base)
    if np.unique(x).size < len(names) + 1:
        return TrendFit(ok=False, why=FEW_X, **base)  # (frames at one temperature, against temperature)
    weighted = bool(np.all(np.isfinite(sigma) & (sigma > 0)))
    weight = 1.0 / sigma if weighted else np.ones_like(y)
    if model == POWER_LAW:
        if np.any(y <= 0):
            return TrendFit(ok=False, why=NONPOSITIVE, weighted=weighted, **base)
        if (x[-1] - origin) / (x[0] - origin) < POWER_SPAN:
            return TrendFit(ok=False, why=SHORT_RANGE, weighted=weighted, **base)
    if model == LINE:  # (about the mean x, then moved to x = 0: large offsets keep JᵀJ well conditioned)
        centre = float(np.mean(x))
        design = np.column_stack([np.ones_like(x), x - centre]) * weight[:, None]
        values, *_ = np.linalg.lstsq(design, y * weight, rcond=None)
        residuals, converged = design @ values - y * weight, True
        transform = np.array([[1.0, -centre], [0.0, 1.0]])  # (a, b) = transform @ (a at the mean x, b)
        values, jacobian = transform @ values, design
        lower = upper = np.full(2, math.nan)
    else:
        solved = _start_and_solve(model, x, y, weight, origin)
        if solved is None:
            return TrendFit(ok=False, why=NOT_CONVERGED, weighted=weighted, **base)
        values, jacobian, residuals, converged, lower, upper = solved
        transform = np.eye(len(names))
    dof = x.size - len(names)
    chi2 = float(np.sum(residuals ** 2))
    chi2r = chi2 / dof
    try:
        covariance = transform @ np.linalg.inv(jacobian.T @ jacobian) @ transform.T
    except np.linalg.LinAlgError:
        covariance = np.full((len(names), len(names)), math.nan)
    covariance = covariance * (max(1.0, chi2r) if weighted else chi2r)
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    parameters = {name: (float(value), float(error)) for name, value, error in zip(names, values, errors)}
    if not np.all(np.isfinite(errors)):
        return TrendFit(ok=False, why=NOT_CONVERGED, weighted=weighted, parameters=parameters, **base)
    mean = np.sum(weight ** 2 * y) / np.sum(weight ** 2)
    total = float(np.sum((weight * (y - mean)) ** 2))
    r2 = 1.0 - chi2 / total if total > 0 else math.nan
    notes = [] if weighted else [UNWEIGHTED]
    if weighted and chi2r > CHI2_NOTE:
        notes.append(CHI2)
    elif weighted and chi2r < CHI2_TIGHT:
        notes.append(TIGHT)
    grid = np.linspace(x[0], x[-1], 240)
    curve = (grid, model_values(model, grid, parameters, origin, float(x[0])))
    result = {**base, "parameters": parameters, "chi2r": chi2r if weighted else math.nan, "r2": r2,
              "weighted": weighted, "curve": curve, "covariance": covariance}
    why, free = "", {}
    if model == AVRAMI:
        free, differs = _free_origin(x, y, weight, parameters, origin, weighted, chi2)
        if differs:
            notes.append(ORIGIN)  # (also the likely reason when n stops at its limit)
        elif not free and _delayed(x, y, parameters, origin):
            notes.append(DELAY)
    if not converged:
        why = NOT_CONVERGED
    elif model == EXPONENTIAL:
        tau, steps = parameters["tau"], np.diff(x)
        smallest = float(np.min(steps[steps > 0])) if np.any(steps > 0) else math.nan
        if tau[0] > TAU_SPAN[1] * (x[-1] - x[0]) or not (tau[1] <= 0.5 * tau[0]) or values[2] >= upper[2] * 0.999:
            why = TAU_LONG
        elif tau[0] < TAU_SPAN[0] * smallest:
            why = TAU_SHORT
        elif _at_bound(names, values, lower, upper):
            why = AT_BOUND
        elif not (r2 >= R2_MIN):
            why = POOR
    elif model != LINE and _at_bound(names, values, lower, upper):
        why = AT_BOUND
    elif model != LINE and not (r2 >= R2_MIN):
        why = POOR
    elif model == AVRAMI:
        why = _avrami_why(x, parameters, covariance, origin, notes)
    return TrendFit(ok=not why, why=why, notes=tuple(notes), free_origin=free, **result)


def _free_origin(x, y, weight, parameters, origin, weighted: bool, chi2_fixed: float) -> tuple[dict, bool]:
    """Avrami refitted with t₀ free between half the span before the first point and the half time of the fit:
    ((value, 1σ) of t0, n and t_half, whether its t₀ lies more than ``ORIGIN_SIGMAS`` σ and the median step between
    points from ``origin``) when the refit converges inside its limits, fits no worse than ``chi2_fixed`` and passes
    Avrami's own checks (R², plateau, step); ``({}, False)`` otherwise. Its covariance is scaled by its own χ²_ν."""
    if np.unique(x).size <= 6:
        return {}, False
    span = float(x[-1] - x[0]) or 1.0
    t_half, n = parameters["t_half"][0], parameters["n"][0]
    low, high = float(x[0]) - 0.5 * span, origin + t_half
    if not high > low:
        return {}, False
    function = lambda t, y_a, y_b, half, order, t0: y_a + (y_b - y_a) * _transformed(t, t0, half, order)  # noqa: E731
    lower = np.array([-np.inf, -np.inf, 1e-6 * span, N_BOUNDS[0], low])
    upper = np.array([np.inf, np.inf, 1e2 * span, N_BOUNDS[1], high])
    starts = [(parameters["y_a"][0], parameters["y_b"][0], max(t_half - (t0 - origin), 1e-3 * span), order, t0)
              for t0 in (origin, origin + 0.25 * t_half, origin + 0.5 * t_half) for order in (n, 2.0)]
    solved = _solve(function, x, y, weight, starts, lower, upper)
    if solved is None:
        return {}, False
    values, jacobian, residuals, converged = solved
    chi2 = float(np.sum(residuals ** 2))
    chi2r = chi2 / (x.size - 5)
    try:
        covariance = np.linalg.inv(jacobian.T @ jacobian) * (max(1.0, chi2r) if weighted else chi2r)
    except np.linalg.LinAlgError:
        return {}, False
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    steps = np.diff(x)
    step = float(np.median(steps[steps > 0])) if np.any(steps > 0) else 0.0
    names = ("y_a", "y_b", "t_half", "n", "t0")
    shift = abs(values[4] - origin)
    mean = np.sum(weight ** 2 * y) / np.sum(weight ** 2)
    total = float(np.sum((weight * (y - mean)) ** 2))
    step_error = math.sqrt(max(covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1], 0.0))
    if (not converged or not np.all(np.isfinite(errors)) or _at_bound(names, values, lower, upper)
            or not chi2 <= chi2_fixed * (1 + 1e-9) or not (total > 0 and 1.0 - chi2 / total >= R2_MIN)
            or _transformed(x[-1:], values[4], values[2], values[3])[0] < PLATEAU
            or not abs(values[1] - values[0]) >= STEP_SIGMAS * step_error
            or _jumps(x, values[4], values[2], values[3])):
        return {}, False
    found = {"t0": (float(values[4]), float(errors[4])), "n": (float(values[3]), float(errors[3])),
             "t_half": (float(values[2]), float(errors[2]))}
    return found, bool(shift > ORIGIN_SIGMAS * errors[4] and shift > step)


def _start_and_solve(model, x, y, weight, origin):
    span = float(x[-1] - x[0]) or 1.0
    function = _function(model, origin, float(x[0]))
    if model == EXPONENTIAL:
        lower = np.array([-np.inf, -np.inf, 1e-9 * span])
        upper = np.array([np.inf, np.inf, 1e3 * span])
        starts = [(y[0], y[-1], span * f) for f in (0.05, 0.2, 0.5, 1.0)]
    elif model == AVRAMI:
        lead, tail = np.mean(y[:2]), np.mean(y[-2:])
        half = 0.5 * (lead + tail)
        crossing = np.flatnonzero((x > origin) & ((y - half) * np.sign(tail - lead) >= 0))
        t_half = float(x[crossing[0]] - origin) if crossing.size else 0.5 * float(x[-1] - origin)
        t_half = t_half if t_half > 0 else 0.5 * span
        lower = np.array([-np.inf, -np.inf, 1e-6 * span, N_BOUNDS[0]])
        upper = np.array([np.inf, np.inf, 1e2 * span, N_BOUNDS[1]])
        starts = [(lead, tail, t_half, n) for n in (1.0, 2.0, 3.0)]
    else:
        slope, intercept = np.polyfit(np.log(x - origin), np.log(y), 1)
        lower = np.array([1e-300, -10.0])
        upper = np.array([np.inf, 10.0])
        starts = [(math.exp(max(-600.0, min(600.0, intercept))), slope)]
    solved = _solve(function, x, y, weight, starts, lower, upper)
    if solved is None:
        return None
    return (*solved, lower, upper)


def _delayed(x, y, parameters, origin) -> bool:
    """Whether the points right after t₀ stay within 5 % of the step from y_a for longer than 0.58 t½ (growth began
    later than t₀)."""
    y_a, y_b = parameters["y_a"][0], parameters["y_b"][0]
    after = x > origin
    flat = after & (np.abs(y - y_a) < FLAT[0] * abs(y_b - y_a))
    leading = None  # the last of the flat points right after t₀
    for index in np.flatnonzero(after):
        if not flat[index]:
            break
        leading = index
    return leading is not None and (x[leading] - origin) > FLAT[1] * parameters["t_half"][0]


def _avrami_why(x, parameters, covariance, origin, notes) -> str:
    t_half, n = parameters["t_half"][0], parameters["n"][0]
    fraction = _transformed(x, origin, t_half, n)
    if fraction[-1] < PLATEAU:
        return NO_PLATEAU
    if _jumps(x, origin, t_half, n):
        return JUMP
    step = parameters["y_b"][0] - parameters["y_a"][0]
    variance = covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1]
    if not (abs(step) >= STEP_SIGMAS * math.sqrt(max(variance, 0.0))):
        return NO_STEP
    if not N_USUAL[0] <= n <= N_USUAL[1]:
        notes.append(N_UNUSUAL)
    return ""


def _jumps(x, origin, t_half, n) -> bool:
    """More than 25 % transformed at the first point after t₀, or fewer than two points between 10 and 90 %: the
    transformation is not resolved by the frames."""
    fraction = _transformed(x, origin, t_half, n)
    after = np.flatnonzero(x > origin)
    return bool(after.size == 0 or fraction[after[0]] > FIRST_STEP
                or np.count_nonzero((fraction > 0.1) & (fraction < 0.9)) < 2)


def avrami_rate(fit: TrendFit) -> tuple[float, float]:
    """k = ln 2 / t½ⁿ (in x-units⁻ⁿ) and its 1σ from the (t½, n) covariance."""
    t_half, n = fit.value("t_half"), fit.value("n")
    if not (t_half > 0 and math.isfinite(n)):
        return math.nan, math.nan
    k = math.log(2.0) / t_half ** n
    if fit.covariance is None:
        return k, math.nan
    c = fit.covariance
    variance = ((n / t_half) ** 2 * c[2, 2] + math.log(t_half) ** 2 * c[3, 3]
                + 2.0 * n * math.log(t_half) / t_half * c[2, 3])
    return k, k * math.sqrt(max(variance, 0.0))


__all__ = ["AVRAMI", "AT_BOUND", "CHI2", "CHI2_TIGHT", "DELAY", "EXPONENTIAL", "FEW", "FEW_X", "JUMP", "LINE", "MODELS",
           "NONPOSITIVE",
           "NOT_CONVERGED", "NO_PLATEAU", "NO_STEP", "N_UNUSUAL", "PARAMETERS", "POOR", "POWER_LAW", "SHORT_RANGE",
           "TAU_LONG", "TAU_SHORT", "TIGHT", "UNWEIGHTED", "ORIGIN", "TrendFit", "avrami_rate", "fit_trend",
           "model_values",
           "transformed_fraction"]

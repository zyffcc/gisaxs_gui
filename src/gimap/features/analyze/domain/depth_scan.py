"""Where in a film a reflection comes from, from frames at several incidence angles (Physics and Methods 11.16).

Below the critical angle the incident wave reaches only a few nanometres into the film; above it, the depth grows
with αi until absorption limits it. The intensity penetration depth of the incident wave in a film of index
n = 1 − δ + iβ is

    Λ(αi) = 1 / (2 k Im √(sin²αi − 2δ + 2iβ)),        k = 2π/λ.

The area of a peak also depends on the beam, the footprint and |t(αi)|², which this does not model. The ratio of the
areas of two peaks of the same frame does not depend on them: it changes with αi only when the two reflections come
from different depths. ``area_errors`` gives the error of each area of ``track_peak`` from the noise of its row;
``depth_trend`` says whether the ratio changes with depth beyond its errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .series_map import PeakTrack, SeriesMap

MIN_ANGLES = 3
"""Different incidence angles a depth trend needs."""
SIGMAS = 3.0
"""The shallowest and the deepest ratio differ by more than this many errors of their difference …"""
LEAST_CHANGE = 0.15
"""… and by at least this share of the larger of the two …"""
LEAST_RANK = {3: 1.0, 4: 0.8}
"""… and the ratio rises or falls with αi throughout: |Spearman rank correlation| at least this for so many angles
(``LEAST_RANK_MANY`` for more): a plateau of noisy ratios once Λ exceeds the film still passes."""
LEAST_RANK_MANY = 0.7
DETECTED = 2.0
"""A peak's area counts as measured when it exceeds this many of its errors (the ratio needs B measured)."""
SUBTRACTED = 0.05
"""A row with more than this share of negative values had a background subtracted (``point_noise``)."""
MAD = 1.4826
"""σ of normal noise over the median absolute deviation."""

SURFACE, DEEPER, NO_CHANGE = "surface", "deeper", "no change"


def penetration_depth_nm(alpha_deg, delta: float, beta: float, wavelength_nm: float) -> np.ndarray:
    """Λ (nm) of the incident wave at grazing angle(s) ``alpha_deg`` in a medium 1 − δ + iβ; ``inf`` without
    absorption above the critical angle."""
    sine = np.sin(np.radians(np.asarray(alpha_deg, dtype=float)))
    imaginary = np.sqrt(sine * sine - 2.0 * delta + 2j * beta).imag
    k = 2.0 * np.pi / wavelength_nm
    with np.errstate(divide="ignore"):
        return np.where(imaginary > 0, 1.0 / (2.0 * k * np.maximum(imaginary, 1e-300)), np.inf)


def critical_angle_deg(delta: float) -> float:
    return float(np.degrees(np.sqrt(2.0 * delta)))


def row_noise(y: np.ndarray) -> float:
    """σ of the noise of one row from its second differences (robust: the peaks and edges of the curve hardly move
    the median). NaN when the row has fewer than three consecutive finite values."""
    y = np.asarray(y, dtype=float)
    second = y[2:] - 2.0 * y[1:-1] + y[:-2]
    second = second[np.isfinite(second)]
    if second.size == 0:
        return float("nan")
    return float(MAD * np.median(np.abs(second - np.median(second))) / np.sqrt(6.0))


def area_weights(xs: np.ndarray, edge: int) -> np.ndarray:
    """``a`` with area = a · y of ``track_peak``: trapezoids of y minus the straight background through the means of
    the first and of the last ``edge`` points."""
    n = xs.size
    widths = np.diff(xs)
    trapezoid = np.zeros(n)
    trapezoid[:-1] += 0.5 * widths
    trapezoid[1:] += 0.5 * widths
    left_x, right_x = float(np.mean(xs[:edge])), float(np.mean(xs[-edge:]))
    t = (xs - left_x) / (right_x - left_x) if right_x > left_x else np.zeros(n)
    weights = trapezoid.copy()
    weights[:edge] -= float(np.sum(trapezoid * (1.0 - t))) / edge
    weights[-edge:] -= float(np.sum(trapezoid * t)) / edge
    return weights


def point_noise(row: np.ndarray, values: np.ndarray) -> np.ndarray:
    """σ of each of ``values`` of ``row``: the row's noise (``row_noise``, which the background dominates), larger
    where a value lies above the row's median as counting noise grows with the intensity — never smaller."""
    sigma = row_noise(row)
    finite = np.asarray(row, dtype=float)[np.isfinite(row)]
    typical = float(np.median(finite)) if finite.size else float("nan")
    if finite.size and (typical <= 0 or np.mean(finite < 0) > SUBTRACTED):  # (a median near zero says nothing of
        typical = max(typical, 0.1 * float(finite.max()))                    # the counting noise of a peak)
    if not (np.isfinite(typical) and typical > 0):
        return np.full(np.shape(values), sigma)
    return sigma * np.sqrt(np.maximum(1.0, np.asarray(values, dtype=float) / typical))


def area_errors(series: SeriesMap, track: PeakTrack) -> np.ndarray:
    """1σ of every row's ``track.area`` from the noise of that row (``point_noise``), NaN where the area is."""
    low, high = track.window
    window = (series.x >= low) & (series.x <= high)
    x = series.x[window]
    errors = np.full(series.rows, np.nan)
    for row in np.flatnonzero(np.isfinite(track.area)):
        y = series.image[row, window].astype(float)
        finite = np.isfinite(y)
        weights = area_weights(x[finite], track.edge_points)
        errors[row] = float(np.linalg.norm(weights * point_noise(series.image[row], y[finite])))
    return errors


def ratio(a: np.ndarray, sigma_a: np.ndarray, b: np.ndarray, sigma_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A / B and its 1σ (independent errors); NaN where B is not above ``DETECTED`` errors."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.where((b > 0) & (b > DETECTED * np.asarray(sigma_b, dtype=float)), a / b, np.nan)
        sigma = np.abs(value) * np.sqrt((np.asarray(sigma_a) / a) ** 2 + (np.asarray(sigma_b) / b) ** 2)
    return value, sigma


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size)
    ranks[order] = np.arange(values.size, dtype=float)
    for value in np.unique(values):  # ties: their mean rank
        tied = values == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _ranks(np.asarray(x, dtype=float)), _ranks(np.asarray(y, dtype=float))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    norm = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / norm) if norm > 0 else 0.0


@dataclass(frozen=True)
class DepthTrend:
    """How the ratio changes from the shallowest to the deepest angle."""
    verdict: Optional[str]
    """``SURFACE``: A / B falls with depth (A nearer the surface than B); ``DEEPER``: it rises; ``NO_CHANGE``: not
    beyond the errors; ``None``: fewer than ``MIN_ANGLES`` angles with a ratio."""
    shallow: int = -1
    deep: int = -1
    """Rows of the smallest and the largest αi with a ratio."""
    change: float = float("nan")
    """(deep − shallow) / max(|shallow|, |deep|)."""
    sigmas: float = float("nan")
    """|deep − shallow| over the error of the difference."""
    rank: float = float("nan")
    angles: int = 0


def depth_trend(alpha_deg, value, sigma) -> DepthTrend:
    """``SURFACE`` or ``DEEPER`` only when the ratio at the deepest angle differs from the shallowest by more than
    ``SIGMAS`` errors and ``LEAST_CHANGE``, and the ratio rises or falls with αi throughout (``LEAST_RANK``, by the
    number of rows with a ratio)."""
    alpha, value, sigma = (np.asarray(item, dtype=float) for item in (alpha_deg, value, sigma))
    usable = np.flatnonzero(np.isfinite(alpha) & np.isfinite(value) & np.isfinite(sigma) & (sigma >= 0))
    angles = np.unique(alpha[usable]).size
    if angles < MIN_ANGLES:
        return DepthTrend(None, angles=angles)
    order = usable[np.argsort(alpha[usable], kind="stable")]
    shallow, deep = int(order[0]), int(order[-1])
    difference = value[deep] - value[shallow]
    error = float(np.hypot(sigma[deep], sigma[shallow]))
    sigmas = abs(difference) / error if error > 0 else float("inf")
    change = difference / max(abs(value[deep]), abs(value[shallow]))
    rank = rank_correlation(alpha[usable], value[usable])
    least = LEAST_RANK.get(int(usable.size), LEAST_RANK_MANY)
    if sigmas > SIGMAS and abs(change) >= LEAST_CHANGE and abs(rank) >= least - 1e-9 and np.sign(rank) == np.sign(change):
        verdict = DEEPER if difference > 0 else SURFACE
    else:
        verdict = NO_CHANGE
    return DepthTrend(verdict, shallow, deep, float(change), float(sigmas), float(rank), int(angles))


__all__ = ["DETECTED", "DEEPER", "DepthTrend", "LEAST_CHANGE", "LEAST_RANK", "LEAST_RANK_MANY", "MIN_ANGLES", "NO_CHANGE", "SIGMAS", "SURFACE",
           "area_errors", "area_weights", "critical_angle_deg", "depth_trend", "penetration_depth_nm", "point_noise",
           "rank_correlation", "ratio", "row_noise"]

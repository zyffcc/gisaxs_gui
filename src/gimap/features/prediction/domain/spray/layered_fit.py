"""A 2D fit of a layered sample (``layered.py``) to the counts of one frame on cells (Physics and Methods 13.6).

The expected counts of a cell are its pixels × (scale × smeared scattering + background). For given shape parameters
the scale and the background (both ≥ 0) follow by weighted linear least squares; the shape parameters minimise
χ² = Σ (y − m)²/(m + (0.05 m)²), the Poisson variance with a 5 % model error, by Levenberg–Marquardt in the logit of
each parameter's position in its box (``family``'s coordinates, so a fit never leaves a box). The intervals are the
curvature of χ² there (Laplace), widened by √(χ²/ν) when the fit is worse than its noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .family import Parameter, logit, position
from .layered import LayeredPattern, full

MODEL_ERROR = 0.05
BOXES = {
    "R": Parameter("R", 0.3, 100.0, True),
    "s": Parameter("s", 0.01, 0.9),
    "aspect": Parameter("aspect", 0.1, 10.0, True),
    "D": Parameter("D", 1.0, 2000.0, True),
    "omega": Parameter("omega", 0.02, 1.0),
    "lift": Parameter("lift", 0.0, 50.0),
    "smear": Parameter("smear", 1e-4, 0.2, True),
    "tail": Parameter("tail", 0.005, 1.0, True),
    "tail_share": Parameter("tail_share", 0.0, 0.95),
    "af_shift": Parameter("af_shift", -0.2, 0.2),
}
"""Boxes of the parameters every sample has; a film's ``t_`` and ``rho_`` boxes come with the fit's call."""
STEP = 1e-4
"""Finite-difference step in the logit coordinates."""
MAX_STEP = 1.0


@dataclass(frozen=True)
class Cells:
    """Measured cells of a ``LayeredPattern``: counts, pixels and the (row, column) of every cell (n,) each."""

    counts: np.ndarray
    pixels: np.ndarray
    row: np.ndarray
    column: np.ndarray


@dataclass(frozen=True)
class Estimate:
    name: str
    value: float
    low: float
    high: float
    """the 68 % interval"""
    at_edge: bool


@dataclass(frozen=True)
class LayeredFit:
    values: dict
    """every parameter of the sample at the end, the free ones fitted"""
    estimates: tuple[Estimate, ...]
    scale: float
    background: float
    """counts per pixel"""
    misfit: float
    """χ²/ν"""
    start: int
    """which start it came from"""
    iterations: int
    history: list = field(default_factory=list, compare=False)


def linear(shape: np.ndarray, cells: Cells) -> tuple[float, float]:
    """Scale and background (≥ 0) for the cells' smeared scattering ``shape`` (n,): weighted linear least squares."""
    y, pixels = cells.counts, cells.pixels
    weight = 1.0 / (y + 1.0 + (MODEL_ERROR * y) ** 2)
    a, b = shape * pixels, pixels

    def alone(column: np.ndarray) -> float:
        return max(float((weight * column * y).sum() / max((weight * column * column).sum(), 1e-300)), 0.0)

    matrix = np.array([[(weight * a * a).sum(), (weight * a * b).sum()], [(weight * a * b).sum(), (weight * b * b).sum()]])
    right = np.array([(weight * a * y).sum(), (weight * b * y).sum()])
    try:
        scale, background = np.linalg.solve(matrix, right)
    except np.linalg.LinAlgError:
        scale, background = -1.0, -1.0
    if scale >= 0.0 and background >= 0.0:
        return float(scale), float(background)
    options = [(alone(a), 0.0), (0.0, alone(b))]
    return min(options, key=lambda sb: float((weight * (y - sb[0] * a - sb[1] * b) ** 2).sum()))


def expected(pattern: LayeredPattern, cells: Cells, values: dict) -> tuple[np.ndarray, float, float]:
    """The expected counts (n,) with the best scale and background for these shape values."""
    shape = pattern.smeared(values)[cells.row, cells.column]
    scale, background = linear(shape, cells)
    return cells.pixels * (scale * shape + background), scale, background


def residuals(model: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return (counts - model) / np.sqrt(np.maximum(model + (MODEL_ERROR * model) ** 2, 1e-12))


def fit(pattern: LayeredPattern, cells: Cells, fixed: dict, free: dict[str, Parameter] | list[str],
        starts: list[dict], *, iterations: int = 80, check: Callable[[], None] | None = None) -> LayeredFit:
    """Fit the ``free`` parameters (names with the boxes of ``BOXES``, or {name: Parameter}) from every start (a dict
    of their values) with the others at ``fixed``; the best end."""
    boxes = {name: BOXES[name] for name in free} if isinstance(free, list) else dict(free)
    names = list(boxes)
    best = None
    for index, start in enumerate(starts):
        z = np.array([float(logit(boxes[n].position(float(start[n])))) for n in names])
        end = _descend(pattern, cells, fixed, boxes, names, z, iterations, check)
        if best is None or end[1] < best[1]:
            best = (*end, index)
    z, chi2, jacobian, steps, history, index = best
    values = _values(fixed, boxes, names, z)
    model, scale, background = expected(pattern, cells, values)
    dof = max(len(cells.counts) - len(names) - 2, 1)
    misfit = chi2 / dof
    try:
        covariance = np.linalg.inv(jacobian.T @ jacobian) * max(misfit, 1.0)
        sigma = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    except np.linalg.LinAlgError:
        sigma = np.full(len(names), np.inf)
    estimates = []
    for name, zn, sn in zip(names, z, sigma):
        box = boxes[name]
        low, high = (float(box.value(float(position(zn + sign * sn)))) for sign in (-1.0, 1.0))
        estimates.append(Estimate(name, values[name], low, high, bool(abs(zn) > 6.0)))
    return LayeredFit(values, tuple(estimates), scale, background, misfit, index, steps, history)


def _values(fixed: dict, boxes: dict, names: list[str], z: np.ndarray) -> dict:
    values = full(fixed)
    values.update({n: boxes[n].value(float(position(zn))) for n, zn in zip(names, z)})
    return values


def _descend(pattern, cells, fixed, boxes, names, z, iterations, check):
    def chi(at: np.ndarray) -> np.ndarray:
        return residuals(expected(pattern, cells, _values(fixed, boxes, names, at))[0], cells.counts)

    r = chi(z)
    value, damping, history, steps = float(r @ r), 1e-3, [], 0
    jacobian = np.zeros((len(r), len(names)))
    for steps in range(1, iterations + 1):
        for k in range(len(names)):
            if check is not None:
                check()
            moved = z.copy()
            moved[k] += STEP
            jacobian[:, k] = (chi(moved) - r) / STEP
        gradient, hessian = jacobian.T @ r, jacobian.T @ jacobian
        scale = np.diag(np.maximum(np.diag(hessian), 1e-12))
        for _attempt in range(8):
            step = np.linalg.solve(hessian + damping * scale, -gradient)
            longest = float(np.abs(step).max())
            if longest > MAX_STEP:
                step *= MAX_STEP / longest
            there = chi(z + step)
            if np.all(np.isfinite(there)) and float(there @ there) < value:
                break
            damping = min(damping * 5.0, 1e8)
        else:
            break
        gain = value - float(there @ there)
        z, r, value, damping = z + step, there, float(there @ there), max(damping / 5.0, 1e-9)
        history.append(value)
        if gain < 1e-7 * value and float(np.abs(step).max()) < 1e-3:
            break
    for k in range(len(names)):  # the curvature at the end
        moved = z.copy()
        moved[k] += STEP
        jacobian[:, k] = (chi(moved) - r) / STEP
    return z, value, jacobian, steps, history


__all__ = ["BOXES", "Cells", "Estimate", "LayeredFit", "expected", "fit", "linear"]

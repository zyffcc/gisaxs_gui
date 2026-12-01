"""Fit the model of a spray deposit to the frames of one state (Physics and Methods 13.4).

Every cell's variance is V = m + (f m)² + the bare frame's noise: counting noise, a relative model error f and the
noise of the substrate frame the model is built on. The fit solves Σ (m − Y)/V ∂m = 0 by damped Gauss–Newton steps
with V from the current model, after a first stage in ln(1 + counts) that finds its way from further away.

The misfit has many minima: the water film and the cellulose film make fringes, so their thicknesses repeat. A fit
therefore starts from the points it is given (a network's estimate, the state before) or, when it has none, from
typical deposits and the best of many random ones. On every sixth column (never fewer rows: the film's resonances are
narrow in the exit angle) it tries other water thicknesses at the best starts, follows the most promising, and tries
other thicknesses of both films at the best end until no better end comes up: only where the other parameters are
nearly right does the right cellulose film stand out. It goes on to the end of the valley on every third column
(parameters that make up for each other leave a long, bent one) and finishes on all columns. Other ends that fit
nearly as well are kept as alternatives.

Errors come from the same matrix with f = the larger of 5 % and the model error found, so a model that does not
describe the pattern well does not claim narrow intervals. The box of every parameter is its prior (uniform in u).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import family
from .expected import Expected, Frame
from .fields import DRY_FILM
from .grid import Grid

MODEL_ERROR = 0.05
"""The least relative model error of a cell (the Sputter package's value)."""
PRIOR_SIGMA = np.pi / np.sqrt(3.0)
"""Spread of z = logit u for a position u uniform in the box."""
MAX_STEP, MAX_Z = 1.5, 8.0
COUNTED = 25.0
"""Cells with at least this many expected counts say how large the model error is."""
UNDETERMINED = 0.4
"""A 68 % interval wider than this share of the box says little about the parameter (the box alone gives 0.72)."""
EDGE = 0.02
PROMISING = 1.5
"""A second solution is followed to its end only while its misfit is within this factor of the first one's."""
ALTERNATIVE = 1.1
"""Another end whose misfit is within this factor of the best one's is an alternative solution."""
RANDOM_STARTS, FOLLOWED, FOLLOWED_GIVEN, FINISHED = 240, 6, 3, 2
"""Random starts; how many starts are followed, with and without them; ends that are finished on all columns."""
WET_STARTS, SCANS, BEST, PATIENCE = 3, 8, 3, 3
"""Starts at which other water thicknesses are tried. The thicknesses of both films are tried at up to ``SCANS`` ends,
always at one of the ``BEST`` best ones, until ``PATIENCE`` of them in a row lead to no better end."""
NEAR_START, NEAR_END = 4.0, 2.0
"""A start this near (``Expected.start``) is also followed without the stage in ln(1 + counts): that stage can lose
its way. Another thickness is followed when it is at most ``NEAR_END`` times as far as the end it is tried at."""
SEARCH_COLUMNS, VALLEY_COLUMNS = 6, 3
"""A search uses every sixth column, the long way to the end of the valley every third."""
SETTLED, STILL = 0.1, 0.05
"""A descent has ended when a step gains less than this of χ² and moves no logit position further than that."""
WATER_NM = np.concatenate([np.geomspace(0.1, 4.0, 5), np.geomspace(5.5, 1500.0, 36)])
FILM_NM = np.arange(150.0, 260.5, 2.0)
FILM_SHARES = np.linspace(0.46, 0.99, 20)
TRIED = (("cnf_thickness", FILM_NM, 4), ("water_film", WATER_NM, 2), ("cnf_solid", FILM_SHARES, 2))
"""What is tried at an end: the thicknesses of both films and the cellulose share of the film, which moves the film's
resonances as its thickness does; the best dips of each (their number is the last entry) are followed."""
WATER_DIPS = 2

TYPICAL = (
    ("small spheres", {"h_small": 0.2, "h_large": 2e-3, "cluster_share": 0.2}),
    ("small spheres in clusters", {"h_small": 0.2, "h_large": 2e-3, "cluster_share": 0.9}),
    ("large spheres", {"h_small": 2e-3, "h_large": 0.5, "cluster_share": 0.2}),
    ("large spheres in clusters", {"h_small": 2e-3, "h_large": 0.5, "cluster_share": 0.9}),
    ("both sizes", {"h_small": 0.2, "h_large": 0.2, "cluster_share": 0.5}),
    ("small spheres, wet", {"h_small": 0.2, "h_large": 2e-3, "water_film": 300.0}),
)
"""Starting points for a state nothing is known about."""
BASE = {"h_small": 0.1, "h_large": 0.01, "cluster_share": 0.3, "R_small": 5.0, "s_small": 0.12, "R_large": 24.0,
        "s_large": 0.12, "spacing": 1.6, "omega": 0.25, "fractal_df": 2.0, "fractal_xi": 200.0, "surface": 0.6,
        "depth": 20.0, "cnf_solid": 0.7, "cnf_thickness": 200.0, "pore_water": 0.1, "water_film": 0.5,
        "bare_factor": 0.9, "beam_share": 0.2, "smear_deg": 0.008}

NO_CELL = "No cell has data in every frame it needs"
COMPARING, SCANNING, INTERVALS = "Comparing typical states", "Trying other films", "Intervals"
FOLLOWING, FITTING = "Following: {start}", "Fitting from: {start}"
RANDOM = "a random state"
MESSAGES = (NO_CELL, COMPARING, SCANNING, INTERVALS, FOLLOWING, FITTING)
"""What a fit says (``start``: a label of ``TYPICAL``, ``RANDOM`` or the caller's)."""

Report = Callable[[int, int, str], None]
Starts = list[tuple[str, np.ndarray]]


class Cancelled(Exception):
    """The fit was told to stop."""


@dataclass(frozen=True)
class Estimate:
    """One parameter: its value, its 68 % interval and what can be said about it."""

    name: str
    value: float
    low: float
    high: float
    z: float
    sigma: float

    @property
    def determined(self) -> bool:
        low, high = family.position([self.z - self.sigma, self.z + self.sigma])
        return bool(high - low < UNDETERMINED)

    @property
    def at_edge(self) -> bool:
        """At the edge of the model's range: the true value may lie outside."""
        u = float(family.position(self.z))
        return u < EDGE or u > 1.0 - EDGE


def estimates(substrate: str, z, sigma, names=None) -> tuple[Estimate, ...]:
    """The parameters' values and 68 % intervals from their logit positions and the spread of these."""
    known = {p.name: p for p in family.parameters(substrate)}
    out = []
    for name, zi, si in zip(names or known, z, sigma):
        low, value, high = (float(known[name].value(family.position(zi + k * si))) for k in (-1.0, 0.0, 1.0))
        out.append(Estimate(name, value, low, high, float(zi), float(si)))
    return tuple(out)


@dataclass(frozen=True, eq=False)
class Fit:
    substrate: str
    energy_kev: float
    angles: tuple[float, ...]
    estimates: tuple[Estimate, ...]
    x: np.ndarray
    """The whole vector (``Expected``): the parameters' logit positions first."""
    covariance: np.ndarray
    """Of the parameters' logit positions, the scales integrated out."""
    log_kappa: tuple[float, ...]
    misfit: float
    """Mean squared residual per cell, in units of its counting noise and ``MODEL_ERROR`` (1: as good as can be)."""
    model_error: float
    """Relative difference of model and counts beyond the counting noise."""
    start: str
    seconds: float
    modelled_substrate: bool
    pictures: tuple[np.ndarray, ...]
    """The model's rate per pixel and second of every frame, on the whole grid."""
    alternatives: tuple[np.ndarray, ...] = field(default=())
    dry_film: tuple[float, float] = DRY_FILM
    """The cellulose film before the first pulse that was assumed: (cellulose share, thickness in nm)."""


def start_position(substrate: str, changes: dict | None = None) -> np.ndarray:
    values = dict(BASE, **(changes or {}))
    return family.logit([p.position(values[p.name]) for p in family.parameters(substrate)])


def typical_starts(substrate: str) -> Starts:
    return [(label, start_position(substrate, changes)) for label, changes in TYPICAL]


# -- one descent ---------------------------------------------------------------------------------------------


def _solve(model: Expected, x: np.ndarray, far: bool, iterations: int, check: Callable[[], None]) -> tuple[np.ndarray, float]:
    """Damped Gauss–Newton from ``x``: (end, objective per cell). ``far``: least squares in ln(1 + counts)."""
    prior = np.zeros(model.size)
    prior[: len(model.parameters)] = 1.0 / PRIOR_SIGMA**2
    data = [frame.counts for frame in model.frames]
    damping, value = 1e-2, np.inf
    for _ in range(iterations):
        check()
        parts = model.linearised(x)
        if far:
            variances = [frame.far_variance for frame in model.frames]
        else:
            variances = [m + (MODEL_ERROR * m) ** 2 + noise for m, _jacobian, noise in parts]

        def objective(expected, at) -> float:
            total = float((prior * at * at).sum())
            for m, y, v in zip(expected, data, variances):
                total += float((((np.log1p(m) - np.log1p(y)) ** 2 if far else (m - y) ** 2) / v).sum())
            return total

        hessian, gradient = np.diag(prior), prior * x
        for (m, jacobian, _noise), y, v in zip(parts, data, variances):
            if far:
                jacobian, residual = jacobian / (1.0 + m)[:, None], np.log1p(m) - np.log1p(y)
            else:
                residual = m - y
            weighted = jacobian / v[:, None]
            hessian = hessian + jacobian.T @ weighted
            gradient = gradient + weighted.T @ residual
        value = objective([part[0] for part in parts], x)
        scale = np.diag(np.maximum(np.diag(hessian), 1e-9))
        for _attempt in range(7):
            check()
            step = np.linalg.solve(hessian + damping * scale, -gradient)
            longest = float(np.abs(step).max())
            if longest > MAX_STEP:
                step *= MAX_STEP / longest
            moved = x + step
            moved[: len(model.parameters)] = np.clip(moved[: len(model.parameters)], -MAX_Z, MAX_Z)
            there = objective(model.counts(moved), moved)
            if np.isfinite(there) and there < value:
                break
            damping = min(damping * 6.0, 1e8)
        else:
            return x, value / model.cells
        gain, moved_by = value - there, float(np.abs(moved - x).max())
        x, value, damping = moved, there, max(damping * 0.2, 1e-7)
        if gain < SETTLED and moved_by < STILL:
            break
    return x, value / model.cells


def _dips(model: Expected, x: np.ndarray, name: str, tried: np.ndarray,
          check: Callable[[], None]) -> list[tuple[float, np.ndarray]]:
    """``x`` with the values of ``name`` at which its distance from the counts has a dip: [(distance, vector)], best
    first (nothing when the model has no such parameter)."""
    names = [p.name for p in model.parameters]
    if name not in names:
        return []
    index, found = names.index(name), []
    for value in tried:
        check()
        z = x[: len(names)].copy()
        z[index] = float(family.logit(model.parameters[index].position(float(value))))
        found.append(model.start(z))
    distance = np.array([d for _x, d in found])
    around = np.concatenate([[np.inf], distance, [np.inf]])
    dips = [i for i in range(len(distance)) if np.isfinite(distance[i])
            and distance[i] <= around[i] and distance[i] <= around[i + 2]]
    return [(float(distance[i]), found[i][0]) for i in sorted(dips, key=lambda i: distance[i])]


def _starts(model: Expected, starts: Starts, random: int, seed: int, check,
            report: Report) -> list[tuple[float, str, np.ndarray]]:
    """The starts worth following, the most promising first: [(distance, label, vector)]."""
    names = len(model.parameters)
    index = {p.name: i for i, p in enumerate(family.parameters(model.substrate))}
    chosen = [index[p.name] for p in model.parameters]
    found = []
    for label, z in starts:
        x, distance = model.start(np.clip(np.asarray(z, float)[chosen], -5.0, 5.0))
        found.append((distance, label, x))
    if random:
        generator = np.random.default_rng(seed)
        drawn = []
        for number in range(random):
            check()
            if number % 40 == 0:
                report(number, random, COMPARING)
            x, distance = model.start(family.logit(generator.uniform(0.03, 0.97, names)))
            drawn.append((distance, RANDOM, x))
        found += sorted(drawn, key=lambda start: start[0])[: 2 * FOLLOWED]
    found.sort(key=lambda start: start[0])
    for _distance, label, x in found[:WET_STARTS]:
        found = found + [(d, label, other) for d, other in _dips(model, x, "water_film", WATER_NM, check)[:WATER_DIPS]]
    found.sort(key=lambda start: start[0])
    kept: list[tuple[float, str, np.ndarray]] = []
    for start in found:
        if all(np.abs(start[2][:names] - other[2][:names]).max() > 0.15 for other in kept):
            kept.append(start)
    return kept[: FOLLOWED if random else FOLLOWED_GIVEN]


def _search(model: Expected, starts: Starts, random: int, seed: int, check, report: Report) -> list[tuple[float, str, np.ndarray]]:
    """The ends found on a fraction of the columns, best first."""
    names = len(model.parameters)
    ends: list[tuple[float, str, np.ndarray]] = []
    first = _starts(model, starts, random, seed, check, report)
    for number, (distance, label, x) in enumerate(first):
        report(number, len(first), FOLLOWING.format(start=label))
        far, _value = _solve(model, x, True, 8, check)
        ways = [(far, 6)] + ([(x, 12)] if distance < NEAR_START else [])
        for at, steps in ways:
            end, value = _solve(model, at, False, steps, check)
            ends.append((value, label, end))
    ends.sort(key=lambda end: end[0])
    scanned: list[np.ndarray] = []
    waited = 0
    for number in range(SCANS):
        chosen = next(((label, x) for _value, label, x in ends[:BEST]
                       if all(np.abs(x[:names] - other[:names]).max() > 0.05 for other in scanned)), None)
        if chosen is None or waited >= PATIENCE:
            break
        report(number, SCANS, SCANNING)
        (label, x), best = chosen, ends[0][0]
        scanned.append(x)
        here = model.start(x[:names])[1]
        dips = [dip for name, tried, most in TRIED for dip in _dips(model, x, name, tried, check)[:most]]
        for distance, other in sorted(dips, key=lambda dip: dip[0]):
            if distance <= NEAR_END * here and np.abs(other[:names] - x[:names]).max() > 0.1:
                end, value = _solve(model, other, False, 8, check)
                ends.append((value, label, end))
        ends.sort(key=lambda end: end[0])
        waited = 0 if ends[0][0] < 0.99 * best else waited + 1
    return ends


def fit(frames: list[Frame], grid: Grid, substrate: str, energy_kev: float, starts: Starts | None = None, *,
        search: bool | None = None, seed: int = 1, dry_film: tuple[float, float] = DRY_FILM,
        report: Report = lambda done, total, text: None, is_cancelled: Callable[[], bool] = lambda: False) -> Fit:
    """Fit one state. ``starts``: (label, logit positions of ``family.parameters(substrate)``). ``search``: look
    through random states too; by default only when there is no start (a network's estimate, the state before).
    ``dry_film``: the cellulose film before the first pulse, (cellulose share, thickness in nm)."""

    def check() -> None:
        if is_cancelled():
            raise Cancelled

    began = time.perf_counter()
    search = not starts if search is None else search
    starts = list(starts or ()) + (typical_starts(substrate) if search else [])
    few, some, model = (Expected(frames, grid, substrate, energy_kev, columns, dry_film) for columns in (
        np.arange(2, len(grid.side), SEARCH_COLUMNS), np.arange(1, len(grid.side), VALLEY_COLUMNS), None))
    try:
        if not model.cells:
            raise ValueError(NO_CELL)
        ends = _search(few, starts, RANDOM_STARTS if search else 0, seed, check, report)
        finished: list[tuple[float, str, np.ndarray]] = []
        for number, (_value, label, x) in enumerate(_distinct(ends, len(model.parameters))[:FINISHED]):
            report(number, FINISHED, FITTING.format(start=label))
            x, value = _solve(some, x, False, 10, check)
            if not finished or value < PROMISING * min(end[0] for end in finished):
                x, value = _solve(some, x, False, 40, check)
            finished.append((value, label, x))
        finished = _distinct(sorted(finished, key=lambda end: end[0]), len(model.parameters))
        close = [end for end in finished if end[0] <= ALTERNATIVE * finished[0][0]]
        finished = sorted(((value, label, x) for (x, value), label in
                           ((_solve(model, x, False, 12, check), label) for _value, label, x in close)),
                          key=lambda end: end[0])
        misfit, label, x = finished[0]
        report(FINISHED, FINISHED, INTERVALS)
        parts = model.linearised(x)
        error = model_error(model, parts)
        covariance = parameter_covariance(model, parts, error)
        n = len(model.parameters)
        return Fit(
            substrate=substrate, energy_kev=energy_kev, angles=tuple(frame.alpha_deg for frame in frames),
            estimates=estimates(substrate, x[:n], np.sqrt(np.clip(np.diag(covariance), 0.0, None)),
                                [p.name for p in model.parameters]),
            x=x, covariance=covariance, log_kappa=tuple(float(v) for v in x[n : n + len(frames)]), misfit=misfit,
            model_error=error, start=label, seconds=time.perf_counter() - began, modelled_substrate=model.is_modelled,
            pictures=tuple(model.rates(x, i) for i in range(len(frames))),
            alternatives=tuple(other for value, _label, other in finished[1:]
                               if value <= ALTERNATIVE * misfit and np.abs(other[:n] - x[:n]).max() > 0.5),
            dry_film=dry_film,
        )
    finally:
        for used in (few, some, model):
            used.close()


def _distinct(ends, parameters: int):
    """The ends without those that reached the same solution as a better one."""
    kept = []
    for end in ends:
        if all(np.abs(end[2][:parameters] - other[2][:parameters]).max() > 0.2 for other in kept):
            kept.append(end)
    return kept


# -- errors --------------------------------------------------------------------------------------------------


def model_error(model: Expected, parts) -> float:
    """Relative difference of model and counts beyond the counting (and the bare frame's) noise."""
    total = number = 0.0
    for (m, _jacobian, noise), frame in zip(parts, model.frames):
        use = m >= COUNTED
        total += float((((frame.counts[use] - m[use]) ** 2 - m[use] - noise[use]) / m[use] ** 2).sum())
        number += int(use.sum())
    return float(np.sqrt(max(total / number, 0.0))) if number else 0.0


def information(model: Expected, parts, error: float) -> np.ndarray:
    """Information matrix of the whole vector: the cells' and the boxes'."""
    prior = np.full(model.size, 1e-4)
    prior[: len(model.parameters)] = 1.0 / PRIOR_SIGMA**2
    return np.diag(prior) + sum(frame_information(*part, error) for part in parts)


def frame_information(m: np.ndarray, jacobian: np.ndarray, noise: np.ndarray, error: float) -> np.ndarray:
    """What one frame's cells say about the whole vector."""
    variance = m + (max(error, MODEL_ERROR) * m) ** 2 + noise
    return jacobian.T @ (jacobian / variance[:, None])


def parameter_covariance(model: Expected, parts, error: float) -> np.ndarray:
    n = len(model.parameters)
    return np.linalg.inv(information(model, parts, error))[:n, :n]


__all__ = ["Cancelled", "Estimate", "Fit", "MESSAGES", "MODEL_ERROR", "PRIOR_SIGMA", "estimates", "fit", "frame_information",
           "information", "model_error", "parameter_covariance", "start_position", "typical_starts"]

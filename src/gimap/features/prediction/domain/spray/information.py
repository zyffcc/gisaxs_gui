"""What another frame at each incidence angle would add to what is known (Physics and Methods 13.4).

For one candidate angle the expected counts m and their derivatives J give the information a frame would carry,
Jᵀ diag(1/V) J with V = m + (f m)² + the bare frame's noise, f the model error of the last fit. Added to what the
frames already say, it narrows the parameters' covariance Σ (their scales integrated out); the gain is

    ½ log₂ (det Σ before / det Σ after)   bits,

one bit for every halving of one parameter's uncertainty. A new angle brings its own unknown scale κ with it. The gain
depends on what the sample is, so it is evaluated for the best fit and for its alternatives: their mean ranks the
angles and their range says how sure the ranking is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .expected import Expected, Frame
from .fit import Cancelled, Fit, frame_information, information
from .grid import Grid

COLUMNS = 2
"""The ranking uses every second column (their information counts twice)."""
DRAWS = 2
"""States drawn from the fit's own uncertainty, besides the best fit and its alternatives."""


@dataclass(frozen=True)
class Candidate:
    """A frame that could be taken next: the angle, its bare frame and its exposure on the cells."""

    alpha_deg: float
    exposure: np.ndarray
    bare_counts: np.ndarray | None
    bare_exposure: np.ndarray | None


@dataclass(frozen=True)
class Gain:
    alpha_deg: float
    bits: float
    low: float
    high: float
    sharpened: tuple[str, ...]
    """The parameters this angle would narrow most, best first."""


def _covariance(matrix: np.ndarray, n: int) -> np.ndarray:
    return np.linalg.inv(matrix)[:n, :n]


def _states(result: Fit, n: int, seed: int) -> list[np.ndarray]:
    states = [result.x, *result.alternatives]
    generator = np.random.default_rng(seed)
    values, vectors = np.linalg.eigh(result.covariance)
    spread = vectors * np.sqrt(np.clip(values, 0.0, 1.0))
    for _ in range(DRAWS):
        x = result.x.copy()
        x[:n] = np.clip(x[:n] + spread @ generator.normal(size=n), -6.0, 6.0)
        states.append(x)
    return states


def rank_angles(result: Fit, frames: list[Frame], candidates: list[Candidate], grid: Grid, *, seed: int = 1,
                is_cancelled: Callable[[], bool] = lambda: False) -> list[Gain]:
    """The candidates by expected gain, best first. ``frames``: those of ``result``, in its order."""
    if not candidates:
        return []
    planned = [Frame(one.alpha_deg, np.zeros_like(one.exposure), one.exposure, one.bare_counts, one.bare_exposure)
               for one in candidates]
    model = Expected([*frames, *planned], grid, result.substrate, result.energy_kev,
                     np.arange(0, len(grid.side), COLUMNS), result.dry_film)
    found: list[list[tuple[float, np.ndarray]]] = [[] for _ in candidates]
    try:
        n, measured = len(model.parameters), len(frames)
        for x in _states(result, n, seed):
            if is_cancelled():
                raise Cancelled
            parts = [(m, jacobian * np.sqrt(COLUMNS), noise)
                     for m, jacobian, noise in model.linearised(_with_planned(model, x, n, result, candidates))]
            known = information(model, parts[:measured], result.model_error)
            before = _covariance(known, n)
            for part, gains in zip(parts[measured:], found):
                after = _covariance(known + frame_information(*part, result.model_error), n)
                bits = 0.5 * (np.linalg.slogdet(before)[1] - np.linalg.slogdet(after)[1]) / np.log(2.0)
                gains.append((float(bits), 0.5 * np.log2(np.diag(before) / np.diag(after))))
    finally:
        model.close()
    ranked = []
    for candidate, gains in zip(candidates, found):
        bits = np.array([value for value, _narrowing in gains])
        narrowing = np.mean([narrowed for _value, narrowed in gains], axis=0)
        best = [model.parameters[i].name for i in np.argsort(-narrowing)[:3] if narrowing[i] > 0.1]
        ranked.append(Gain(candidate.alpha_deg, float(bits.mean()), float(bits.min()), float(bits.max()), tuple(best)))
    return sorted(ranked, key=lambda gain: -gain.bits)


def _with_planned(model: Expected, x: np.ndarray, n: int, result: Fit, candidates: list[Candidate]) -> np.ndarray:
    """``x`` with the scales of the planned frames: those of the measured frame nearest in angle."""
    count = len(result.angles)
    nearest = [int(np.argmin([abs(angle - one.alpha_deg) for angle in result.angles])) for one in candidates]
    blocks = [x[n + k * count : n + (k + 1) * count] for k in range(3 if model.is_modelled else 1)]
    shared = x[n + 3 * count :] if model.is_modelled else []
    return np.concatenate([x[:n], *(np.append(block, block[nearest]) for block in blocks), shared])


__all__ = ["Candidate", "Gain", "rank_angles"]

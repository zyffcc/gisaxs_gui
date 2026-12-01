"""Pictures of a state: its measured pattern, the model's, and their difference, on even axes (for display only).

The model is the same on both sides of the pattern, so ``compare`` shows the measured pattern (both sides added up)
on the left half and the model on the right one. ``residual`` shows (measured − model)/σ, with the variance of the
fit: counting noise, 5 % model error and the bare frame's noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..domain.run import Cells, State
from ..domain.spray.fit import MODEL_ERROR
from ..domain.spray.grid import HORIZON, default_grid, fold
from ..domain.spray.optics import optics
from .models import Result

KINDS = ("measured", "compare", "residual")
PIXELS = (300, 480)
NEAR = 0.005
"""nm⁻¹, about a detector pixel: cells narrower than a pixel may hold none; a picture shows the nearest one there."""


@dataclass(frozen=True, eq=False)
class Picture:
    kind: str
    alpha_deg: float
    image: np.ndarray
    """(q_z, q_y), q_z upwards: counts per pixel and second, or σ; NaN where nothing is measured."""
    rect: tuple[float, float, float, float]
    """(q_y, q_z, width, height) in nm⁻¹."""


def kinds(result: Result, position: int) -> tuple[str, ...]:
    """The pictures there are of a state's frame number ``position``."""
    has_model = result.fit is not None and _place(result, position) is not None
    return KINDS if has_model else KINDS[:1]


def _place(result: Result, position: int) -> int | None:
    """Where the fit holds the frame (a fit leaves out frames without a bare frame): its model picture."""
    fit, alpha = result.fit, result.angles[position]
    place = next((i for i, angle in enumerate(fit.angles) if abs(angle - alpha) < 1e-6), None)
    return place if place is not None and place < len(fit.pictures) else None


def picture(kind: str, state: State, result: Result, position: int, bare: Cells | None, energy_kev: float) -> Picture:
    """One picture of a state's frame number ``position``; ``bare``: the substrate at its angle."""
    grid, cells = default_grid(), state.cells[position]
    used = (cells.exposure > 0) & (grid.rows[:, None] >= HORIZON)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "measured":
            values = np.where(used, cells.counts / cells.exposure, np.nan)
        else:
            model = np.asarray(result.fit.pictures[_place(result, position)], float)
            counts, exposure = fold(cells.counts.astype(float)), fold(cells.exposure.astype(float))
            seen = (exposure > 0) & (grid.rows[:, None] >= HORIZON)
            half = model[:, model.shape[1] // 2 :]
            if kind == "compare":
                left = np.where(seen, counts / exposure, np.nan)
                values = np.concatenate([left[:, ::-1], np.where(seen, half, np.nan)], axis=1)
            else:
                expected = half * exposure
                variance = expected + (MODEL_ERROR * expected) ** 2
                if bare is not None:
                    below, seconds = fold(bare.counts.astype(float)), fold(bare.exposure.astype(float))
                    variance = variance + np.maximum(below, 1.0) * (exposure / seconds) ** 2
                side = np.where(seen, (counts - expected) / np.sqrt(variance), np.nan)
                values = np.concatenate([side[:, ::-1], side], axis=1)
    image, rect = _even(values, used)
    k_in = optics(energy_kev).k0 * np.sin(np.radians(cells.alpha_deg))
    return Picture(kind, cells.alpha_deg, image, (rect[0], rect[1] + float(k_in), rect[2], rect[3]))


def _even(values: np.ndarray, used: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Values on the cells drawn on even axes, as far as the detector reaches: every pixel shows its cell."""
    grid = default_grid()
    rows, columns = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0))
    top = float(grid.kz_edges[rows[-1] + 1]) if len(rows) else float(grid.kz_edges[-1])
    values = _closed(_closed(values, grid.columns).T, grid.rows).T
    half = values.shape[1] // 2
    reach = max((columns[-1] - half, half - 1 - columns[0])) if len(columns) else half - 1
    width = float(grid.qy_edges[min(max(int(reach), 0) + 1, half)])
    k_z = (np.arange(PIXELS[0]) + 0.5) * top / PIXELS[0]
    q_y = (np.arange(PIXELS[1]) + 0.5) * 2.0 * width / PIXELS[1] - width
    row = np.searchsorted(grid.kz_edges, k_z, side="right") - 1
    column = np.searchsorted(grid.qy_edges, np.abs(q_y), side="right") - 1
    inside = (column >= 0) & (column < half)
    signed = np.where(q_y < 0, half - 1 - column, half + column)
    image = np.where(inside, values[row][:, np.where(inside, signed, 0)], np.nan).astype(np.float32)
    return image, (-width, 0.0, 2.0 * width, top)


def _closed(values: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Every empty cell of a row filled from the nearest one that is not, if that is no further than ``NEAR``."""
    count = values.shape[1]
    filled = np.isfinite(values)
    index = np.where(filled, np.arange(count), -1)
    left = np.maximum.accumulate(index, axis=1)
    index = np.where(filled, np.arange(count), count)
    right = np.minimum.accumulate(index[:, ::-1], axis=1)[:, ::-1]
    to_left = np.where(left >= 0, np.abs(places - places[np.maximum(left, 0)]), np.inf)
    to_right = np.where(right < count, np.abs(places[np.minimum(right, count - 1)] - places), np.inf)
    nearest = np.where(to_left <= to_right, np.maximum(left, 0), np.minimum(right, count - 1))
    return np.where(np.minimum(to_left, to_right) <= NEAR, np.take_along_axis(values, nearest, axis=1), np.nan)


__all__ = ["KINDS", "Picture", "kinds", "picture"]

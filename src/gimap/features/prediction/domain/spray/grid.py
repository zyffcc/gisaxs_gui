"""The cells the analysis works on: exit wavevector k_z,f = k₀ sin α_f against q_y (Physics and Methods 13.4).

A frame is binned from its pixels onto this grid, so neither the detector, its distance nor the beam centre matters
to the network or the model. Rows: 0.004 nm⁻¹ wide up to 0.25 nm⁻¹ (the Yoneda bands), logarithmic above, to
1.6 nm⁻¹. Columns: |q_y| on 128 logarithmic cells from 0.02 to 2.5 nm⁻¹ for each side, the negative side first.
The same grid as the training tools' (``tools/ml2d/physics/grid.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

FINE_TOP, FINE_STEP, TOP, COARSE_CELLS = 0.25, 0.004, 1.6, 35
QY_LOW, QY_HIGH, QY_CELLS = 0.02, 2.5, 128
HORIZON = 0.04
"""nm⁻¹: rows below (α_f under about 0.045° at 10 keV) see the sample's edge and shadow and are left out."""


@dataclass(frozen=True, eq=False)
class Grid:
    kz_edges: np.ndarray
    qy_edges: np.ndarray
    """Edges of one side (|q_y|)."""

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.kz_edges) - 1, 2 * (len(self.qy_edges) - 1)

    @property
    def rows(self) -> np.ndarray:
        """k_z,f of the row centres."""
        return 0.5 * (self.kz_edges[:-1] + self.kz_edges[1:])

    @property
    def side(self) -> np.ndarray:
        """|q_y| of one side's columns (geometric centres), from small to large."""
        return np.sqrt(self.qy_edges[:-1] * self.qy_edges[1:])

    @property
    def columns(self) -> np.ndarray:
        """Signed q_y of every column."""
        return np.concatenate([-self.side[::-1], self.side])

    def cell_area(self) -> np.ndarray:
        """Each cell's area in q (nm⁻²)."""
        side = np.diff(self.qy_edges)
        return np.outer(np.diff(self.kz_edges), np.concatenate([side[::-1], side]))


@lru_cache(maxsize=1)
def default_grid() -> Grid:
    fine = np.arange(0.0, FINE_TOP + 1e-9, FINE_STEP)
    coarse = np.geomspace(fine[-1], TOP, COARSE_CELLS + 1)[1:]
    grid = Grid(np.concatenate([fine, coarse]), np.geomspace(QY_LOW, QY_HIGH, QY_CELLS + 1))
    grid.kz_edges.setflags(write=False)
    grid.qy_edges.setflags(write=False)
    return grid


def both_sides(half: np.ndarray) -> np.ndarray:
    """A map of one side (rows, |q_y|) mirrored to both."""
    return np.concatenate([half[:, ::-1], half], axis=1)


def fold(cells: np.ndarray) -> np.ndarray:
    """Both sides of a map added up: (rows, 2n) to (rows, n), |q_y| from small to large."""
    half = cells.shape[1] // 2
    return cells[:, half:] + cells[:, :half][:, ::-1]


@dataclass(frozen=True, eq=False)
class Points:
    """The model's points of one frame: one per row and |q_y| (the model is the same on both sides)."""

    alpha_i: float
    """rad"""
    alpha_f: np.ndarray
    """(rows,) rad"""
    q_par: np.ndarray
    """(rows, side) in-plane q, nm⁻¹"""
    side: np.ndarray
    """(side,) |q_y|, nm⁻¹"""


def points(k0: float, alpha_deg: float, rows: np.ndarray, side: np.ndarray) -> Points:
    """The points at the rows' k_z,f and the columns' |q_y|."""
    alpha_f = np.arcsin(np.clip(rows / k0, 0.0, 1.0))
    cos_f = np.cos(alpha_f)[:, None]
    sin_2t = side[None, :] / (k0 * cos_f)
    q_x = k0 * (cos_f * np.sqrt(np.clip(1.0 - sin_2t**2, 0.0, 1.0)) - math.cos(math.radians(alpha_deg)))
    return Points(math.radians(alpha_deg), alpha_f, np.hypot(q_x, side[None, :]), side)


@dataclass(frozen=True, eq=False)
class Binning:
    """Which cell every pixel of one geometry falls in (−1: none); kept between the frames of a run."""

    grid: Grid
    cell: np.ndarray
    """(rows · columns of the detector,) int32"""

    def bin(self, frame: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(counts, valid pixels) per cell."""
        use = np.asarray(valid, bool).ravel() & (self.cell >= 0)
        cells = self.cell[use]
        size = self.grid.shape[0] * self.grid.shape[1]
        counts = np.bincount(cells, weights=np.asarray(frame, np.float64).ravel()[use], minlength=size)
        pixels = np.bincount(cells, minlength=size)
        return counts.reshape(self.grid.shape), pixels.reshape(self.grid.shape).astype(np.float64)


def binning(grid: Grid, k0: float, sin_exit: np.ndarray, q_y: np.ndarray) -> Binning:
    """``sin_exit``: sin α_f of every pixel (from the surface), ``q_y`` in nm⁻¹; pixels below the horizon or outside
    the grid belong to no cell."""
    k_z = k0 * np.asarray(sin_exit, float).ravel()
    q = np.asarray(q_y, float).ravel()
    rows, half = grid.shape[0], len(grid.qy_edges) - 1
    row = np.searchsorted(grid.kz_edges, k_z, side="right") - 1
    column = np.searchsorted(grid.qy_edges, np.abs(q), side="right") - 1
    inside = (k_z >= 0) & (row >= 0) & (row < rows) & (column >= 0) & (column < half)
    signed = np.where(q < 0, half - 1 - column, half + column)
    cell = np.where(inside, row * 2 * half + signed, -1).astype(np.int32)
    return Binning(grid, cell)


def ideal_pixels(grid: Grid, k0: float, pixel_over_distance: float) -> np.ndarray:
    """The pixels every cell would hold by its area in q: its area over a pixel's, (k₀ p / L)²."""
    return grid.cell_area() / (k0 * pixel_over_distance) ** 2


__all__ = ["Binning", "Grid", "HORIZON", "Points", "binning", "both_sides", "default_grid", "fold", "ideal_pixels",
           "points"]

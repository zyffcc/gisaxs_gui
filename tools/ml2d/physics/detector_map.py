"""Detector pixels → the cells of the network's grid (DERIVATION.md §2). NumPy only (it also runs in GIMaP's own
environment, where the frames are read).

Lab frame: beam along +x, z up; the sample surface is turned by α_i about y, normal n = (−sin α_i, 0, cos α_i). A
flat detector at distance L perpendicular to the beam; a pixel at (v, h) from the direct beam (v up, h across)
sees the exit direction d = (L, h, v)/r. Then, exactly,

    k_{z,f} = k₀ d·n = k₀ (v cos α_i − L sin α_i)/r,    q_y = k₀ h/r.

Pixel coordinates are pixel *centres* in the frame's own index units (the caller converts from GIMaP's canonical
corners-on-integers convention by subtracting 0.5 when needed). A cell sums the counts and the number of valid pixels
of the pixels whose centre falls in it.
"""

from __future__ import annotations

import math

import numpy as np


def exit_coordinates(shape, beam_row, beam_col, distance_mm, pixel_mm, alpha_i_deg, k0):
    rows, cols = shape
    i = np.arange(rows)[:, None]
    j = np.arange(cols)[None, :]
    v = (beam_row - i) * pixel_mm
    h = (j - beam_col) * pixel_mm
    r = np.sqrt(distance_mm ** 2 + h ** 2 + v ** 2)
    a = math.radians(alpha_i_deg)
    kz = k0 * (v * math.cos(a) - distance_mm * math.sin(a)) / r
    qy = k0 * h / r
    return kz, np.broadcast_to(qy, kz.shape)


def map_frame(counts, valid, grid, kz, qy):
    """(Y, N): counts and valid pixels per cell (grid.shape); pixels outside the grid are left out."""
    ny, nx = grid.shape
    half = nx // 2
    row = np.searchsorted(grid.kz_edges, kz, side="right") - 1
    a = np.abs(qy)
    col_half = np.searchsorted(grid.qy_edges, a, side="right") - 1
    inside = valid & (row >= 0) & (row < ny) & (col_half >= 0) & (col_half < half) & (kz >= 0)
    col = np.where(qy < 0, half - 1 - col_half, half + col_half)
    flat = row[inside] * nx + col[inside]
    y = np.bincount(flat, weights=np.asarray(counts, float)[inside], minlength=ny * nx).reshape(ny, nx)
    n = np.bincount(flat, minlength=ny * nx).reshape(ny, nx).astype(float)
    return y, n


__all__ = ["exit_coordinates", "map_frame"]

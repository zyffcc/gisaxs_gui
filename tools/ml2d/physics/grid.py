"""The energy- and distance-free cell grid the network reads (DERIVATION.md §2).

Rows: exit wavevector k_{z,f} = k₀ sin α_f, 0.004 nm⁻¹ wide up to 0.25 nm⁻¹ (the critical exit angles of CNF, water
and Si at 10 keV lie at 0.09–0.16 nm⁻¹), logarithmic above, to 1.6 nm⁻¹. Columns: both detector halves, |q_y| on
logarithmic cells from 0.02 to 2.5 nm⁻¹ per half, the −q_y half first (mirrored), so the image is symmetric about its
middle for an in-plane isotropic sample. Each cell is evaluated at ``sub`` × ``sub`` points and averaged, as a
detector cell averages its pixels (form factors of 80 nm wires oscillate within a cell at high q).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KZ_FINE_TOP, KZ_FINE_STEP, KZ_TOP = 0.25, 0.004, 1.6
QY_LOW, QY_HIGH, QY_CELLS = 0.02, 2.5, 128


KZ_COARSE_CELLS = 35


def kz_edges() -> np.ndarray:
    """63 cells of 0.004 nm⁻¹ to 0.25 nm⁻¹, then 35 logarithmic cells to 1.6 nm⁻¹ (98 rows)."""
    fine = np.arange(0.0, KZ_FINE_TOP + 1e-9, KZ_FINE_STEP)
    coarse = np.geomspace(fine[-1], KZ_TOP, KZ_COARSE_CELLS + 1)[1:]
    return np.concatenate([fine, coarse])


def qy_edges() -> np.ndarray:
    """Edges of one half (positive |q_y|)."""
    return np.geomspace(QY_LOW, QY_HIGH, QY_CELLS + 1)


@dataclass(frozen=True)
class Grid:
    kz_edges: np.ndarray
    qy_edges: np.ndarray  # one half

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.kz_edges) - 1, 2 * (len(self.qy_edges) - 1)

    def points(self, k0: float, alpha_i_deg: float, sub: int = 1):
        """(α_f rad, q_x, q_y) at ``sub`` × ``sub`` points of every cell: tensors (rows, cols, sub, sub); q_y signed,
        the −q_y half first. Points whose α_f or 2θ_f would not exist (k_z ≥ k₀ …) do not occur on this grid."""
        import torch  # (the grid's edges are used without PyTorch too: detector_map in GIMaP's environment)

        def inner(edges, log):
            lo, hi = edges[:-1], edges[1:]
            frac = (np.arange(sub) + 0.5) / sub
            if log:
                return np.exp(np.log(lo)[:, None] + (np.log(hi) - np.log(lo))[:, None] * frac)
            return lo[:, None] + (hi - lo)[:, None] * frac

        kz = inner(self.kz_edges, False)                       # (rows, sub)
        qy_half = inner(self.qy_edges, True)                    # (cols/2, sub)
        qy = np.concatenate([-qy_half[::-1, ::-1], qy_half])    # (cols, sub)
        af = np.arcsin(kz / k0)                                 # (rows, sub)
        cos_af = np.cos(af)[:, None, :, None]
        sin2t = qy[None, :, None, :] / (k0 * cos_af)
        cos2t = np.sqrt(1.0 - sin2t ** 2)
        qx = k0 * (cos_af * cos2t - math.cos(math.radians(alpha_i_deg)))
        af_full = np.broadcast_to(af[:, None, :, None], qx.shape)
        qy_full = np.broadcast_to(qy[None, :, None, :], qx.shape)
        t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float64)  # noqa: E731
        return t(af_full), t(qx), t(qy_full)

    def centres(self):
        """(k_z centres, signed q_y centres) for plotting."""
        kz = 0.5 * (self.kz_edges[:-1] + self.kz_edges[1:])
        half = np.sqrt(self.qy_edges[:-1] * self.qy_edges[1:])
        return kz, np.concatenate([-half[::-1], half])


def default_grid() -> Grid:
    return Grid(kz_edges(), qy_edges())


__all__ = ["Grid", "default_grid", "kz_edges", "qy_edges"]

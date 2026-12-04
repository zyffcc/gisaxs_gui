"""The four-channel DWBA amplitude of a particle at height z₀ in a layer of the stack (DERIVATION.md eq. 4.2):

    A = Σ_{a,b ∈ ±} c_a(α_i, z₀) c_b(α_f, z₀) F(q_x, q_y, a k_{z,j}(α_i) + b k_{z,j}(α_f))

c_+ is the down-going and c_− the up-going wave of the layer's field at z₀ (``stack.Fields.at``), at the incidence
and (reciprocity) at the exit angle; k_{z,j} is the layer's complex k_z. For a centrosymmetric particle (spheres,
lying cylinders) F(q_z) = F(−q_z), so the sign convention of the channels' q_z does not matter.
"""

from __future__ import annotations

from typing import Callable

import torch

from .stack import Fields


def amplitude(incident: Fields, exit_: Fields, layer: int, z0: torch.Tensor, qx: torch.Tensor, qy: torch.Tensor,
              form_factor: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """A on the exit grid. ``incident``: fields at α_i (batch shape ()), ``exit_``: fields at the exit angles of the
    grid (shape G…); z0 a scalar height (nm, ≤ top of ``layer``; ≥ 0 above the surface for the vacuum);
    qx, qy broadcastable to G…; ``form_factor(qx, qy, qz)`` complex."""
    z = torch.as_tensor(z0, dtype=torch.float64).reshape(1)
    di, ui = incident.at(layer, z)                     # (1,)
    df, uf = exit_.at(layer, z)                        # (G…, 1)
    di, ui = di.reshape(()), ui.reshape(())
    df, uf = df[..., 0], uf[..., 0]
    ki = incident.k[..., layer].reshape(())
    kf = exit_.k[..., layer]
    total = torch.zeros_like(df)
    for ci, si in ((di, 1.0), (ui, -1.0)):
        for cf, sf in ((df, 1.0), (uf, -1.0)):
            total = total + ci * cf * form_factor(qx, qy, si * ki + sf * kf)
    return total


__all__ = ["amplitude"]

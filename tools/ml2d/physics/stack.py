"""Fields in a layer stack by Parratt's recursion (DERIVATION.md §4.2), batched in PyTorch.

Layers from the top: 0 = vacuum (ambient), 1 … N−1 films of thickness d_j, N = substrate. In layer j the field of a
plane wave arriving from above at grazing angle α is

    E_j(z) = T_j e^{−i k_j (z − z_j)} + R_j e^{+i k_j (z − z_j)},   z_j − d_j ≤ z ≤ z_j,

with k_j = k₀ √(sin²α − 2δ_j + 2iβ_j) (Im ≥ 0), z_j the top of layer j and T_0 = 1 (z_0 = 0: the vacuum's field is
e^{−i k_0 z} + r e^{+i k_0 z}). The up-going wave is kept as ρ_j, its ratio to the down-going wave at the *bottom* of the
layer, so no exponential grows: E_j(z) = T_j [e^{−i k_j Δ} + ρ_j e^{i k_j (2 d_j + Δ)}] with Δ = z − z_j ≤ 0 … written
below without positive exponents of Im k. The exit field of the DWBA is the same function at α_f (reciprocity).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

CDTYPE = torch.complex128


def kz(k0: float, alpha_rad: torch.Tensor, delta: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """k_z in a layer: k₀ √(sin²α − 2δ + 2iβ) with Im ≥ 0; broadcasting α (…) against the layers (…, L)."""
    s2 = torch.sin(alpha_rad).to(torch.float64) ** 2
    arg = (s2[..., None] - 2.0 * delta) + 2j * beta
    root = torch.sqrt(arg.to(CDTYPE))
    root = torch.where(root.imag < 0, -root, root)
    return k0 * root


@dataclass
class Fields:
    """Parratt amplitudes of every layer for a batch of angles: tensors (…, L)."""

    k: torch.Tensor          # k_z in each layer
    T: torch.Tensor          # down-going amplitude at the top of each layer
    rho: torch.Tensor        # up/down ratio at the bottom of each layer (0 in the substrate)
    thickness: torch.Tensor  # d_j (L,), vacuum 0, substrate 0
    top: torch.Tensor        # z_j (L,): 0, −d_1, −d_1−d_2, …

    @property
    def r(self) -> torch.Tensor:
        """Reflection coefficient of the stack (vacuum: ρ_0 at z = 0)."""
        return self.rho[..., 0]

    def at(self, layer: int, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Down- and up-going wave at heights z in ``layer`` (z ≤ top; for the vacuum any z ≥ 0 above the
        surface): (T e^{−i k Δ}, T ρ e^{i k (2d + Δ)}) with Δ = z − z_j. Shapes broadcast (…, 1) against z."""
        k = self.k[..., layer, None]
        t = self.T[..., layer, None]
        rho = self.rho[..., layer, None]
        dz = (z - self.top[layer]).to(torch.float64)
        down = t * torch.exp(-1j * k * dz)
        if layer == 0:  # vacuum above the surface: e^{-ikz} + r e^{ikz}
            up = t * rho * torch.exp(1j * k * dz)
        else:
            up = t * rho * torch.exp(1j * k * (2.0 * self.thickness[layer] + dz))
        return down, up


def parratt(k0: float, alpha_rad: torch.Tensor, delta: torch.Tensor, beta: torch.Tensor,
            thickness: torch.Tensor) -> Fields:
    """Fields of a stack for angles ``alpha_rad`` (any shape …): δ, β, d of the layers (L,) or (…, L) with vacuum
    first (δ = β = 0, d = 0) and the substrate last (d ignored)."""
    delta = torch.as_tensor(delta, dtype=torch.float64)
    beta = torch.as_tensor(beta, dtype=torch.float64)
    thickness = torch.as_tensor(thickness, dtype=torch.float64).clone()
    thickness[..., 0] = 0.0
    thickness[..., -1] = 0.0
    k = kz(k0, alpha_rad, delta, beta)
    n = k.shape[-1]
    phase = torch.exp(1j * k * thickness)  # e^{i k d}: decays (Im k ≥ 0)
    rho = [None] * n
    rho[n - 1] = torch.zeros_like(k[..., 0])
    for j in range(n - 2, -1, -1):  # ratio at the bottom of layer j from the one below
        r = (k[..., j] - k[..., j + 1]) / (k[..., j] + k[..., j + 1])
        x_below = rho[j + 1] * phase[..., j + 1] ** 2  # up/down at the top of layer j+1
        rho[j] = (r + x_below) / (1.0 + r * x_below)
    t = [None] * n
    t[0] = torch.ones_like(k[..., 0])
    for j in range(n - 1):
        r = (k[..., j] - k[..., j + 1]) / (k[..., j] + k[..., j + 1])
        x_below = rho[j + 1] * phase[..., j + 1] ** 2
        t[j + 1] = t[j] * phase[..., j] * (1.0 + r) / (1.0 + r * x_below)
    if thickness.dim() != 1:
        raise ValueError("one stack per call: thickness (L,)")
    # z_0 = 0 (the surface), the first film starts there; a cumulative sum keeps the tops differentiable
    zero = torch.zeros(1, dtype=torch.float64, device=thickness.device)
    tops = torch.cat([zero, zero, -torch.cumsum(thickness[1:n - 1], dim=0)])[:n]
    return Fields(k=k, T=torch.stack(t, dim=-1), rho=torch.stack(rho, dim=-1), thickness=thickness, top=tops)


__all__ = ["CDTYPE", "Fields", "kz", "parratt"]

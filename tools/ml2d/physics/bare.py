"""A simulated bare frame I_pre (DERIVATION.md §6.2): what scatters before the first pulse, for training until
measured 7.3.3 bare frames exist. Not a model of any sample: a family of smooth, physically shaped backgrounds whose
parameters are drawn at random so that the network learns to use the bare-frame channel, not one shape of it.

    CNF film:   density fluctuations (Debye–Bueche, correlation length ξ_c) and fibril cross-sections (cylinders of
                radius r_f lying at random in the plane, ∝ [2J₁(q r_f)/(q r_f)]²/q_∥), weighted by the field
                intensities |E(α_i, z)|² |E(α_f, z)|² through the film (8 depth nodes)
    roughness:  C(q_∥) = ξ_r² / (1 + q_∥² ξ_r²)^{1+H} at the top interface, × |T(α_i)|² |T(α_f)|² of the stack
    beam path:  A_bp · d^{−p}, d = √(q_y² + (k_{z,f} + k_{z,i})²) the distance from the direct beam in q
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import shapes
from .stack import Fields


def cnf_film(incident: Fields, exit_: Fields, qx, qy, thickness: float, corr_length: float, fibril_radius: float,
             fibril_share: float, nodes: int = 8) -> torch.Tensor:
    """Scattering of the CNF film's inside (layer 1), per unit amplitude."""
    q_par = torch.sqrt(qx * qx + qy * qy)
    x, w = np.polynomial.legendre.leggauss(nodes)
    z = 0.5 * thickness * (x - 1.0)  # (−t, 0)
    out = torch.zeros(qx.shape, dtype=torch.float64)
    ki = incident.k[..., 1].reshape(())
    kf = exit_.k[..., 1]
    qz = (ki + kf).real
    q = torch.sqrt(q_par * q_par + qz * qz)
    db = corr_length ** 3 / (1.0 + (q * corr_length) ** 2) ** 2
    fib = (shapes.j1_ratio(q * fibril_radius).abs() ** 2) * fibril_radius ** 2 / torch.clamp(q_par, min=1e-3)
    shape = (1.0 - fibril_share) * db / corr_length ** 3 + fibril_share * fib / fibril_radius ** 2
    for zi, wi in zip(z, w):
        zt = torch.tensor([zi], dtype=torch.float64)
        ei = sum(incident.at(1, zt)).reshape(())
        ef = sum(exit_.at(1, zt))[..., 0]
        out += 0.5 * thickness * wi * (ei.abs() ** 2) * (ef.abs() ** 2)
    return out * shape / thickness


def roughness(incident: Fields, exit_: Fields, qx, qy, corr_length: float, hurst: float) -> torch.Tensor:
    """Diffuse scattering of the top interface, per unit amplitude: |T_i|²|T_f|² C(q_∥) (T at the top of layer 1)."""
    q_par = torch.sqrt(qx * qx + qy * qy)
    ti = (1.0 + incident.r).abs() ** 2
    tf = (1.0 + exit_.r).abs() ** 2
    return ti * tf * corr_length ** 2 / (1.0 + (q_par * corr_length) ** 2) ** (1.0 + hurst)


def beam_path(af, qy, k0: float, alpha_i_deg: float, power: float) -> torch.Tensor:
    d = torch.sqrt(qy * qy + (k0 * torch.sin(af) + k0 * math.sin(math.radians(alpha_i_deg))) ** 2)
    return d ** (-power)


__all__ = ["beam_path", "cnf_film", "roughness"]

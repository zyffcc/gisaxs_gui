"""Populations of particles in the DWBA (DERIVATION.md §5): size averages, in-plane orientation averages, the long-
wire limit, interference functions and the incoherent average over depth.

Every population gives, on the exit points of the grid, ⟨|A|²⟩ (number-weighted mean over sizes, orientations and
depths of the squared four-channel amplitude) and, for the decoupling approximation, |⟨A⟩|². Intensities are per
particle; the caller multiplies by the number per area.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import shapes
from .stack import Fields

_HERMITE_X, _HERMITE_W = np.polynomial.hermite_e.hermegauss(9)
_HERMITE_W = _HERMITE_W / _HERMITE_W.sum()
_HD_P = 7.0 / 3.0 - 4.0 * math.sqrt(3.0) / math.pi
_HD_X, _HD_W = np.polynomial.legendre.leggauss(64)
_HD_X, _HD_W = 0.5 * (_HD_X + 1.0), 0.5 * _HD_W


SIZE_SPAN, SIZE_SPACING = 3.0, 0.25


def size_nodes(span: float = SIZE_SPAN, spacing: float = SIZE_SPACING) -> tuple[np.ndarray, np.ndarray]:
    """x and number weights of a log-normal cut at ±``span`` widths: steps of ``spacing`` in x = ln(R/R̄)/s, weighted by
    the normal density (trapezoidal). Gauss–Hermite nodes sample the large spheres, which carry the intensity of a
    wide distribution (∝ R⁶ at small q) and oscillate with qR, too coarsely (version 4 of family "spheres")."""
    x = np.arange(-span, span + 1e-9, spacing)
    w = np.exp(-0.5 * x * x)
    w[[0, -1]] *= 0.5
    return x, w / w.sum()


def lognormal(median: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Radii and number weights of a log-normal distribution cut at ±3 widths (``size_nodes``)."""
    x, w = size_nodes()
    return median * np.exp(width * x), w


# ------------------------------------------------------------------------------------ interference functions

def paracrystal(q: torch.Tensor, spacing: float, omega: float) -> torch.Tensor:
    """Radial paracrystal of nearest-neighbour distance D and relative disorder ω (as iampred's s_para)."""
    f = torch.exp(-0.5 * (q * omega * spacing) ** 2)
    return (1 - f * f) / torch.clamp(1 - 2 * f * torch.cos(q * spacing) + f * f, min=1e-12)


def hard_discs(q: torch.Tensor, core: float, eta: float) -> torch.Tensor:
    """Hard-disc fluid of core diameter σ at packing fraction η (Rosenfeld; as iampred's s_hard_disc)."""
    y = q * core
    num = 1.0 + eta + 3.0 * _HD_P * eta ** 2 - _HD_P * eta ** 3
    c0 = -num / (1.0 - eta) ** 3
    s2 = 3.0 * eta ** 2 / 8.0 * (8.0 * (1.0 - 2.0 * _HD_P) + (25.0 - 9.0 * _HD_P) * _HD_P * eta
                                 - (7.0 - 3.0 * _HD_P) * _HD_P * eta ** 2) / num
    h = _HD_X / 2.0
    w2 = 2.0 * (np.arccos(h) - h * np.sqrt(1.0 - h * h)) / np.pi
    cx = torch.tensor(c0 * (1.0 + 4.0 * eta * (w2 - 1.0) + s2 * _HD_X) * _HD_W * _HD_X, dtype=torch.float64)
    j0 = torch.special.bessel_j0(y[..., None] * torch.tensor(_HD_X, dtype=torch.float64))
    cq = 2.0 * math.pi * (j0 * cx).sum(-1)
    return 1.0 / (1.0 - 4.0 * eta / math.pi * cq)


def fractal(q: torch.Tensor, r0: float, df: float, xi: float) -> torch.Tensor:
    """Mass-fractal clusters of building blocks of radius r₀, dimension d_f and cut-off ξ (Teixeira 1988)."""
    qq = torch.clamp(q, min=1e-9)
    term = df * math.gamma(df - 1.0) / (qq * r0) ** df
    return 1.0 + term * torch.sin((df - 1.0) * torch.atan(qq * xi)) / (1.0 + 1.0 / (qq * xi) ** 2) ** ((df - 1.0) / 2.0)


# ------------------------------------------------------------------------------------ channels

def _channels(incident: Fields, exit_: Fields, layer: int, z0: float):
    """(coefficient, q_z) of the four channels at height z0: tensors on the exit points."""
    z = torch.tensor([z0], dtype=torch.float64)
    di, ui = (v.reshape(()) for v in incident.at(layer, z))
    df_, uf = (v[..., 0] for v in exit_.at(layer, z))
    ki = incident.k[..., layer].reshape(())
    kf = exit_.k[..., layer]
    return [(di * df_, ki + kf), (ui * df_, -ki + kf), (di * uf, ki - kf), (ui * uf, -ki - kf)]


def _coherent(channels, form_factor) -> torch.Tensor:
    total = 0
    for coefficient, qz in channels:
        total = total + coefficient * form_factor(qz)
    return total


# ------------------------------------------------------------------------------------ populations

def spheres(incident: Fields, exit_: Fields, layer: int, heights, height_weights, qx, qy, radii, weights,
            contrast: complex):
    """⟨|A|²⟩ and |⟨A⟩|² of spheres (radii, number weights) whose centres are at ``heights`` (weights; one node =
    a fixed height; on the surface the height is each radius, pass ``heights=None``)."""
    mean_sq = torch.zeros(qx.shape, dtype=torch.float64)
    mean_a = torch.zeros(qx.shape, dtype=torch.complex128)
    nodes = [(None, 1.0)] if heights is None else list(zip(heights, height_weights))
    for z, wz in nodes:
        for radius, wr in zip(radii, weights):
            ch = _channels(incident, exit_, layer, float(radius) if z is None else float(z))
            a = contrast * _coherent(ch, lambda qz: shapes.sphere(qx, qy, qz, float(radius)))
            mean_sq += wz * wr * a.abs() ** 2
            mean_a += wz * wr * a
    return mean_sq, mean_a.abs() ** 2


def axial_von_mises(kappa: float, psi: float, nodes: int):
    """In-plane axis directions φ on [0, π) and weights of p(φ) ∝ exp(κ cos 2(φ − ψ)) (an axis, period π)."""
    phi = (np.arange(nodes) + 0.5) * math.pi / nodes
    w = np.exp(kappa * (np.cos(2 * (phi - psi)) - 1.0))
    return phi, w / w.sum()


def rods(incident: Fields, exit_: Fields, layer: int, height, qx, qy, radii, lengths, size_weights, phis, phi_weights,
         contrast: complex):
    """⟨|A|²⟩ of cylinders lying in the surface: sizes (radius, length, weight) and axis directions (φ, weight).
    ``height``: centre height (None on the surface: each radius)."""
    out = torch.zeros(qx.shape, dtype=torch.float64)
    for a, length, ws in zip(radii, lengths, size_weights):
        ch = _channels(incident, exit_, layer, float(a) if height is None else float(height))
        for phi, wp in zip(phis, phi_weights):
            if wp < 1e-6:
                continue
            p = torch.tensor(float(phi), dtype=torch.float64)
            amp = contrast * _coherent(ch, lambda qz: shapes.cylinder(qx, qy, qz, float(a), float(length), p))
            out += ws * wp * amp.abs() ** 2
    return out


def wires(incident: Fields, exit_: Fields, layer: int, height, qx, qy, radii, weights, density_along_beam: float,
          contrast: complex):
    """Long wires (length ≫ 2π/q_∥) per unit of wire volume (eq. 5.2): π a² · 2π p₂(0)/q_∥ · |Σ_ch c 2J₁(q_⊥a)/(q_⊥a)|²
    with q_⊥ = √(q_∥² + q_z²) in each channel and p₂(0) = p(0) + p(π) the density of axes along the beam
    (1/π for an isotropic deposit). Multiply by the wires' volume per area."""
    q_par = torch.sqrt(qx * qx + qy * qy)
    out = torch.zeros(qx.shape, dtype=torch.float64)
    for a, w in zip(radii, weights):
        ch = _channels(incident, exit_, layer, float(a) if height is None else float(height))
        amp = contrast * _coherent(ch, lambda qz: shapes.j1_ratio(
            torch.sqrt((q_par * q_par + qz.to(torch.complex128) ** 2)) * float(a)))
        out += w * math.pi * a * a * amp.abs() ** 2
    return out * (2.0 * math.pi * density_along_beam) / q_par


def depth_nodes(film_thickness: float, length: float, radius: float, nodes: int = 8):
    """Centre heights (film top at 0, negative inside) and weights of p(z) ∝ exp(z/ℓ) on [−t_f + R, −R]
    (Gauss–Legendre); a sphere thicker than the film sits in its middle."""
    lo, hi = -film_thickness + radius, -radius
    if lo > hi:
        lo = hi = -0.5 * film_thickness
    x, w = np.polynomial.legendre.leggauss(nodes)
    z = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
    density = np.exp(z / max(length, 1e-3))
    weights = w * density
    return z, weights / weights.sum()


__all__ = ["axial_von_mises", "depth_nodes", "fractal", "hard_discs", "lognormal", "paracrystal", "rods",
           "spheres", "wires"]

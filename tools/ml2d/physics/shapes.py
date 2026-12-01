"""Born form factors (origin at the centre) for complex q (DERIVATION.md §5): q_z inside an absorbing or evanescent
layer is complex, so every function takes complex arguments.

    sphere:    F = V Φ(qR),  Φ(x) = 3 (sin x − x cos x)/x³,  q = √(q_x² + q_y² + q_z²)
    cylinder:  F = π a² L · [2 J₁(q_⊥ a)/(q_⊥ a)] · sinc(q_u L/2),  axis u = (cos φ, sin φ, 0) in the surface,
               q_u = q_x cos φ + q_y sin φ,  q_⊥² = q_x² + q_y² + q_z² − q_u²
"""

from __future__ import annotations

import math

import torch

_SERIES_TERMS = 50
_SERIES_LIMIT = 16.0


def _csqrt(x2: torch.Tensor) -> torch.Tensor:
    root = torch.sqrt(x2.to(torch.complex128))
    return torch.where(root.real < 0, -root, root)


def sphere_shape(x: torch.Tensor) -> torch.Tensor:
    """Φ(x) = 3(sin x − x cos x)/x³ for complex x (Φ(0) = 1), series below |x| = 0.05."""
    x = x.to(torch.complex128)
    small = x.abs() < 0.05
    xs = torch.where(small, torch.ones_like(x), x)
    full = 3.0 * (torch.sin(xs) - xs * torch.cos(xs)) / xs ** 3
    x2 = x * x
    series = 1.0 - x2 / 10.0 + x2 * x2 / 280.0 - x2 * x2 * x2 / 15120.0
    return torch.where(small, series, full)


def j1_ratio(x: torch.Tensor) -> torch.Tensor:
    """2 J₁(x)/x for complex x (Re x ≥ 0 taken), 1 at 0: power series for |x| ≤ 10, Hankel's expansion above."""
    x = x.to(torch.complex128)
    x = torch.where(x.real < 0, -x, x)
    half2 = (x / 2.0) ** 2
    term = torch.ones_like(x)
    series = torch.ones_like(x)
    for k in range(1, _SERIES_TERMS):
        term = term * (-half2) / (k * (k + 1))
        series = series + term
    big = x.abs() > _SERIES_LIMIT
    xb = torch.where(big, x, torch.full_like(x, _SERIES_LIMIT + 1.0))
    inv = 1.0 / (8.0 * xb)
    # Hankel, ν = 1 (μ = 4ν² = 4): P = 1 − (μ−1)(μ−9)/(2!(8x)²) + (μ−1)(μ−9)(μ−25)(μ−49)/(4!(8x)⁴),
    #                                Q = (μ−1)/(8x) − (μ−1)(μ−9)(μ−25)/(3!(8x)³)
    p = 1.0 + 7.5 * inv ** 2 - 590.625 * inv ** 4
    q = 3.0 * inv - 52.5 * inv ** 3
    chi = xb - 0.75 * math.pi
    j1 = torch.sqrt(2.0 / (math.pi * xb)) * (p * torch.cos(chi) - q * torch.sin(chi))
    return torch.where(big, 2.0 * j1 / xb, series)


def sinc(x: torch.Tensor) -> torch.Tensor:
    x = x.to(torch.complex128)
    small = x.abs() < 1e-4
    xs = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1.0 - x * x / 6.0, torch.sin(xs) / xs)


def sphere(qx: torch.Tensor, qy: torch.Tensor, qz: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """F of a sphere (nm³), complex; shapes broadcast."""
    q = _csqrt(qx * qx + qy * qy + qz.to(torch.complex128) ** 2)
    volume = 4.0 / 3.0 * math.pi * radius ** 3
    return volume * sphere_shape(q * radius)


def cylinder(qx, qy, qz, radius, length, phi) -> torch.Tensor:
    """F of a cylinder lying in the surface with its axis at in-plane angle ``phi`` from the beam (x), complex."""
    qu = qx * torch.cos(phi) + qy * torch.sin(phi)
    qperp = _csqrt(qx * qx + qy * qy + qz.to(torch.complex128) ** 2 - qu * qu)
    volume = math.pi * radius ** 2 * length
    return volume * j1_ratio(qperp * radius) * sinc(qu * length / 2.0)


__all__ = ["cylinder", "j1_ratio", "sinc", "sphere", "sphere_shape"]

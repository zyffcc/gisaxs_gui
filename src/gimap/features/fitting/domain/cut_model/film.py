"""Particles inside the top film: the four channels of the film's own field (Physics and Methods 9.21).

The sample from the top: vacuum, the film the particles are in (n₁ = 1 − δ₁ + iβ₁, thickness t, or thicker than the
beam reaches), any layers under it, the substrate. At depth d below the film's top, the field of a wave arriving at
the grazing angle α is

    ψ(d) = T e^{iKd} + R e^{iK(t − d)},   T = t₀₁ / (1 + r₀₁ r₁ e^{2iKt}),   R = r₁ e^{iKt} T,

K = k √(sin²α − 2δ₁ + 2iβ₁) (Im K ≥ 0), t₀₁ = 2k_z / (k_z + K), r₀₁ = (k_z − K) / (k_z + K), k_z = k sin α, and r₁ the
reflection of what lies under the film, seen from inside it (``reflectivity.reflection_inside``). A thick film has
R = 0. Every exponential is at most 1 in modulus, so nothing overflows in a thick, absorbing film.

The amplitude of a particle centred at depth d₀ sums four channels (incident and exit wave each down- or up-going;
the exit wave by reciprocity, not conjugated):

    A = Σ_μ C_μ(d₀) F(q, Q_μ),   Q = (K_f + K_i, K_f − K_i, K_i − K_f, −K_f − K_i),
    C = (T_f T_i e^{iQ₁d₀}, T_f R_i e^{iK_f d₀ + iK_i(t − d₀)}, R_f T_i e^{iK_f(t − d₀) + iK_i d₀},
         R_f R_i e^{iQ₁(t − d₀)}),

with F the form factor about the particle's centre at the complex Q_μ: refraction (Re K) and absorption or the
evanescent wave below the film's critical angle (Im K) both enter.

Placements:

* ``depth``: every particle centred at the depth ``depth_nm``; C C^H is the 4 × 4 matrix of the four channels.
* ``spread``: centres uniform in depth over the part of the film a particle fits in, [h, t − h] for a half-height h
  (R of a sphere, H/2 of an upright cylinder). The depth average of C_μ C_ν* is closed in form:
  M_μν = (C_μ C_ν*(d_hi) − C_μ C_ν*(d_lo)) / (i (Q_μ − Q_ν*) (d_hi − d_lo)), a series where the exponent is small.
  In a thick film only T e^{iKd} is left and M₁₁ = |T_i T_f|² e^{−2γh} / (2γ), γ = Im(K_i + K_f).

Sizes whose particles do not fit in the film (2h > t, or h > min(d₀, t − d₀) at one depth) are left out and the
other sizes' number weights renormalised (``clipped_share``).

The structure factor orders particles at the same depth; particles at different depths add without interference
(each depth a layer of its own, as the LMA has it). The decoupling approximation's coherent term is then the depth
integral of |Σ_n ρ_n(d) A_n(d)|² / ρ(d), ρ_n(d) the number density of size n at depth d (w_n / (t − 2h_n) on
[h_n, t − h_n]; w_n on [h_n, ∞) in a thick film) and ρ = Σ ρ_n. Between consecutive half-heights the sizes present do
not change, so the integral is a sum of the closed-form M over those slabs (``coherent_slices``). One size gives
C = P̂ (the DA is the LMA), and P̂ − C ≥ 0, so T = P̂ + C (S − 1) ≥ 0 for S ≥ 0.

Families: spheres and upright cylinders. On a horizontal cut an upright cylinder's radial factor does not depend on
Q, so the film changes only its scale, and the share of its coherent term only through a spread of its heights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import sizes
from .reflectivity import Layer, reflection_inside

UNSUPPORTED = ("Inside the top layer GIMaP evaluates spheres and upright cylinders only: choose those, or place the "
               "particles on the top surface")
NO_ROOM = "No particle of this size distribution fits in the film: make the film thicker or the particles smaller"
LOSSLESS = ("Above its critical angle a layer thicker than the beam reaches needs an absorption β above 0: enter "
            "the layer's β, or its thickness")
PLACEMENTS = ("spread", "depth")
FAMILIES = ("sphere", "vertical_cylinder")
SERIES = 1e-3
"""Below this |i (Q_μ − Q_ν*) Δd| the closed-form depth average is replaced by its series."""


@dataclass(frozen=True)
class Film:
    """The top film the particles are in, with optical constants at the cut's wavelength."""
    delta: float
    beta: float
    thickness_nm: Optional[float] = None
    """``None``: thicker than the beam reaches (no wave comes back from under it)."""
    placement: str = "spread"
    depth_nm: float = 0.0
    """The depth of every particle's centre below the film's top (``placement == "depth"``)."""

    def __post_init__(self):
        if not (math.isfinite(self.delta) and self.delta > 0 and math.isfinite(self.beta) and self.beta >= 0):
            raise ValueError("The film needs δ > 0 and β ≥ 0")
        if self.thickness_nm is not None and not (math.isfinite(self.thickness_nm) and self.thickness_nm > 0):
            raise ValueError("The film's thickness must be > 0 nm (or left out for a thick film)")
        if self.placement not in PLACEMENTS:
            raise ValueError(f"Unknown placement {self.placement!r} (one of {', '.join(PLACEMENTS)})")
        if self.placement == "depth" and not (math.isfinite(self.depth_nm) and self.depth_nm > 0):
            raise ValueError("Particles at one depth need that depth > 0 nm")
        if (self.placement == "depth" and self.thickness_nm is not None
                and not self.depth_nm < self.thickness_nm):
            raise ValueError("The particles' depth must lie inside the film")

    @property
    def thick(self) -> bool:
        return self.thickness_nm is None

    @property
    def critical_angle_deg(self) -> float:
        return math.degrees(math.sqrt(2.0 * self.delta))

    @property
    def room(self) -> Optional[float]:
        """The largest half-height that fits (nm): None for particles spread through a thick film (no limit)."""
        if self.placement == "spread":
            return None if self.thick else 0.5 * float(self.thickness_nm)
        return self.depth_nm if self.thick else min(self.depth_nm, float(self.thickness_nm) - self.depth_nm)

    def fits(self, half_height) -> np.ndarray:
        """Whether particles of half-height h (nm) lie inside the film (at the depth, or somewhere for ``spread``)."""
        h = np.asarray(half_height, float)
        top = math.inf if self.thick else float(self.thickness_nm)
        if self.placement == "depth":
            return (h > 0) & (h <= self.depth_nm) & (h <= top - self.depth_nm)
        return (h > 0) & (2.0 * h <= top)


@dataclass(frozen=True)
class Channels:
    """The film's field for the incident and the exit angle of one cut (K, T and R of each)."""
    k_i: complex
    k_f: complex
    down_i: complex
    up_i: complex
    down_f: complex
    up_f: complex
    thickness: Optional[float]

    @property
    def waves(self) -> np.ndarray:
        """Q_μ of the four channels."""
        return np.array([self.k_f + self.k_i, self.k_f - self.k_i, self.k_i - self.k_f, -self.k_f - self.k_i])

    def coefficients(self, depth) -> np.ndarray:
        """C_μ at the centre depths ``depth`` (n,): (n, 4)."""
        d = np.asarray(depth, float)[:, None]
        k_i, k_f = self.k_i, self.k_f
        first = self.down_f * self.down_i * np.exp(1j * (k_f + k_i) * d)
        if self.thickness is None:
            zero = np.zeros_like(first)
            return np.concatenate([first, zero, zero, zero], axis=1)
        t = self.thickness
        return np.concatenate([
            first,
            self.down_f * self.up_i * np.exp(1j * k_f * d + 1j * k_i * (t - d)),
            self.up_f * self.down_i * np.exp(1j * k_f * (t - d) + 1j * k_i * d),
            self.up_f * self.up_i * np.exp(1j * (k_f + k_i) * (t - d)),
        ], axis=1)

    def depth_average(self, low, high) -> tuple[np.ndarray, np.ndarray]:
        """(M (n, 4, 4), ⟨C⟩ (n, 4)): the average over centres uniform in [low, high] (n,) of C_μ C_ν* and of C_μ;
        in a thick film (``high`` ignored) the integral over [low, ∞) of C₁ C₁* (⟨C⟩ is then not defined: NaN)."""
        low = np.asarray(low, float)
        if self.thickness is None:
            first = self.coefficients(low)[:, 0]
            gamma = self.decay
            matrix = np.zeros((low.size, 4, 4), dtype=complex)
            matrix[:, 0, 0] = np.abs(first) ** 2 / gamma
            return matrix, np.full((low.size, 4), np.nan + 0j)
        high = np.asarray(high, float)
        width = (high - low)[:, None, None]
        top, bottom = self.coefficients(high), self.coefficients(low)
        waves = self.waves
        exponent = 1j * (waves[:, None] - np.conj(waves)[None, :]) * width  # (n, 4, 4)
        outer_top = top[:, :, None] * np.conj(top)[:, None, :]
        outer_bottom = bottom[:, :, None] * np.conj(bottom)[:, None, :]
        small = np.abs(exponent) < SERIES
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = (outer_top - outer_bottom) / exponent
        if np.any(small):
            middle = self.coefficients(0.5 * (low + high))
            outer_middle = middle[:, :, None] * np.conj(middle)[:, None, :]
            half = 0.5 * exponent
            series = outer_middle * (1.0 + half * half / 6.0 + half ** 4 / 120.0)
            matrix = np.where(small, series, matrix)
        linear = 1j * waves[None, :] * width[:, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = (top - bottom) / linear
        small = np.abs(linear) < SERIES
        if np.any(small):
            middle = self.coefficients(0.5 * (low + high))
            half = 0.5 * linear
            mean = np.where(small, middle * (1.0 + half * half / 6.0), mean)
        return matrix, mean

    @property
    def decay(self) -> float:
        """2 Im(K_i + K_f): the decay of |C₁|² with depth in a thick film (nm⁻¹)."""
        gamma = 2.0 * (self.k_i + self.k_f).imag
        if not gamma > 0:
            raise ValueError(LOSSLESS)
        return gamma

    def at_depth(self, depth: float, rows: int) -> tuple[np.ndarray, np.ndarray]:
        """(M, ⟨C⟩) of particles all centred at ``depth``."""
        coefficients = self.coefficients(np.full(rows, float(depth)))
        return coefficients[:, :, None] * np.conj(coefficients)[:, None, :], coefficients


def channels(k: float, alpha_i_deg: float, alpha_f_deg: float, film: Film, delta: float, beta: float,
             layers: tuple[Layer, ...] = ()) -> Channels:
    """The film's field at the cut's two angles; ``delta``, ``beta`` and ``layers``: what lies under the film."""
    def field(angle_deg):
        sine = math.sin(math.radians(angle_deg))
        outside = complex(k * sine)
        inside = k * np.sqrt(complex(sine * sine - 2.0 * film.delta, 2.0 * film.beta + 0.0))  # (+0.0: Im K ≥ 0)
        r01, t01 = (outside - inside) / (outside + inside), 2.0 * outside / (outside + inside)
        if film.thick:
            return inside, t01, 0j
        t = float(film.thickness_nm)
        below = reflection_inside(k, angle_deg, film.delta, film.beta, delta, beta, layers)
        down = t01 / (1.0 + r01 * below * np.exp(2j * inside * t))
        return inside, down, below * np.exp(1j * inside * t) * down

    k_i, down_i, up_i = field(alpha_i_deg)
    k_f, down_f, up_f = field(alpha_f_deg)
    return Channels(k_i, k_f, down_i, up_i, down_f, up_f, None if film.thick else float(film.thickness_nm))


def sphere_amplitude(square) -> np.ndarray:
    """3 (sin x − x cos x) / x³ at x² = ``square`` (complex), the series where |x| is small (also where x² passes
    through 0 at a finite q below the film's critical angle)."""
    square = np.asarray(square, dtype=complex)
    x = np.sqrt(square)
    small = np.abs(x) < 0.05
    safe = np.where(small, 1.0, x)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        exact = 3.0 * (np.sin(safe) - safe * np.cos(safe)) / safe ** 3
    series = 1.0 - square / 10.0 + square ** 2 / 280.0 - square ** 3 / 15120.0
    return np.where(small, series, exact)


def axial_amplitude(wave) -> np.ndarray:
    """sin(x/2) / (x/2) at the complex x = Q H (the factor of an upright cylinder of height H along z)."""
    x = 0.5 * np.asarray(wave, dtype=complex)
    small = np.abs(x) < 1e-4
    safe = np.where(small, 1.0, x)
    with np.errstate(over="ignore"):
        return np.where(small, 1.0 - x * x / 6.0, np.sin(safe) / safe)


def _placement(film: Film, ch: Channels, half: np.ndarray):
    """(M, ⟨C⟩) for particles of half-heights ``half`` (n,)."""
    if film.placement == "depth":
        return ch.at_depth(film.depth_nm, half.size)
    top = math.inf if film.thick else float(film.thickness_nm)
    return ch.depth_average(half, top - half)


def _kept(film: Film, half, weights) -> tuple[np.ndarray, np.ndarray]:
    """Weights (B, n) of the sizes that fit, renormalised per row, and the share of the intensity left out."""
    keep = film.fits(half)
    kept = np.where(keep, weights, 0.0)
    total = kept.sum(axis=-1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError(NO_ROOM)
    return kept / total, keep


def clipped_share(family: str, law: str, radius: float, spread: float, film: Film, height: float = 10.0,
                  height_spread: float = 0.0) -> float:
    """The share of the population's intensity (by V² at q = 0) in sizes that do not fit in the film."""
    power = 6 if family == "sphere" else 4
    radii, weights = sizes.nodes(law, radius, spread, power=power, panels=64)
    if family == "sphere":
        intensity = weights[0] * radii[0] ** power
        keep = film.fits(radii[0])
    else:
        heights, h_weights = sizes.nodes(law, height, height_spread, power=2, panels=64)
        intensity = np.outer(weights[0] * radii[0] ** 4, h_weights[0] * heights[0] ** 2).sum(axis=0)
        keep = film.fits(0.5 * heights[0])
    total = intensity.sum()
    return float(intensity[~keep].sum() / total) if total > 0 else 0.0


def sphere_average(q, radii, weights, film: Film, ch: Channels,
                   coherent: bool) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Number-weighted P̂ (and C) of spheres of radii (B, n) and weights (B, n) in the film: (B, len(q)) each."""
    q = np.asarray(q, float)
    waves = ch.waves
    rows = radii.shape[0]
    form = np.empty((rows, q.size))
    coh = np.empty_like(form) if coherent else None
    for row in range(rows):
        r = radii[row]
        w, keep = _kept(film, r, weights[row])
        r, w = r[keep], w[keep]
        matrix, _mean = _placement(film, ch, r)
        amplitude = sphere_amplitude((q[None, None, :] ** 2 + waves[None, :, None] ** 2)
                                     * (r[:, None, None] ** 2))  # (n, 4, q)
        v2 = w * r ** 6
        norm = v2.sum()
        mixed = np.einsum("nmv,nvq->nmq", matrix, np.conj(amplitude))
        form[row] = np.maximum(np.einsum("n,nmq,nmq->q", v2, amplitude, mixed).real / norm, 0.0)
        if coherent:
            coh[row] = coherent_slices(film, ch, r, w, r[:, None, None] ** 3 * amplitude) / norm
    return form, coh


def coherent_slices(film: Film, ch: Channels, half, weights, amplitudes) -> np.ndarray:
    """The DA's coherent term (q,) of particles that interfere with those at their own depth only (module docstring):
    the depth integral of |Σ_n ρ_n(d) Σ_μ C_μ(d) a_nμ|² / ρ(d). ``half`` (n,) half-heights, ``weights`` (n,) number
    weights of the sizes that fit, summing to 1, ``amplitudes`` (n, 4, q) of one particle of each size."""
    half, weights = np.asarray(half, float), np.asarray(weights, float)
    if film.placement == "depth":
        c = ch.coefficients(np.array([film.depth_nm]))[0]
        total = np.einsum("n,m,nmq->q", weights, c, amplitudes)
        return total.real ** 2 + total.imag ** 2
    order = np.argsort(half, kind="stable")
    half, weights, amplitudes = half[order], weights[order], amplitudes[order]
    if film.thick:  # only C₁, |C₁|² = |T_i T_f|² e^{−γd}: slabs [h_j, h_j+1) and [h_last, ∞)
        gamma = ch.decay
        ends = np.append(half[1:], np.inf)
        slab = abs(ch.down_f * ch.down_i) ** 2 * np.exp(-gamma * half) * -np.expm1(-gamma * (ends - half)) / gamma
        present = np.cumsum(weights[:, None] * amplitudes[:, 0, :], axis=0)
        return np.sum(slab[:, None] * (present.real ** 2 + present.imag ** 2) / np.cumsum(weights)[:, None], axis=0)
    t = float(film.thickness_nm)
    edge = t - 2.0 * half <= 1e-12 * t  # sizes that just fit: all at the middle depth, where they are the only ones
    boundary = 0.0
    if edge.any():
        c = ch.coefficients(np.array([0.5 * t]))[0]
        amplitude = np.einsum("n,m,nmq->q", weights[edge], c, amplitudes[edge])
        boundary = (amplitude.real ** 2 + amplitude.imag ** 2) / weights[edge].sum()
        if edge.all():
            return boundary
        half, weights, amplitudes = half[~edge], weights[~edge], amplitudes[~edge]
    density = weights / (t - 2.0 * half)
    slabs = np.empty((half.size, 4, 4), dtype=complex)  # ∫ C C^H over the depths where sizes 0..j are present
    if half.size > 1:
        lower, _m = ch.depth_average(half[:-1], half[1:])
        upper, _m = ch.depth_average(t - half[1:], t - half[:-1])
        slabs[:-1] = (lower + upper) * np.diff(half)[:, None, None]
    middle, _m = ch.depth_average(half[-1:], t - half[-1:])
    slabs[-1] = middle[0] * (t - 2.0 * half[-1])
    rho = np.cumsum(density)
    mean = np.cumsum(density[:, None, None] * amplitudes, axis=0) / rho[:, None, None]  # Σ_n≤j ρ_n a_n / ρ  (n, 4, q)
    total = np.einsum("j,jmv,jmq,jvq->q", rho, slabs, mean, np.conj(mean))
    return np.maximum(total.real, 0.0) + boundary


def cylinder_scale(law: str, height, height_spread, film: Film, ch: Channels) -> tuple[np.ndarray, np.ndarray]:
    """(G, G_coh) per row: the factors an upright cylinder's radial P̂ and C take in the film, ⟨H² s M s^H⟩ / ⟨H²⟩
    and the depth integral of |Σ ρ_H H C s|² / ρ over ⟨H²⟩ (s_μ = sin(Q_μ H/2)/(Q_μ H/2); ``coherent_slices``),
    number-weighted; G_coh = G for one height."""
    height, height_spread = sizes._arrays(height, height_spread)
    extent = sizes.extent(law, height, height_spread, power=2)
    q_top = float(np.max(np.abs(ch.waves)))
    panels = int(np.max(sizes.panel_counts(q_top, extent)))
    heights, h_weights = sizes.nodes(law, height, height_spread, power=2, panels=panels)
    waves = ch.waves
    scale, coherent = np.empty(height.size), np.empty(height.size)
    for row in range(height.size):
        h = heights[row]
        w, keep = _kept(film, 0.5 * h, h_weights[row])
        h, w = h[keep], w[keep]
        matrix, _mean = _placement(film, ch, 0.5 * h)
        axial = axial_amplitude(h[:, None] * waves[None, :])  # (n, 4)
        norm = np.sum(w * h * h)
        scale[row] = np.einsum("n,nm,nmv,nv->", w * h * h, axial, matrix, np.conj(axial)).real / norm
        coherent[row] = coherent_slices(film, ch, 0.5 * h, w, (h[:, None] * axial)[:, :, None])[0] / norm
    return scale, coherent


__all__ = ["FAMILIES", "LOSSLESS", "NO_ROOM", "PLACEMENTS", "Channels", "Film", "axial_amplitude", "channels",
           "clipped_share", "coherent_slices", "cylinder_scale", "sphere_amplitude", "sphere_average"]

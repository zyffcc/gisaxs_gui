"""The 2D pattern of particles in a layered sample the user describes (Physics and Methods 13.6), numpy only.

The physics of the spray model (``pattern.py``) for any stack: vacuum on top, films of (δ, β, thickness), a substrate.
One population of particles — spheres, or spheroids of aspect ratio ε = half-height / in-plane radius — log-normal in
radius (the spray model's 25 size nodes), lies in one layer of the stack, the "host": on the sample's surface
(host 0), in a film, or in the substrate. A particle rests on the bottom of its layer or hangs from its top, raised
from there by a ``lift``; every particle is taken to lie inside its layer, whose fields are used at its centre.

Its scattering is the distorted-wave Born approximation with the four channels of the host layer, the decoupling
approximation over the sizes and a radial paracrystal of mean distance D and relative disorder ω (none: dilute
particles). The instrument smears the exit angle with a Gaussian core and, optionally, a broader Gaussian tail, and
its exit angles may be off by a constant (an error in the direct beam's height or in α_i). A cell's expected rate is
scale × (smeared scattering) + a flat background; ``layered_fit.py`` fits it to one frame.

The parameters (``values``): ``R`` (median in-plane radius, nm), ``s`` (log-normal width; 0: one size), ``aspect``
(ε), ``D`` (nm; 0: no paracrystal), ``omega``, ``lift`` (nm), ``smear`` (σ of the core, deg), ``tail`` (σ of the
tail, deg), ``tail_share``, ``af_shift`` (deg, added to the exit angles of the cells), and for every film
``t_<name>`` (thickness, nm) and ``rho_<name>`` (a factor on its δ and β).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .fields import Layers, parratt
from .optics import Index
from .pattern import paracrystal, size_nodes, sphere_shape

DEFAULTS = {"s": 0.0, "aspect": 1.0, "D": 0.0, "omega": 0.25, "lift": 0.0, "smear": 0.0, "tail": 0.05,
            "tail_share": 0.0, "af_shift": 0.0}
"""The values of the parameters a description leaves out."""
SHAPES = ("sphere", "spheroid")
RESTING = ("bottom", "top")
_SIZE_X, _SIZE_W = size_nodes()
_PARTICLE = ("R", "s", "aspect", "lift", "af_shift")
_KEPT = 8


@dataclass(frozen=True)
class Film:
    name: str
    index: Index
    thickness: float
    """nm"""


@dataclass(frozen=True)
class Sample:
    """The stack from the top (vacuum is above the first film) and where the particles are."""

    films: tuple[Film, ...]
    substrate: Index
    particles: Index
    host: int = 0
    """0: on the sample's surface; 1…len(films): in that film (from the top); len(films) + 1: in the substrate"""
    resting: str = "bottom"
    """"bottom": on the lower interface of the host layer; "top": hanging from its upper interface"""
    shape: str = "spheroid"

    def __post_init__(self) -> None:
        last = len(self.films) + 1
        if not 0 <= self.host <= last:
            raise ValueError(f"host layer {self.host} is not in a stack of {len(self.films)} films")
        if self.resting not in RESTING or self.shape not in SHAPES:
            raise ValueError(f"resting {self.resting!r} or shape {self.shape!r} unknown")
        if (self.host == 0 and self.resting == "top") or (self.host == last and self.resting == "bottom"):
            raise ValueError("particles on the surface rest on its bottom, particles in the substrate hang from its top")
        if len({film.name for film in self.films}) != len(self.films):
            raise ValueError("every film needs its own name")

    def layers(self, values: dict) -> Layers:
        rows = [(0.0, 0.0, 0.0)]
        for film in self.films:
            density = values.get(f"rho_{film.name}", 1.0)
            rows.append((density * film.index.delta, density * film.index.beta,
                         values.get(f"t_{film.name}", film.thickness)))
        return rows + [(self.substrate.delta, self.substrate.beta, 0.0)]

    def parameters(self) -> tuple[str, ...]:
        """The names of every parameter of this sample."""
        names = ["R", "s", "D", "omega", "lift", "smear", "tail", "tail_share", "af_shift"]
        if self.shape == "spheroid":
            names.insert(2, "aspect")
        return tuple(names + [f"{kind}_{film.name}" for film in self.films for kind in ("t", "rho")])


def full(values: dict) -> dict:
    """``values`` with the defaults of what they leave out."""
    return {**DEFAULTS, **values}


def smearing(alpha_f_deg: np.ndarray, core: float, tail: float = 0.05, tail_share: float = 0.0) -> np.ndarray:
    """The exit-angle smear as a matrix over the rows (each row of it adds up to 1): a Gaussian core of σ ``core``
    and a Gaussian tail of σ ``tail`` with the share ``tail_share`` (all in degrees; a core of 0: no smear)."""
    difference = alpha_f_deg[:, None] - alpha_f_deg[None, :]

    def gauss(sigma: float) -> np.ndarray:
        if sigma <= 0.0:
            return np.eye(len(alpha_f_deg))
        kernel = np.exp(-0.5 * (difference / sigma) ** 2)
        return kernel / kernel.sum(1, keepdims=True)

    matrix = gauss(core)
    if tail_share > 0.0:
        matrix = (1.0 - tail_share) * matrix + tail_share * gauss(tail)
    return matrix


class LayeredPattern:
    """The pattern of ``sample`` at the incidence ``alpha_i_deg`` on cells with exit angles ``alpha_f_deg`` (rows,)
    and in-plane |q| ``q_par`` (rows, columns) in nm⁻¹; ``k0`` = 2π/λ in nm⁻¹. It keeps its last particle sums, so a
    change of the paracrystal or the instrument costs no form factor."""

    def __init__(self, sample: Sample, k0: float, alpha_i_deg: float, alpha_f_deg: np.ndarray, q_par: np.ndarray):
        self.sample, self.k0, self.alpha_i_deg = sample, float(k0), float(alpha_i_deg)
        self.alpha_f_deg = np.asarray(alpha_f_deg, float)
        self.q_par = np.asarray(q_par, float)
        if self.q_par.shape[0] != len(self.alpha_f_deg):
            raise ValueError("q_par needs one row per exit angle")
        self._kept: OrderedDict = OrderedDict()

    def scattering(self, values: dict) -> np.ndarray:
        """Scattering per particle (rows, columns), before the smear: ⟨|A|²⟩ + |⟨A⟩|² (S − 1)."""
        values = full(values)
        square, mean = self.particles(values)
        if values["D"] <= 0.0:
            return square
        return square + mean * (paracrystal(self.q_par, values["D"], values["omega"]) - 1.0)

    def smeared(self, values: dict) -> np.ndarray:
        """The scattering per particle as the detector sees it (rows, columns)."""
        values = full(values)
        matrix = smearing(self.alpha_f_deg, values["smear"], values["tail"], values["tail_share"])
        return matrix @ self.scattering(values)

    def particles(self, values: dict) -> tuple[np.ndarray, np.ndarray]:
        """⟨|A|²⟩ and |⟨A⟩|² per particle over the sizes (rows, columns), kept by what they depend on."""
        values = full(values)
        key = tuple(values[name] for name in _PARTICLE) + tuple(map(tuple, self.sample.layers(values)))
        if key in self._kept:
            self._kept.move_to_end(key)
            return self._kept[key]
        result = self._kept[key] = self._particles(values)
        while len(self._kept) > _KEPT:
            self._kept.popitem(last=False)
        return result

    def amplitudes(self, values: dict) -> tuple[np.ndarray, np.ndarray]:
        """Radii (sizes,) and the amplitudes (rows, sizes, columns) of one particle of each, in nm³ × contrast."""
        values = full(values)
        sample = self.sample
        layers = sample.layers(values)
        host = sample.host
        alpha_f = np.radians(self.alpha_f_deg + values["af_shift"])
        incident = parratt(self.k0, math.radians(self.alpha_i_deg), layers)
        out = parratt(self.k0, alpha_f, layers)
        width = values["s"]
        radii = values["R"] * (np.exp(width * _SIZE_X) if width > 0.0 else np.ones(1))
        aspect = values["aspect"] if sample.shape == "spheroid" else 1.0
        half = aspect * radii
        if sample.resting == "bottom":  # the bottom of the host layer is the top of the next one (z = 0 for host 0)
            heights = (0.0 if host == 0 else incident.top[host + 1]) + half + values["lift"]
        else:
            heights = incident.top[host] - half - values["lift"]
        down_in, up_in = incident.waves(host, heights)  # (sizes,)
        down_out, up_out = out.waves(host, heights)  # (rows, sizes)
        c_plus = (down_in * down_out + up_in * up_out)[:, :, None]
        c_minus = (up_in * down_out + down_in * up_out)[:, :, None]
        k_in, k_out = incident.k[host], out.k[:, host, None, None]
        q2, size, height = self.q_par[:, None, :] ** 2, radii[None, :, None], half[None, :, None]
        volume = 4.0 / 3.0 * math.pi * size * size * height
        plus = volume * sphere_shape(np.sqrt(q2 * size * size + ((k_out + k_in) * height) ** 2 + 0j))
        minus = volume * sphere_shape(np.sqrt(q2 * size * size + ((k_out - k_in) * height) ** 2 + 0j))
        medium = layers[host]
        contrast = complex(sample.particles.delta - medium[0], -(sample.particles.beta - medium[1]))
        return radii, contrast * (plus * c_plus + minus * c_minus)

    def _particles(self, values: dict) -> tuple[np.ndarray, np.ndarray]:
        radii, amplitude = self.amplitudes(values)
        weights = _SIZE_W if len(radii) > 1 else np.ones(1)
        square = np.zeros(self.q_par.shape)
        mean = np.zeros(self.q_par.shape, complex)
        for index, weight in enumerate(weights):
            one = amplitude[:, index, :]
            square += (one.real**2 + one.imag**2) * weight
            mean += one * weight
        return square, mean.real**2 + mean.imag**2


__all__ = ["DEFAULTS", "Film", "LayeredPattern", "Sample", "full", "smearing"]

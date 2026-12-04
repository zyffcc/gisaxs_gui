"""The wave field in the layers of a sprayed sample: Parratt's recursion and the substrate's field ratio.

Layers from the top: 0 = vacuum, films, the substrate last. In layer j, with Δ = z − z_j ≤ 0 below its top z_j and
thickness d_j, E_j(z) = T_j [e^{−ik_jΔ} + ρ_j e^{ik_j(2d_j+Δ)}], k_j = k₀ √(sin²α − 2δ_j + 2iβ_j); ρ_j is the ratio of
the up- to the down-going wave at the layer's bottom, so nothing grows. The exit field is the same function at α_f.
A frame's exit angles are one per row of the grid, so the fields cost one evaluation per row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .optics import Optics

DRY_FILM = (0.7, 200.0)
"""Cellulose share and thickness (nm) of a dry film nothing is known about."""
SIO2_NM = 1.5
WATER_NM = 0.1
"""The least water on the sample: adsorbed water is never switched off (0.1 nm already moves the reflected wave)."""
DEPTH_X, DEPTH_W = np.polynomial.legendre.leggauss(6)


@dataclass(frozen=True, eq=False)
class Fields:
    k: np.ndarray
    """k_z of every layer, (…, layers)"""
    down: np.ndarray
    """T_j"""
    ratio: np.ndarray
    """ρ_j"""
    thickness: np.ndarray
    top: np.ndarray

    def wave(self, layer: int, z: np.ndarray) -> np.ndarray:
        """The field at the heights ``z`` (n,) of ``layer``: (…, n)."""
        down, up = self.waves(layer, z)
        return down + up

    def waves(self, layer: int, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The down- and the up-going wave at the heights ``z`` (n,) of ``layer``: (…, n) each."""
        k, t = self.k[..., layer, None], self.down[..., layer, None]
        depth = np.asarray(z, float) - self.top[layer]
        extra = 0.0 if layer == 0 else 2.0 * self.thickness[layer]
        return t * np.exp(-1j * k * depth), t * self.ratio[..., layer, None] * np.exp(1j * k * (extra + depth))


Layers = list[tuple[float, float, float]]
"""(δ, β, thickness in nm) of every layer, vacuum first and the substrate last."""


def parratt(k0: float, alpha, layers: Layers) -> Fields:
    """Fields for the angles ``alpha`` (rad, a number or an array)."""
    delta, beta, thickness = (np.array([row[i] for row in layers], float) for i in range(3))
    thickness[0] = thickness[-1] = 0.0
    s2 = np.sin(np.asarray(alpha, float))[..., None] ** 2
    k = np.sqrt((s2 - 2.0 * delta) + 2j * beta)
    k = k0 * np.where(k.imag < 0, -k, k)
    n = len(layers)
    phase = np.exp(1j * k * thickness)
    ratio = np.zeros_like(k)
    for j in range(n - 2, -1, -1):
        r = (k[..., j] - k[..., j + 1]) / (k[..., j] + k[..., j + 1])
        below = ratio[..., j + 1] * phase[..., j + 1] ** 2
        ratio[..., j] = (r + below) / (1.0 + r * below)
    down = np.ones_like(k)
    for j in range(n - 1):
        r = (k[..., j] - k[..., j + 1]) / (k[..., j] + k[..., j + 1])
        below = ratio[..., j + 1] * phase[..., j + 1] ** 2
        down[..., j + 1] = down[..., j] * phase[..., j] * (1.0 + r) / (1.0 + r * below)
    top = np.concatenate([[0.0, 0.0], -np.cumsum(thickness[1 : n - 1])])[:n]
    return Fields(k, down, ratio, thickness, top)


def film(values: dict, optics: Optics) -> tuple[float, float]:
    """(δ, β) of the cellulose film with its pore water, without gold."""
    solid, wet = values["cnf_solid"], (1.0 - values["cnf_solid"]) * values["pore_water"]
    cellulose, water = optics["cellulose"], optics["water"]
    return solid * cellulose.delta + wet * water.delta, solid * cellulose.beta + wet * water.beta


def stack(values: dict, substrate: str, optics: Optics, deposit=None) -> Layers:
    """Vacuum | water | [deposit layer] | [cellulose film with the gold in it] | SiO₂ | Si."""
    water, gold = optics["water"], optics["Au"]
    layers: Layers = [(0.0, 0.0, 0.0), (water.delta, water.beta, max(values["water_film"], WATER_NM))]
    if deposit is not None:
        layers.append(deposit)
    if substrate == "cnf":
        delta, beta = film(values, optics)
        inside = (1.0 - values["surface"]) * (values["h_small"] + values["h_large"]) / values["cnf_thickness"]
        layers.append((delta + inside * gold.delta, beta + inside * gold.beta, values["cnf_thickness"]))
    return layers + _support(optics)


def bare_stack(substrate: str, optics: Optics, dry_film=DRY_FILM) -> Layers:
    """The sample before the first pulse; ``dry_film``: the film's (cellulose share, thickness in nm) then."""
    layers: Layers = [(0.0, 0.0, 0.0)]
    if substrate == "cnf":
        solid, thickness = dry_film
        layers.append((solid * optics["cellulose"].delta, solid * optics["cellulose"].beta, thickness))
    return layers + _support(optics)


def _support(optics: Optics) -> Layers:
    oxide, si = optics["SiO2"], optics["Si"]
    return [(oxide.delta, oxide.beta, SIO2_NM), (si.delta, si.beta, 0.0)]


def scattering_field(incident: Fields, exit_: Fields, layer: int, inside: bool) -> np.ndarray:
    """⟨|E_i|² |E_f|²⟩ of the substrate's own scatterers: through the film, or 0.5 nm below the top of a layer."""
    if inside:
        z = incident.top[layer] - 0.5 * incident.thickness[layer] * (1.0 - DEPTH_X)
        weight = 0.5 * DEPTH_W
    else:
        z, weight = np.array([incident.top[layer] - 0.5]), np.ones(1)
    return (np.abs(incident.wave(layer, z)) ** 2 * np.abs(exit_.wave(layer, z)) ** 2) @ weight


def substrate_fields(values: dict, substrate: str, optics: Optics, alpha_i: float, alpha_f: np.ndarray, sigmoid,
                     dry_film=DRY_FILM) -> tuple[np.ndarray, np.ndarray]:
    """The field at the substrate's scatterers before the first pulse and now, one value per row each: the deposit
    counts here as an effective layer of 2R̄ of the small population."""
    gold, water = optics["Au"], optics["water"]
    height = 2.0 * values["R_small"]
    share = min(values["surface"] * (values["h_small"] + values["h_large"]) / height, 1.0)
    wet = sigmoid(values["water_film"] - height)
    layer = (share * gold.delta + (1.0 - share) * wet * water.delta,
             share * gold.beta + (1.0 - share) * wet * water.beta, height)
    now = stack(values, substrate, optics, layer)
    before = bare_stack(substrate, optics, dry_film)
    cnf = substrate == "cnf"
    k0 = optics.k0
    present = scattering_field(parratt(k0, alpha_i, now), parratt(k0, alpha_f, now), 3 if cnf else len(now) - 1, cnf)
    past = scattering_field(parratt(k0, alpha_i, before), parratt(k0, alpha_f, before), 1 if cnf else 2, cnf)
    return np.maximum(past, 1e-30), present


__all__ = ["DRY_FILM", "Fields", "Layers", "bare_stack", "film", "parratt", "scattering_field", "stack",
           "substrate_fields"]

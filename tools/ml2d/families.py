"""Families of the 7.3.3 campaign (DERIVATION.md §7): parameters with bounds, and the model image on the grid.

Family "spheres" (A: Au spheres on Si; B: on a CNF film): two populations (small, large), each log-normal in radius,
a share s₀ on the surface in a radial paracrystal of spacing D_k = ratio · 2R̄_k, or — a share c of them — in
mass-fractal clusters (Teixeira; built from particles of R̄_k) (decoupling approximation within a population, local
monodisperse between them: drying segregates them; version 2, after a measured spray frame was fitted far better
with clusters than with the paracrystal alone), the rest infiltrated into the CNF with a
density ∝ exp(z/ℓ) (dilute, S = 1); a water film and water in the CNF pores (wet stage); the measured — here simulated
— bare frame times the field ratio g of the stack now and before the first pulse (eq. 6.1); an exit-angle smear.

Simplifications of this first version (written down to be replaced): the particles scatter in the fields of the stack
without their own effective layer (the deposit layer enters g only), which is right at low coverage and not once a
dense Au layer forms near α_c(Au) = 0.44° (the Sputter library lists the dense transition as open too).

Conventions shared with ``render.py`` (this module is its loop-by-loop reference): the water film is always in the
stack, at least 0.1 nm thick (adsorbed water; even 0.1 nm moves the reflected wave enough to change |A|² by a few
per cent at interference minima, so it is not switched off); a surface particle is "in the water film" with the
weight σ((h_w − 2R̄)/1 nm) σ((h_w − 2R)/1 nm) and "on top of it" with the rest (version 4: radius by radius, so no
sphere is in a film that does not cover it); a sphere in the CNF film lies between R below its surface and R above
its bottom. Radii: a log-normal cut at ±3 widths on 25 nodes (``physics.ensembles.size_nodes``; version 4, was 7
Gauss–Hermite nodes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .physics import bare, ensembles as en, shapes
from .physics.grid import Grid
from .physics.optics import decrement, k0 as k0_of, mix
from .physics.stack import Fields, parratt


@dataclass(frozen=True)
class Param:
    name: str
    low: float
    high: float
    log: bool = False

    def from_unit(self, u: float) -> float:
        if self.log:
            return math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        return self.low + u * (self.high - self.low)

    def to_unit(self, value: float) -> float:
        if self.log:
            return (math.log(value) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        return (value - self.low) / (self.high - self.low)


SPHERES = (
    Param("h_small", 1e-3, 5.0, True),     # compact Au of the small population, nm
    Param("R_small", 3.0, 8.0),            # median radius, nm
    Param("s_small", 0.03, 0.5),           # log-normal width (version 3: wider; fits to measured spray frames sat at the old edge)
    Param("h_large", 1e-3, 5.0, True),
    Param("R_large", 8.0, 32.0),           # version 3: from 8 nm (measured spray frames showed a second population below 18 nm)
    Param("s_large", 0.03, 0.5),
    Param("spacing", 1.0, 4.0),            # D_k / 2R̄_k on the surface
    Param("omega", 0.05, 0.5),             # paracrystal disorder σ_D/D
    Param("cluster_share", 0.0, 1.0),      # share of the surface particles in mass-fractal clusters (drying)
    Param("fractal_df", 1.5, 2.9),         # their fractal dimension
    Param("fractal_xi", 20.0, 3000.0, True),  # their cut-off length, nm
    Param("surface", 0.0, 1.0),            # share s₀ on the surface (CNF only; 1 on Si)
    Param("depth", 2.0, 200.0, True),      # penetration length ℓ, nm (CNF only)
    Param("cnf_solid", 0.45, 1.0),         # cellulose volume share of the film (porosity 1 − it)
    Param("cnf_thickness", 150.0, 260.0),  # nm
    Param("pore_water", 0.0, 1.0),         # share of the pores filled with water
    Param("water_film", 0.1, 1500.0, True),  # nm of water on top (0.1: dry)
    Param("bare_factor", 0.05, 1.5, True),   # c_pre: the bare frame's own change (contrast of wet CNF, swelling)
    Param("beam_share", 0.0, 0.5),         # share of the bare frame the deposit does not change (beam path)
    Param("smear_deg", 0.002, 0.05, True),  # exit-angle smear σ_α (version 3: wider; a measured frame sat at the old edge)
)

ENERGY_KEV = 10.0
SIO2_NM = 1.5


WATER_MIN_NM = 0.1


def _stack(energy, *, cnf, water_film, deposit=None):
    """δ, β, d of vacuum | water (≥ 0.1 nm; none when ``water_film`` is None: before the first pulse) | [deposit] |
    [CNF] | SiO₂ | Si; ``cnf``: None or (solid share, thickness, pore water, infiltrated Au share by volume)."""
    au = decrement("Au", energy)
    layers = [(0.0, 0.0, 0.0)]
    if water_film is not None:
        w = decrement("water", energy)
        layers.append((w.delta, w.beta, max(water_film, WATER_MIN_NM)))
    if deposit is not None and deposit[1] > 0.05:
        share, thickness, host = deposit
        layers.append((share * au.delta + (1 - share) * host.delta, share * au.beta + (1 - share) * host.beta, thickness))
    if cnf is not None:
        solid, thickness, pore_water, au_share = cnf
        film = mix({"cellulose": solid, "water": (1 - solid) * pore_water}, energy)
        layers.append((film.delta + au_share * au.delta, film.beta + au_share * au.beta, thickness))
    sio2, si = decrement("SiO2", energy), decrement("Si", energy)
    layers += [(sio2.delta, sio2.beta, SIO2_NM), (si.delta, si.beta, 0.0)]
    d, b, t = (torch.tensor(v, dtype=torch.float64) for v in zip(*layers))
    return d, b, t


def _film_field(incident: Fields, exit_: Fields, layer: int, thickness: float) -> torch.Tensor:
    """⟨|E_i|² |E_f|²⟩ over a layer (the bare frame's scatterers), 6 depth nodes; for the substrate just below its top."""
    if thickness <= 0:
        z = [float(incident.top[layer]) - 0.5]
        w = [1.0]
    else:
        x, w = np.polynomial.legendre.leggauss(6)
        z = float(incident.top[layer]) - 0.5 * thickness * (1 - x)
        w = 0.5 * w
    out = 0
    for zi, wi in zip(z, w):
        zt = torch.tensor([float(zi)], dtype=torch.float64)
        ei = sum(incident.at(layer, zt)).reshape(())
        ef = sum(exit_.at(layer, zt))[..., 0]
        out = out + wi * ei.abs() ** 2 * ef.abs() ** 2
    return out


def _smear(image: torch.Tensor, af_rows: torch.Tensor, sigma_rad: float) -> torch.Tensor:
    """Gaussian smear along the rows (α_f) on the cell centres, normalised per output row."""
    a = af_rows[:, None] - af_rows[None, :]
    kernel = torch.exp(-0.5 * (a / sigma_rad) ** 2)
    kernel = kernel / kernel.sum(1, keepdim=True)
    return kernel @ image


def render_spheres(p: dict, grid: Grid, alpha_i_deg: float, substrate: str, bare_amp: dict, sub: int = 1,
                   energy: float = ENERGY_KEV) -> dict:
    """Model images (cells) of family "spheres": ``bare`` (the bare frame the network is given), ``deposit`` (the
    particles' terms) and ``model`` (eq. 6.1 after the smear). ``bare_amp``: amplitudes of the bare frame's parts
    (cnf, roughness, beam, and their shape parameters)."""
    k = k0_of(energy)
    af, qx, qy = grid.points(k, alpha_i_deg, sub)
    ai = torch.tensor(math.radians(alpha_i_deg), dtype=torch.float64)
    au = decrement("Au", energy)
    cnf = substrate == "cnf"
    water = decrement("water", energy)
    h_w = max(p["water_film"], WATER_MIN_NM)
    surface = p["surface"] if cnf else 1.0

    pops = []
    for tag in ("small", "large"):
        radii, weights = en.lognormal(p[f"R_{tag}"], p[f"s_{tag}"])
        volume = float(np.sum(weights * 4.0 / 3.0 * np.pi * radii ** 3))
        pops.append((tag, radii, weights, p[f"h_{tag}"] / volume, p[f"R_{tag}"]))

    # the stack now (water, CNF with infiltrated Au) for the particles; with the deposit layer for g
    infiltrated = sum(n * v for v, n in [(float(np.sum(w * 4 / 3 * np.pi * r ** 3)), n0) for _t, r, w, n0, _R in pops])
    au_in_film = (1 - surface) * infiltrated / p["cnf_thickness"] if cnf else 0.0
    cnf_now = (p["cnf_solid"], p["cnf_thickness"], p["pore_water"], au_in_film) if cnf else None
    d, b, t = _stack(energy, cnf=cnf_now, water_film=p["water_film"])
    inc, ex = parratt(k, ai, d, b, t), parratt(k, af, d, b, t)
    water_layer, cnf_layer = 1, 2

    q_par = torch.sqrt(qx * qx + qy * qy)
    deposit = torch.zeros(qx.shape, dtype=torch.float64)
    for tag, radii, weights, number, median in pops:
        # surface population: in the water film (weight w_in) or on top of it: in the film when it covers the median
        # sphere, and then a sphere it does not cover is on top (version 4)
        w_pop = 1.0 / (1.0 + math.exp(-min(max((h_w - 2 * median) / 1.0, -700.0), 700.0)))
        c_top = complex(au.delta, -au.beta)
        c_wet = complex(au.delta - water.delta, -(au.beta - water.beta))
        msq = torch.zeros(qx.shape, dtype=torch.float64)
        mean_a = torch.zeros(qx.shape, dtype=torch.complex128)
        for radius, wr in zip(radii, weights):
            r = float(radius)
            w_in = w_pop / (1.0 + math.exp(-min(max((h_w - 2 * r) / 1.0, -700.0), 700.0)))
            ff = lambda qz, r=r: shapes.sphere(qx, qy, qz, r)  # noqa: E731
            a_top = c_top * en._coherent(en._channels(inc, ex, 0, r), ff)
            a_wet = c_wet * en._coherent(en._channels(inc, ex, water_layer, -h_w + r), ff)
            a = (1 - w_in) * a_top + w_in * a_wet
            msq += wr * a.abs() ** 2
            mean_a += wr * a
        ma2 = mean_a.abs() ** 2
        s = en.paracrystal(q_par, p["spacing"] * 2 * median, p["omega"])
        if "cluster_share" in p:  # a share of the particles in mass-fractal clusters (§5.4)
            c = p["cluster_share"]
            s = (1 - c) * s + c * en.fractal(q_par, median, p["fractal_df"], p["fractal_xi"])
        deposit += surface * number * (msq - ma2 + ma2 * s)
        if cnf and surface < 1.0:
            film = mix({"cellulose": p["cnf_solid"], "water": (1 - p["cnf_solid"]) * p["pore_water"]}, energy)
            contrast_in = complex(au.delta - film.delta, -(au.beta - film.beta))
            for radius, wr in zip(radii, weights):  # every sphere inside the film: its own depth range
                z, wz = en.depth_nodes(p["cnf_thickness"], p["depth"], float(radius), 6)
                z = z + float(inc.top[cnf_layer])  # relative to the film top
                msq_in, _ = en.spheres(inc, ex, cnf_layer, z, wz, qx, qy, [radius], [1.0], contrast_in)
                deposit += (1 - surface) * number * wr * msq_in

    # the bare frame: before the first pulse (dry CNF or bare Si, no deposit)
    cnf_bare = (bare_amp["cnf_solid0"], bare_amp["cnf_thickness0"], 0.0, 0.0) if cnf else None
    d0, b0, t0 = _stack(energy, cnf=cnf_bare, water_film=None)
    inc0, ex0 = parratt(k, ai, d0, b0, t0), parratt(k, af, d0, b0, t0)
    parts = {}
    if cnf:
        parts["cnf"] = bare.cnf_film(inc0, ex0, qx, qy, bare_amp["cnf_thickness0"], bare_amp["corr"],
                                     bare_amp["fibril_radius"], bare_amp["fibril_share"])
    parts["roughness"] = bare.roughness(inc0, ex0, qx, qy, bare_amp["rough_corr"], bare_amp["hurst"])
    parts["beam"] = bare.beam_path(af, qy, k, alpha_i_deg, bare_amp["beam_power"])
    scatter0 = sum(bare_amp[f"amp_{n}"] * parts[n] / parts[n].median() for n in parts if n != "beam")
    beam = bare_amp["amp_beam"] * parts["beam"] / parts["beam"].median()
    bare_frame = scatter0 + beam

    # field ratio g (deposit layer and water film now vs the bare stack), in the layer that scatters in the bare frame
    top_share = min(1.0, surface * sum(n * float(np.sum(w * 4 / 3 * np.pi * r ** 3)) for _t, r, w, n, _R in pops)
                    / (2 * max(pops[0][4], 1.0)))
    w_in0 = 1.0 / (1.0 + math.exp(-(h_w - 2 * pops[0][4]) / 1.0))
    host = water.scaled(w_in0)
    d1, b1, t1 = _stack(energy, cnf=cnf_now, water_film=p["water_film"],
                        deposit=(top_share, 2 * pops[0][4], host))
    inc1, ex1 = parratt(k, ai, d1, b1, t1), parratt(k, af, d1, b1, t1)
    scat_layer0 = 1 if cnf else len(t0) - 1
    scat_layer1 = len(t1) - 3 if cnf else len(t1) - 1
    g = _film_field(inc1, ex1, scat_layer1, float(t1[scat_layer1])) / torch.clamp(
        _film_field(inc0, ex0, scat_layer0, float(t0[scat_layer0])), min=1e-30)
    share = p["beam_share"]
    model = p["bare_factor"] * g * (1 - share) * bare_frame + share * bare_frame + deposit

    def cells(x):
        return x.mean(dim=(-1, -2)) if sub > 1 else x[..., 0, 0]

    rows_af = af[:, 0, 0, 0]
    sigma = math.radians(p["smear_deg"])
    return {"model": _smear(cells(model), rows_af, sigma), "bare": _smear(cells(bare_frame), rows_af, sigma),
            "deposit": _smear(cells(deposit), rows_af, sigma), "g": cells(g)}


__all__ = ["Param", "SPHERES", "render_spheres"]

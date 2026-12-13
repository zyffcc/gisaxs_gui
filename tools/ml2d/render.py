"""The model image of family "spheres", vectorised and differentiable in every parameter (DERIVATION.md §4–6; the
same physics as ``families.render_spheres``, which stays as its reference). Sizes, depth nodes, channels and both
populations are evaluated in one tensor expression each, so the image costs a few dozen tensor operations, and
``torch.autograd`` gives the Jacobian for the refinement and the Fisher ranking of incidence angles.

Differences from the reference, all continuous where the reference switches: the water film is always in the stack
(0.1 nm when dry); the deposit layer of the field ratio is always there; a surface particle is blended between "in
the water film" and "on top of it" with the weight σ((h_w − 2R̄)/1 nm) instead of a switch at h_w = 2R̄.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .physics import bare as bare_terms
from .physics.ensembles import size_nodes
from .physics.optics import decrement, k0 as k0_of
from .physics.stack import Fields, parratt

ENERGY_KEV = 10.0
SIO2_NM = 1.5
_HX, _HW = size_nodes()
_LX, _LW = np.polynomial.legendre.leggauss(6)


def _t(x, like):
    return torch.as_tensor(x, dtype=torch.float64, device=like.device if hasattr(like, "device") else None)


def _materials(energy):
    names = ("Au", "water", "cellulose", "SiO2", "Si")
    return {n: decrement(n, energy) for n in names}


def _sphere_shape(x):
    small = x.abs() < 0.05
    xs = torch.where(small, torch.ones_like(x), x)
    full = 3.0 * (torch.sin(xs) - xs * torch.cos(xs)) / xs ** 3
    x2 = x * x
    return torch.where(small, 1.0 - x2 / 10.0 + x2 * x2 / 280.0, full)


def _sphere_ff(q2, radii):
    """F of spheres of ``radii`` (…, n) at |q|² (complex, broadcast (…, 1))."""
    q = torch.sqrt(q2)
    q = torch.where(q.real < 0, -q, q)
    return (4.0 / 3.0 * math.pi) * radii ** 3 * _sphere_shape(q * radii)


def _channels(incident: Fields, exit_: Fields, layer: int, z):
    """Four (coefficient, k_z sign pair) of the channels at heights z (tensor (n,)) on the exit points: coefficients
    (G…, n), and the layer's k_z at α_i (scalar) and α_f (G…)."""
    k = incident.k[..., layer].reshape(())
    t_i, r_i = incident.T[..., layer].reshape(()), incident.rho[..., layer].reshape(())
    k_f, t_f, r_f = exit_.k[..., layer][..., None], exit_.T[..., layer][..., None], exit_.rho[..., layer][..., None]
    dz = (z - incident.top[layer]).to(torch.complex128)
    extra = 0.0 if layer == 0 else 2.0 * incident.thickness[layer]
    di = t_i * torch.exp(-1j * k * dz)
    ui = t_i * r_i * torch.exp(1j * k * (extra + dz))
    df = t_f * torch.exp(-1j * k_f * dz)
    uf = t_f * r_f * torch.exp(1j * k_f * (extra + dz))
    return [(di * df, 1, 1), (ui * df, -1, 1), (di * uf, 1, -1), (ui * uf, -1, -1)], k, exit_.k[..., layer]


def _amplitude(channels, ki, kf, q_par2, radii):
    """Σ_ch c_ch F(q_∥, a k_i + b k_f; R) for coefficients (G…, n) — radii (n,) aligned with the coefficients' last
    axis, or (n_r,) against coefficients (G…, n_z, 1) for depth × size."""
    total = 0
    for coefficient, a, b in channels:
        qz = a * ki + b * kf
        q2 = (q_par2 + qz * qz)[..., None]
        if coefficient.dim() == q_par2.dim() + 2:  # (G…, n_z, 1): depth × size
            q2 = q2[..., None]
        total = total + coefficient * _sphere_ff(q2, radii)
    return total


def _stack(m, *, water, cnf=None, deposit=None):
    """(δ, β, d) tensors of vacuum | water | [deposit] | [CNF] | SiO₂ | Si; every entry may be a tensor."""
    zero = torch.zeros((), dtype=torch.float64)
    rows = [(zero, zero, zero), (m["water"].delta + 0 * water, m["water"].beta + 0 * water, water)]
    if deposit is not None:
        rows.append(deposit)
    if cnf is not None:
        rows.append(cnf)
    rows += [(zero + m["SiO2"].delta, zero + m["SiO2"].beta, zero + SIO2_NM), (zero + m["Si"].delta, zero + m["Si"].beta, zero)]
    d, b, t = (torch.stack([torch.as_tensor(r[i], dtype=torch.float64) for r in rows]) for i in range(3))
    return d, b, t


def render(p: dict, af, qx, qy, alpha_i_deg: float, substrate: str, bare_frame, bare_state=(0.7, 200.0),
           energy: float = ENERGY_KEV):
    """(model, deposit, g) on the exit points (G…); ``p``: parameters as floats or 0-d tensors; ``bare_frame``: the
    bare frame on the same points (measured, or simulated); ``bare_state``: the CNF's (solid share, thickness) when
    the bare frame was taken."""
    p = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in p.items()}
    m = _materials(energy)
    k = k0_of(energy)
    ai = torch.tensor(math.radians(alpha_i_deg), dtype=torch.float64)
    cnf = substrate == "cnf"
    hx, hw = torch.tensor(_HX, dtype=torch.float64), torch.tensor(_HW, dtype=torch.float64)
    water = torch.clamp(p["water_film"], min=0.1)
    surface = p["surface"] if cnf else torch.ones((), dtype=torch.float64)
    au = m["Au"]
    contrast_vac = complex(au.delta, -au.beta)
    contrast_w = complex(au.delta - m["water"].delta, -(au.beta - m["water"].beta))

    pops = []
    for tag in ("small", "large"):
        radii = p[f"R_{tag}"] * torch.exp(p[f"s_{tag}"] * hx)
        volume = (hw * 4.0 / 3.0 * math.pi * radii ** 3).sum()
        pops.append((radii, p[f"h_{tag}"] / volume, p[f"R_{tag}"], volume))
    infiltrated = sum(n * v for _r, n, _R, v in pops)

    if cnf:
        solid, pore = p["cnf_solid"], p["pore_water"]
        film_d = solid * m["cellulose"].delta + (1 - solid) * pore * m["water"].delta
        film_b = solid * m["cellulose"].beta + (1 - solid) * pore * m["water"].beta
        au_in = (1 - surface) * infiltrated / p["cnf_thickness"]
        cnf_row = (film_d + au_in * au.delta, film_b + au_in * au.beta, p["cnf_thickness"])
    else:
        cnf_row = None
    d, b, t = _stack(m, water=water, cnf=cnf_row)
    inc, ex = parratt(k, ai, d, b, t), parratt(k, af, d, b, t)
    q_par2 = (qx * qx + qy * qy).to(torch.complex128)
    q_par = torch.sqrt(qx * qx + qy * qy)

    # candidate components (library rule: switches, absent in the shipped family and its shards):
    #   "stack"    particles stacked above the first layer: heights R(1 + 2j), j = 0…3, weight ∝ exp(−j/stack),
    #              heights added incoherently
    #   "fractal_df", "fractal_xi" (+ "cluster_share")  mass-fractal clusters (Teixeira) for a share c of the particles
    #              (in the family since version 2: "cluster_share", "fractal_df", "fractal_xi")
    #   "s3dc"     3D aggregates: the structure factor per DWBA channel at √(q_∥² + (w q_z,ch)²) (below); tested on
    #              measured spray frames and not adopted (the fits set w to nearly zero; DERIVATION.md §10)
    layers = torch.arange(4, dtype=torch.float64)
    if "stack" in p:
        w_stack = torch.exp(-layers / torch.clamp(p["stack"], min=1e-3))
        w_stack = w_stack / w_stack.sum()
    else:
        w_stack = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    deposit = 0
    for radii, number, median, _v in pops:
        # in the film when it covers the median sphere; a sphere it does not cover is on top (version 4)
        w_in = torch.sigmoid((water - 2 * median) / 1.0) * torch.sigmoid((water - 2 * radii) / 1.0)
        a_wet = _amplitude(*_channels(inc, ex, 1, -water + radii), q_par2, radii) * contrast_w
        msq, ma2 = 0, 0
        for j in range(4):
            if "stack" not in p and j > 0:
                break
            heights = radii * (1 + 2 * j)
            a_top = _amplitude(*_channels(inc, ex, 0, heights), q_par2, radii) * contrast_vac
            amp = (1 - w_in) * a_top + w_in * a_wet                                 # (G…, n_r)
            msq = msq + w_stack[j] * (hw * amp.abs() ** 2).sum(-1)
            ma2 = ma2 + w_stack[j] * (hw * amp).sum(-1).abs() ** 2
        def structure(qv, median=median):
            f = torch.exp(-0.5 * (qv * p["omega"] * p["spacing"] * 2 * median) ** 2)
            sv = (1 - f * f) / torch.clamp(1 - 2 * f * torch.cos(qv * p["spacing"] * 2 * median) + f * f, min=1e-12)
            if "fractal_df" in p:  # mass-fractal clusters (Teixeira 1988) of particles of R̄: a share c, or all of them
                qq = torch.clamp(qv, min=1e-9)
                df, xi = torch.as_tensor(p["fractal_df"], dtype=torch.float64), p["fractal_xi"]
                term = df * torch.exp(torch.lgamma(df - 1.0)) / (qq * median) ** df
                s_frac = 1.0 + term * torch.sin((df - 1.0) * torch.atan(qq * xi)) / (1.0 + 1.0 / (qq * xi) ** 2) ** ((df - 1.0) / 2.0)
                c = p["cluster_share"] if "cluster_share" in p else 1.0
                sv = (1 - c) * sv + c * s_frac
            return sv

        if "s3dc" in p:
            # candidate "s3dc": 3D aggregates. Each DWBA channel's structure factor at √(q_∥² + (w Re q_z,ch)²) — the
            # channel k_z,f − k_z,i puts its ring around the specular spot — averaged with the channels' shares of the
            # coherent intensity and applied to it (positive; w = 0 is family "spheres" exactly)
            def per_channel(layer, heights, contrast):
                chans, ki, kf = _channels(inc, ex, layer, heights)
                out = []
                for coefficient, a, b in chans:
                    qz = a * ki + b * kf
                    out.append((coefficient * _sphere_ff((q_par2 + qz * qz)[..., None], radii) * contrast, qz))
                return out
            top_ch = per_channel(0, radii, contrast_vac)
            wet_ch = per_channel(1, -water + radii, contrast_w)
            own, weighted = 0, 0
            for (a_t, qz_t), (a_w, _qz_w) in zip(top_ch, wet_ch):
                ma2_ch = (hw * ((1 - w_in) * a_t + w_in * a_w)).sum(-1).abs() ** 2
                own = own + ma2_ch
                weighted = weighted + ma2_ch * structure(torch.sqrt(q_par * q_par + (p["s3dc"] * qz_t.real) ** 2))
            s_eff = weighted / torch.clamp(own, min=1e-300)
            deposit = deposit + surface * number * (msq - ma2 + ma2 * s_eff)
        else:
            deposit = deposit + surface * number * (msq - ma2 + ma2 * structure(q_par))
        if cnf:
            # every sphere inside the film: its centre between −t + R and −R (the middle when 2R > t)
            top, thickness = inc.top[2], p["cnf_thickness"]
            lo, hi = -thickness + radii, -radii
            inside = lo <= hi
            lo, hi = torch.where(inside, lo, -0.5 * thickness), torch.where(inside, hi, -0.5 * thickness)
            lx = torch.tensor(_LX, dtype=torch.float64)[:, None]
            zn = 0.5 * (hi - lo) * lx + 0.5 * (hi + lo)                                # (n_z, n_r)
            wz = torch.tensor(_LW, dtype=torch.float64)[:, None] * torch.exp(zn / torch.clamp(p["depth"], min=1e-3))
            wz = wz / wz.sum(0, keepdim=True)
            channels, ki, kf = _channels(inc, ex, 2, top + zn.reshape(-1))
            contrast_in = (au.delta - film_d) - 1j * (au.beta - film_b)
            a_in = 0
            for coefficient, a, bb in channels:                                      # coefficient (G…, n_z·n_r)
                qz = a * ki + bb * kf
                ff = _sphere_ff((q_par2 + qz * qz)[..., None], radii)                # (G…, n_r)
                a_in = a_in + coefficient.reshape(*coefficient.shape[:-1], *zn.shape) * ff[..., None, :]
            a_in = a_in * contrast_in                                                # (G…, n_z, n_r)
            msq_in = (wz * hw[None, :] * a_in.abs() ** 2).sum((-1, -2))
            deposit = deposit + (1 - surface) * number * msq_in

    # field ratio g of the layer that scatters in the bare frame: now (water, deposit layer, CNF with Au) vs bare
    share = torch.clamp(surface * infiltrated / (2 * pops[0][2]), max=1.0)
    w_in0 = torch.sigmoid((water - 2 * pops[0][2]) / 1.0)
    host_d, host_b = w_in0 * m["water"].delta, w_in0 * m["water"].beta
    dep_row = (share * au.delta + (1 - share) * host_d, share * au.beta + (1 - share) * host_b, 2 * pops[0][2])
    d1, b1, t1 = _stack(m, water=water, cnf=cnf_row, deposit=dep_row)
    inc1, ex1 = parratt(k, ai, d1, b1, t1), parratt(k, af, d1, b1, t1)
    layer1 = 3 if cnf else len(t1) - 1
    inc0, ex0 = bare_fields(k, ai, af, substrate, energy, *bare_state)
    g = _field(inc1, ex1, layer1, cnf) / torch.clamp(_field(inc0, ex0, 1 if cnf else 2, cnf), min=1e-30)
    share_b = p["beam_share"]
    # κ: the deposit's scale relative to the bare frame (an instrument constant when the bare frame is measured in
    # counts and the deposit in cross-section units; 1 in the simulated shards, whose bare frame is set in deposit units)
    deposit = p["kappa"] * deposit if "kappa" in p else deposit
    model = p["bare_factor"] * g * (1 - share_b) * bare_frame + share_b * bare_frame + deposit
    return model, deposit, g


def bare_fields(k, ai, af, substrate, energy, solid=0.7, thickness=200.0):
    """Fields of the stack before the first pulse: vacuum | [dry CNF] | SiO₂ | Si."""
    m = _materials(energy)
    rows = [(0.0, 0.0, 0.0)]
    if substrate == "cnf":
        rows.append((solid * m["cellulose"].delta, solid * m["cellulose"].beta, thickness))
    rows += [(m["SiO2"].delta, m["SiO2"].beta, SIO2_NM), (m["Si"].delta, m["Si"].beta, 0.0)]
    d, b, t = (torch.tensor([float(r[i]) for r in rows], dtype=torch.float64) for i in range(3))
    return parratt(k, ai, d, b, t), parratt(k, af, d, b, t)


def _field(incident: Fields, exit_: Fields, layer: int, film: bool):
    if film:
        thickness = incident.thickness[layer]
        z = incident.top[layer] - 0.5 * thickness * (1 - torch.tensor(_LX, dtype=torch.float64))
        w = torch.tensor(0.5 * _LW, dtype=torch.float64)
    else:
        z = incident.top[layer:layer + 1] - 0.5
        w = torch.ones(1, dtype=torch.float64)
    # |E_i|² |E_f|² from the down/up waves at each height
    di = incident.T[..., layer].reshape(()) * torch.exp(-1j * incident.k[..., layer].reshape(()) * (z - incident.top[layer]))
    extra = 2.0 * incident.thickness[layer]
    ui = incident.T[..., layer].reshape(()) * incident.rho[..., layer].reshape(()) * torch.exp(
        1j * incident.k[..., layer].reshape(()) * (extra + z - incident.top[layer]))
    kf = exit_.k[..., layer][..., None]
    df = exit_.T[..., layer][..., None] * torch.exp(-1j * kf * (z - incident.top[layer]))
    uf = exit_.T[..., layer][..., None] * exit_.rho[..., layer][..., None] * torch.exp(1j * kf * (extra + z - incident.top[layer]))
    return ((di + ui).abs() ** 2 * (df + uf).abs() ** 2 * w).sum(-1)


def image(p, grid, alpha_i_deg, substrate, bare_points, bare_state=(0.7, 200.0), sub=1, energy=ENERGY_KEV):
    """(model, deposit, g, bare) on the cells: the points of ``grid`` averaged per cell, then the exit-angle smear (as
    ``families.render_spheres``). ``bare_points``: the bare frame on the same points (before averaging)."""
    k = k0_of(energy)
    af, qx, qy = grid.points(k, alpha_i_deg, sub)
    model, deposit, g = render(p, af, qx, qy, alpha_i_deg, substrate, bare_points, bare_state, energy)
    cells = (lambda x: x.mean(dim=(-1, -2))) if sub > 1 else (lambda x: x[..., 0, 0])
    rows = af[:, 0, 0, 0]
    sigma = torch.deg2rad(torch.as_tensor(p["smear_deg"], dtype=torch.float64))
    kernel = torch.exp(-0.5 * ((rows[:, None] - rows[None, :]) / sigma) ** 2)
    kernel = kernel / kernel.sum(1, keepdim=True)
    return kernel @ cells(model), kernel @ cells(deposit), cells(g), kernel @ cells(bare_points)


def bare_points(amp: dict, grid, alpha_i_deg, substrate, sub=1, energy=ENERGY_KEV):
    """A simulated bare frame on the grid's points (``physics.bare``; amplitudes relative to each term's median, as
    in ``families.render_spheres``)."""
    k = k0_of(energy)
    af, qx, qy = grid.points(k, alpha_i_deg, sub)
    ai = torch.tensor(math.radians(alpha_i_deg), dtype=torch.float64)
    inc0, ex0 = bare_fields(k, ai, af, substrate, energy, amp["cnf_solid0"], amp["cnf_thickness0"])
    parts = {}
    if substrate == "cnf":
        parts["cnf"] = bare_terms.cnf_film(inc0, ex0, qx, qy, amp["cnf_thickness0"], amp["corr"], amp["fibril_radius"],
                                           amp["fibril_share"])
    parts["roughness"] = bare_terms.roughness(inc0, ex0, qx, qy, amp["rough_corr"], amp["hurst"])
    beam = bare_terms.beam_path(af, qy, k, alpha_i_deg, amp["beam_power"])
    total = sum(amp[f"amp_{n}"] * parts[n] / parts[n].median() for n in parts)
    return total + amp["amp_beam"] * beam / beam.median()


__all__ = ["bare_fields", "bare_points", "image", "render"]

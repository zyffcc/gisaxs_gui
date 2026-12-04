"""Refine a state with the forward model (DERIVATION.md §7, Output; the Sputter package's rule: the network proposes,
the forward model decides): maximise the likelihood of the counts of the frames at every angle, the distance being
the Poisson deviance with a model-error floor f per cell (Sputter, eq. 12.3 without the pre-state's noise),

    d = 2 [Y ln(Y/m) − Y + m] / (1 + f² m),   m = c_a μ_a(θ) E,

over the parameters' logit box positions and one log intensity scale c_a per frame (the flux is not known), by
L-BFGS with autograd gradients from the network's mean; errors from the Gauss–Newton (Fisher) matrix at the optimum,
profiled over the scales.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .families import SPHERES
from .render import image
from .simulate import SI_FIXED

F_MODEL = 0.05


@dataclass
class Frame:
    alpha_deg: float
    counts: torch.Tensor       # (H, W) counts per cell
    exposure: torch.Tensor     # (H, W) valid pixels × seconds (0: not measured)
    bare: torch.Tensor         # (H, W) bare frame's rate per pixel and second on the cells


def _params(names, z, fixed):
    p = dict(fixed)
    by = {par.name: par for par in SPHERES}
    for name, zi in zip(names, z):
        par = by[name]
        u = torch.sigmoid(zi)
        if par.log:
            p[name] = torch.exp(math.log(par.low) + u * (math.log(par.high) - math.log(par.low)))
        else:
            p[name] = par.low + u * (par.high - par.low)
    return p


def deviance(frames, names, z, log_scales, grid, substrate, bare_state, fixed, energy=10.0, log_kappa=None):
    p = _params(names, z, fixed)
    if log_kappa is not None:
        p["kappa"] = torch.exp(log_kappa)
    total = 0
    models = []
    for frame, ls in zip(frames, log_scales):
        mu = image(p, grid, frame.alpha_deg, substrate, frame.bare[..., None, None], bare_state, energy=energy)[0]
        m = torch.clamp(torch.exp(ls) * mu * frame.exposure, min=1e-12)
        y = frame.counts
        valid = frame.exposure > 0
        term = 2 * (torch.where(y > 0, y * torch.log(torch.clamp(y, min=1e-30) / m), torch.zeros_like(m)) - y + m)
        total = total + (term / (1 + F_MODEL ** 2 * m))[valid].sum()
        models.append(m)
    return total, models


def refine(frames, grid, substrate, start_unit, bare_state=(0.7, 200.0), steps=60, energy=10.0, free_scale=False,
           free_kappa=False, warm=150):
    """Refined unit positions, their 1σ (in unit-box coordinates, profiled) and the final deviance per cell.
    ``free_scale``: one free log scale per frame (no usable monitor); else the frames' scales are those of their
    exposures. ``free_kappa``: a free deposit scale κ (a measured bare frame in counts). ``warm`` Adam steps of
    least squares in ln(counts + 1) come first (from a far start the floored deviance has no gradient where the model
    lies far above the counts, and L-BFGS's first step leaves the range)."""
    names = [par.name for par in SPHERES if substrate == "cnf" or par.name not in SI_FIXED]
    fixed = dict(SI_FIXED) if substrate == "si" else {}
    u0 = np.clip(np.asarray(start_unit, float), 1e-3, 1 - 1e-3)
    z = torch.tensor(np.log(u0) - np.log1p(-u0), dtype=torch.float64, requires_grad=True)
    cells = sum(int((f.exposure > 0).sum()) for f in frames)
    with torch.no_grad():
        p0 = _params(names, z, fixed)
        scales, excess, dep = [], 0.0, 0.0
        for frame in frames:
            mu, deposit = image(p0, grid, frame.alpha_deg, substrate, frame.bare[..., None, None], bare_state,
                                energy=energy)[:2]
            valid = frame.exposure > 0
            rate = frame.counts[valid] / frame.exposure[valid]
            scales.append(math.log(float(rate.sum()) / max(float(mu[valid].sum()), 1e-300)) if free_scale else 0.0)
            excess += max(float(rate.sum() - (mu - deposit)[valid].sum()), 1e-3 * float(rate.sum()))
            dep += float(deposit[valid].sum())
    ls = torch.tensor(scales, dtype=torch.float64, requires_grad=free_scale)
    lk = torch.tensor(math.log(excess / max(dep, 1e-300)) if free_kappa else 0.0, dtype=torch.float64,
                      requires_grad=free_kappa)
    variables = [z] + ([ls] if free_scale else []) + ([lk] if free_kappa else [])

    def objective():
        value, _ = deviance(frames, names, z, ls, grid, substrate, bare_state, fixed, energy,
                            lk if free_kappa else None)
        return value / cells

    def warm_objective():
        """Least squares in ln(counts + 1): no ceiling, unlike the floored deviance, which costs at most 2/f² per
        cell however far the model lies above the counts (a far start can run away there)."""
        p = _params(names, z, fixed)
        if free_kappa:
            p["kappa"] = torch.exp(lk)
        total, number = 0, 0
        for frame, scale in zip(frames, ls):
            mu = image(p, grid, frame.alpha_deg, substrate, frame.bare[..., None, None], bare_state, energy=energy)[0]
            valid = frame.exposure > 0
            m = torch.exp(scale) * mu * frame.exposure
            total = total + ((torch.log1p(m) - torch.log1p(frame.counts)) ** 2)[valid].sum()
            number += int(valid.sum())
        return total / number

    adam = torch.optim.Adam(variables, lr=0.05)
    for _ in range(warm):
        adam.zero_grad()
        value = warm_objective()
        if not torch.isfinite(value):
            break
        value.backward()
        adam.step()
    opt = torch.optim.LBFGS(variables, lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        value = objective()
        if torch.isfinite(value):
            value.backward()
        return value

    opt.step(closure)
    errors = fisher_errors(frames, names, z.detach(), ls.detach(), grid, substrate, bare_state, fixed, energy,
                           lk.detach() if free_kappa else None, free_scale)
    with torch.no_grad():
        value, models = deviance(frames, names, z, ls, grid, substrate, bare_state, fixed, energy,
                                 lk if free_kappa else None)
    return {"names": names, "unit": torch.sigmoid(z).detach().numpy(), "unit_sigma": errors,
            "log_scales": ls.detach().numpy(), "log_kappa": float(lk), "deviance_per_cell": float(value) / cells,
            "models": [m.detach().numpy() for m in models]}


def _jacobian(func, theta):
    """(outputs, inputs) by one forward-mode JVP per input (reverse mode would need one pass per cell), central
    differences where an operation has no forward-mode rule."""
    cols = []
    for i in range(theta.numel()):
        tangent = torch.zeros_like(theta)
        tangent[i] = 1.0
        try:
            _value, column = torch.func.jvp(func, (theta,), (tangent,))
        except (RuntimeError, NotImplementedError):
            h = 1e-5
            with torch.no_grad():
                column = (func(theta + h * tangent) - func(theta - h * tangent)) / (2 * h)
        cols.append(column.detach())
    return torch.stack(cols, dim=1)


def fisher_errors(frames, names, z, ls, grid, substrate, bare_state, fixed, energy=10.0, log_kappa=None,
                  free_scale=True):
    """1σ of the unit positions from J^T W J (W = 1/(m + f² m²)), profiled over the free scales (per frame, κ)."""
    n = len(names)
    lk = torch.zeros(1, dtype=torch.float64) if log_kappa is None else log_kappa.reshape(1)
    extra = (len(frames) if free_scale else 0) + (1 if log_kappa is not None else 0)
    info = torch.zeros(n + extra, n + extra, dtype=torch.float64)
    for a, frame in enumerate(frames):
        def counts(theta):
            zz = theta[:n]
            s = theta[n:n + len(frames)] if free_scale else ls
            p = _params(names, zz, fixed)
            if log_kappa is not None:
                p["kappa"] = torch.exp(theta[-1])
            mu = image(p, grid, frame.alpha_deg, substrate, frame.bare[..., None, None], bare_state, energy=energy)[0]
            return (torch.exp(s[a]) * mu * frame.exposure)[frame.exposure > 0]
        parts = [z] + ([ls] if free_scale else []) + ([lk] if log_kappa is not None else [])
        theta = torch.cat(parts)
        jac = _jacobian(counts, theta)
        m = counts(theta).detach()
        w = 1.0 / (m + (F_MODEL * m) ** 2)
        info += jac.T @ (jac * w[:, None])
    cov = torch.linalg.pinv(info)[:n, :n]
    sigma_z = torch.sqrt(torch.clamp(torch.diagonal(cov), min=0))
    u = torch.sigmoid(z)
    return (sigma_z * u * (1 - u)).numpy()   # d u / d z = u (1 − u)


__all__ = ["Frame", "deviance", "fisher_errors", "refine"]

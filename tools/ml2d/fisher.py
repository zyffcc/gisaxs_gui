"""What each incidence angle resolves (DERIVATION.md §8): Cramér–Rao bounds of the family's parameters from the
model's Jacobian (forward-mode autograd of ``render.image``), for Poisson counts with a model-error floor f per cell
(variance m + f² m², m the expected counts; f = 5 % as in the Sputter package and Paper C), profiled over every other
parameter ((F⁻¹)_hh), for single frames and the four angles together (one deposit state seen at every angle, as
between two pulses), under three assumptions on the intensity scale:

    known      the counts' absolute scale is known (an absolute intensity calibration of the instrument)
    one        one unknown constant for the whole experiment; the frames' relative scales are known (monitors)
    per frame  an unknown scale per frame (no usable monitor)
    kappa      the deposit's scale κ relative to the measured bare frame is unknown (one instrument constant: the
               bare frame is in counts, the deposit in cross-section units), the frames' scales known (monitors)

    python tools/ml2d/fisher.py --out fisher.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.ml2d.families import SPHERES  # noqa: E402
from tools.ml2d.physics.grid import default_grid  # noqa: E402
from tools.ml2d.render import bare_points, image  # noqa: E402

ANGLES = (0.1, 0.25, 0.4, 0.6)
COUNTS = (1e5, 1e6, 1e7)
SCALES = ("known", "one", "per frame", "kappa")
STATES = {
    "early (0.02 nm Au, on top)": dict(h_small=0.01, h_large=0.01, surface=0.9, depth=10.0),
    "mid (0.3 nm, a third inside)": dict(h_small=0.15, h_large=0.15, surface=0.65, depth=30.0),
    "late (3 nm, half inside)": dict(h_small=1.5, h_large=1.5, surface=0.5, depth=60.0),
}
BASE = {"R_small": 5.0, "s_small": 0.1, "R_large": 25.0, "s_large": 0.08, "spacing": 1.3, "omega": 0.2,
        "cnf_solid": 0.7, "cnf_thickness": 200.0, "pore_water": 0.0, "water_film": 0.1, "bare_factor": 1.0,
        "beam_share": 0.2, "smear_deg": 0.008, "cluster_share": 0.3, "fractal_df": 2.2, "fractal_xi": 200.0}
BARE = {"cnf_solid0": 0.7, "cnf_thickness0": 200.0, "corr": 15.0, "fibril_radius": 2.0, "fibril_share": 0.5,
        "rough_corr": 30.0, "hurst": 0.5, "beam_power": 2.0}


def _physical(z):
    out = {}
    for par, u in zip(SPHERES, torch.sigmoid(z)):
        out[par.name] = (torch.exp(math.log(par.low) + u * (math.log(par.high) - math.log(par.low))) if par.log
                         else par.low + u * (par.high - par.low))
    return out


def jacobian(z0, grid, alpha_i, bare, state):
    """μ (cells) and ∂μ/∂z (cells, P) in logit coordinates of the unit box."""
    def f(z):
        return image(_physical(z), grid, alpha_i, "cnf", bare, state)[0].reshape(-1)

    mu = f(z0).detach()
    deposit = image(_physical(z0), grid, alpha_i, "cnf", bare, state)[1].reshape(-1).detach()
    cols = []
    for i in range(len(z0)):
        t = torch.zeros_like(z0)
        t[i] = 1.0
        cols.append(torch.func.jvp(f, (z0,), (t,))[1].detach())
    return mu.numpy(), torch.stack(cols, 1).numpy(), deposit.numpy()


def information(frames, counts, scale_mode, f=0.05):
    """Fisher matrix over (P parameters, scale parameters) of a set of frames (μ, J) at ``counts`` per frame."""
    p = frames[0][1].shape[1]
    n_scale = {"known": 0, "one": 1, "per frame": len(frames), "kappa": 1}[scale_mode]
    info = np.zeros((p + n_scale, p + n_scale))
    for a, (mu, jac, deposit) in enumerate(frames):
        scale = counts / mu.sum()
        m = mu * scale
        js = jac * scale
        if n_scale:  # ∂m/∂(ln c) = m; ∂m/∂(ln κ) = the deposit term
            extra = np.zeros((len(m), n_scale))
            extra[:, 0 if scale_mode in ("one", "kappa") else a] = deposit * scale if scale_mode == "kappa" else m
            js = np.concatenate([js, extra], 1)
        w = 1.0 / (m + (f * m) ** 2)
        info += js.T @ (js * w[:, None])
    return info, p


def errors(info, p, z0):
    """Profiled 1σ in natural units (relative for log parameters), from the logit coordinates."""
    cov = np.linalg.pinv(info)[:p, :p]
    sz = np.sqrt(np.clip(np.diag(cov), 0, None))
    u = 1 / (1 + np.exp(-z0))
    du = sz * u * (1 - u)
    return [float(d * (math.log(par.high / par.low) if par.log else (par.high - par.low))) for par, d in zip(SPHERES, du)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    grid = default_grid()
    level = float(image({**BASE, **STATES["mid (0.3 nm, a third inside)"]}, grid, 0.4, "cnf",
                        bare_points({**BARE, "amp_cnf": 1e-30, "amp_roughness": 1e-30, "amp_beam": 1e-30}, grid, 0.4, "cnf"),
                        (0.7, 200.0))[1].median())
    amps = {**BARE, "amp_cnf": 0.3 * level, "amp_roughness": 0.1 * level, "amp_beam": 0.05 * level}
    result = {"parameters": [p.name for p in SPHERES], "log": [p.log for p in SPHERES], "counts": COUNTS,
              "angles": ANGLES, "scales": SCALES, "states": {}}
    for name, state in STATES.items():
        p = {**BASE, **state}
        u = np.clip(np.array([par.to_unit(p[par.name]) for par in SPHERES]), 1e-4, 1 - 1e-4)
        z0 = torch.tensor(np.log(u) - np.log1p(-u), dtype=torch.float64)
        frames = {}
        for ai in ANGLES:
            began = time.perf_counter()
            frames[ai] = jacobian(z0, grid, ai, bare_points(amps, grid, ai, "cnf"), (0.7, 200.0))
            print(f"{name} α_i {ai}: {time.perf_counter() - began:.0f} s", flush=True)
        table = {}
        for mode in SCALES:
            for counts in COUNTS:
                per = {}
                for ai in ANGLES:
                    info, n = information([frames[ai]], counts, mode)
                    per[str(ai)] = errors(info, n, z0.numpy())
                info, n = information([frames[a] for a in ANGLES], counts, mode)
                per["all four"] = errors(info, n, z0.numpy())
                table[f"{mode} | {counts:.0e}"] = per
        result["states"][name] = {"values": p, "errors": table}
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

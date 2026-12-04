"""Shards of noise-free model images of a family for training (DERIVATION.md §7, Training).

Every state draws the family's parameters uniformly in their box and the bare frame's shape and amplitudes (relative
to the deposit of a reference state, log-uniform over four decades), and is rendered at the four incidence angles:
``model`` (eq. 6.1) and ``bare`` (the frame before the first pulse), each as log₁₀ of the rate relative to the
frame's maximum in float16 (≤ 0.45 % steps within two decades of the maximum, 0.9 % below; absolute log values in
float16 would step by 1.6 %) and that maximum's log₁₀ in float32, on the cell grid. Noise,
exposure, the intensity scale and detector cut-aways are drawn anew in every training batch (``train.py``), so a shard
holds only what the physics fixes.

    python tools/ml2d/simulate.py --substrate cnf --count 50000 --seed 11 --out DATA/spheres_cnf --shard 500 \
        [--first-shard 0 --shards 10] [--device cuda]
    python tools/ml2d/simulate.py --join DATA/spheres_cnf        # manifest of the shards (SHA-256 of each)

The seed fixes every shard (numpy SeedSequence spawned per shard).
"""

from __future__ import annotations

import argparse
import hashlib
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
from tools.ml2d.render import bare_points, image  # noqa: E402
from tools.ml2d.physics.grid import default_grid  # noqa: E402

ANGLES = (0.1, 0.25, 0.4, 0.6)
SI_FIXED = {"surface": 1.0, "depth": 10.0, "cnf_solid": 0.7, "cnf_thickness": 200.0, "pore_water": 0.0}
"""On Si the CNF parameters do not exist: fixed (and not learned; ``family_parameters``)."""
REFERENCE = {"h_small": 0.1, "R_small": 5.0, "s_small": 0.1, "h_large": 1e-3, "R_large": 25.0, "s_large": 0.1,
             "spacing": 2.0, "omega": 0.3, "surface": 1.0, "depth": 10.0, "cnf_solid": 0.7, "cnf_thickness": 200.0,
             "pore_water": 0.0, "water_film": 0.1, "bare_factor": 1.0, "beam_share": 0.2, "smear_deg": 0.008}
"""The state whose deposit sets the unit of the bare frame's amplitudes (0.1 nm of 10 nm spheres at 0.4°)."""


def family_parameters(substrate: str):
    return [p for p in SPHERES if substrate == "cnf" or p.name not in SI_FIXED]


def draw_bare(rng: np.random.Generator, substrate: str, level: float) -> dict:
    amp = lambda lo, hi: level * 10 ** rng.uniform(lo, hi)  # noqa: E731
    return {"cnf_solid0": rng.uniform(0.45, 1.0), "cnf_thickness0": rng.uniform(150, 260),
            "corr": math.exp(rng.uniform(math.log(2), math.log(50))), "fibril_radius": rng.uniform(1.2, 3.0),
            "fibril_share": rng.uniform(0, 1), "rough_corr": math.exp(rng.uniform(math.log(5), math.log(200))),
            "hurst": rng.uniform(0.2, 1.0), "beam_power": rng.uniform(1.0, 3.0),
            "amp_cnf": amp(-2, 2) if substrate == "cnf" else 0.0, "amp_roughness": amp(-3, 1), "amp_beam": amp(-3, 1)}


def reference_level(grid, substrate: str) -> float:
    zero = {"amp_cnf": 0.0, "amp_roughness": 0.0, "amp_beam": 0.0, "cnf_solid0": 0.7, "cnf_thickness0": 200.0,
            "corr": 15.0, "fibril_radius": 2.0, "fibril_share": 0.5, "rough_corr": 30.0, "hurst": 0.5, "beam_power": 2.0}
    bp = bare_points(zero, grid, 0.4, substrate)
    return float(image(REFERENCE, grid, 0.4, substrate, bp, (0.7, 200.0))[1].median())


def simulate_shard(substrate: str, index: int, size: int, seed: int, out: Path, grid, level: float) -> Path:
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(index + 1)[index])
    params = family_parameters(substrate)
    shape = grid.shape
    model = np.zeros((size, len(ANGLES)) + shape, np.float16)
    bare = np.zeros((size, len(ANGLES)) + shape, np.float16)
    model_top = np.zeros((size, len(ANGLES)), np.float32)
    bare_top = np.zeros((size, len(ANGLES)), np.float32)
    units = np.zeros((size, len(params)), np.float32)
    bares = []
    for i in range(size):
        u = rng.uniform(0, 1, len(params))
        p = {par.name: par.from_unit(float(x)) for par, x in zip(params, u)}
        if substrate == "si":
            p.update(SI_FIXED)
        amps = draw_bare(rng, substrate, level)
        for j, ai in enumerate(ANGLES):
            bp = bare_points(amps, grid, ai, substrate)
            with torch.no_grad():
                frame, _deposit, _g, bare_frame = image(p, grid, ai, substrate, bp,
                                                         (amps["cnf_solid0"], amps["cnf_thickness0"]))
            for store, top, img in ((model, model_top, frame), (bare, bare_top, bare_frame)):
                rate = np.log10(np.maximum(img.cpu().numpy(), 1e-300))
                top[i, j] = rate.max()
                store[i, j] = np.maximum(rate - rate.max(), -60.0).astype(np.float16)
        units[i] = u
        bares.append(amps)
    path = out / f"shard_{index:05d}.npz"
    np.savez(path, model=model, bare=bare, model_top=model_top, bare_top=bare_top, unit=units, bare_amp=json.dumps(bares),
             parameters=json.dumps([p.name for p in params]), angles=np.array(ANGLES), substrate=substrate,
             kz_edges=grid.kz_edges, qy_edges=grid.qy_edges)
    return path


def join(folder: Path) -> Path:
    shards = sorted(folder.glob("shard_*.npz"))
    manifest = {"shards": [{"file": s.name, "sha256": hashlib.sha256(s.read_bytes()).hexdigest()} for s in shards]}
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--substrate", choices=("cnf", "si"), default="cnf")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--shard", type=int, default=500)
    parser.add_argument("--first-shard", type=int, default=0)
    parser.add_argument("--shards", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--join", type=Path)
    args = parser.parse_args(argv)
    if args.join:
        print(join(args.join))
        return 0
    torch.set_default_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    grid = default_grid()
    level = reference_level(grid, args.substrate)
    total = math.ceil(args.count / args.shard)
    last = total if args.shards is None else min(total, args.first_shard + args.shards)
    for index in range(args.first_shard, last):
        path = args.out / f"shard_{index:05d}.npz"
        if path.exists():
            continue
        began = time.perf_counter()
        size = min(args.shard, args.count - index * args.shard)
        simulate_shard(args.substrate, index, size, args.seed, args.out, grid, level)
        print(f"shard {index} ({size} states) {time.perf_counter() - began:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

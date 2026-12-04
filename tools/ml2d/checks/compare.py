"""Compare tools/ml2d's DWBA with BornAgain's images of ``bornagain_cases.py`` (PyTorch env):

    python tools/ml2d/checks/compare.py --refs <folder of the .npz> [--figure out.png]

For each case: the ratio ours/BornAgain on the pixels above 10⁻⁴ of the image's maximum, scaled by its median (the
absolute scale of BornAgain's dilute layout is not ours), and the largest and median deviation of that ratio from 1.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.ml2d.physics import shapes  # noqa: E402
from tools.ml2d.physics.dwba import amplitude  # noqa: E402
from tools.ml2d.physics.optics import k0  # noqa: E402
from tools.ml2d.physics.stack import parratt  # noqa: E402


def ours(ref, depth_from="top"):
    spec = json.loads(str(ref["spec"]))
    g = json.loads(str(ref["grid"]))
    mats = json.loads(str(ref["materials"]))
    energy = float(ref["energy"])
    n_phi, n_alpha = int(ref["n_phi"]), int(ref["n_alpha"])
    layers, (shape, metal, size, (where, depth)), alpha_i, _q_max = spec
    k = k0(energy)
    phi = g["phi_min"] + (np.arange(n_phi) + 0.5) * (g["phi_max"] - g["phi_min"]) / n_phi
    alpha = g["alpha_min"] + (np.arange(n_alpha) + 0.5) * (g["alpha_max"] - g["alpha_min"]) / n_alpha
    af, ph = np.meshgrid(alpha, phi, indexing="ij")
    ai = math.radians(alpha_i)
    qx = torch.tensor(k * (np.cos(af) * np.cos(ph) - math.cos(ai)))
    qy = torch.tensor(k * np.cos(af) * np.sin(ph))
    names = ["vacuum"] + [m for m, _t in layers] + ["Si"]
    delta = torch.tensor([0.0] + [mats[m][0] for m in names[1:]])
    beta = torch.tensor([0.0] + [mats[m][1] for m in names[1:]])
    thick = torch.tensor([0.0] + [t for _m, t in layers] + [0.0])
    inc = parratt(k, torch.tensor(ai, dtype=torch.float64), delta, beta, thick)
    ex = parratt(k, torch.tensor(af), delta, beta, thick)
    pd, pb = mats[metal]
    if where == "top":
        layer, z0, host = 0, size["radius"], (0.0, 0.0)
    else:
        layer = 1
        z0 = -depth if depth_from == "top" else -(layers[0][1] - depth)
        host = tuple(mats[layers[0][0]])
    contrast = complex(pd - host[0], -(pb - host[1]))
    if shape == "sphere":
        ff = lambda x, y, z: shapes.sphere(x, y, z, size["radius"])  # noqa: E731
    else:
        ff = lambda x, y, z: shapes.cylinder(x, y, z, size["radius"], size["length"],  # noqa: E731
                                              torch.tensor(math.radians(size["phi"]), dtype=torch.float64))
    a = amplitude(inc, ex, layer, torch.tensor(z0), qx, qy, ff) * contrast
    return (a.abs() ** 2).numpy(), np.degrees(alpha), qy.numpy()


def score(reference, model):
    """Pixels above 5 % of the reference's maximum within 7 × 7 pixels: next to a zero of the form factor any
    sub-bin shift makes the ratio explode (a pure Born case agrees to 2 × 10⁻³ in the median and to 400 at zeros)."""
    from scipy.ndimage import maximum_filter

    keep = reference > 0.05 * maximum_filter(reference, size=7)
    ratio = model[keep] / reference[keep]
    ratio = ratio / np.exp(np.median(np.log(ratio)))
    dev = np.abs(ratio - 1)
    return float(dev.max()), float(np.median(dev)), float(np.percentile(dev, 99))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args(argv)
    rows = []
    for path in sorted(args.refs.glob("*.npz")):
        ref = np.load(path)
        image = ref["image"]
        model, alpha, qy = ours(ref)
        worst, median, p99 = score(image, model)
        line = f"{path.stem:22s} max {worst:.2e}  p99 {p99:.2e}  median {median:.2e}"
        if "incnf" in path.stem:
            alt = score(image, ours(ref, depth_from="bottom")[0])
            line += f"   (depth from the film bottom instead: max {alt[0]:.2e}, median {alt[1]:.2e})"
        print(line, flush=True)
        rows.append((path.stem, image, model, alpha, qy))
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(rows)
        fig, axes = plt.subplots(n, 3, figsize=(11, 2.6 * n))
        for i, (name, image, model, alpha, qy) in enumerate(rows):
            scale = np.exp(np.median(np.log(model[image > 1e-4 * image.max()] / image[image > 1e-4 * image.max()])))
            extent = [qy.min(), qy.max(), alpha.min(), alpha.max()]
            lo = np.log10(image.max()) - 5
            axes[i, 0].imshow(np.log10(np.maximum(image, 1e-30)), origin="lower", aspect="auto", extent=extent, vmin=lo)
            axes[i, 1].imshow(np.log10(np.maximum(model / scale, 1e-30)), origin="lower", aspect="auto", extent=extent,
                              vmin=lo)
            axes[i, 2].imshow(model / scale / np.maximum(image, 1e-300), origin="lower", aspect="auto", extent=extent,
                              vmin=0.98, vmax=1.02, cmap="coolwarm")
            axes[i, 0].set_ylabel(f"{name}\nα_f (°)")
        for j, title in enumerate(("BornAgain 24", "tools/ml2d", "ratio (0.98–1.02)")):
            axes[0, j].set_title(title)
        for ax in axes[-1]:
            ax.set_xlabel("q_y (nm⁻¹)")
        fig.tight_layout()
        fig.savefig(args.figure, dpi=110)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

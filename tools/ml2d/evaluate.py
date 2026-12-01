"""Evaluate a trained network on an independent simulated test set (DERIVATION.md §7, Checks): per parameter the
coverage of its 68 % and 90 % intervals (the proposal's criterion: 90 % interval coverage) and the median error as a
share of the prior range, at fixed counts per frame (10⁴–10⁷), with the four angles and with the 0.4° frame alone.
The test set's noise and detector coverage are drawn with a fixed seed.

    python tools/ml2d/evaluate.py --network NET/spheres_cnf_v1/best.pt --data DATA/test_spheres_cnf --out report.json \
        [--figure report.png] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.ml2d.network import Network  # noqa: E402
from tools.ml2d.train import Batches, load  # noqa: E402

Z68, Z90 = 0.9944578832097535, 1.6448536269514722


def evaluate(net, test, n_states, totals, angles_mode, device, batch=128, seed=7):
    gen = torch.Generator(device=device).manual_seed(seed)
    errs, cover68, cover90, widths = [], [], [], []
    with torch.no_grad():
        for start in range(0, n_states, batch):
            rows = np.arange(start, min(start + batch, n_states))
            only = [False, False, True, False] if angles_mode == "0.4 only" else [True] * 4
            inputs, meta, present, target = test.batch(len(rows), gen, rows=rows, total_log10=totals, present=only)
            mean, log_sigma = net(inputs, meta, present)
            sigma = torch.exp(log_sigma)
            z = (target - mean) / sigma
            cover68.append((z.abs() <= Z68).float().cpu())
            cover90.append((z.abs() <= Z90).float().cpu())
            u_true, u_est = torch.sigmoid(target), torch.sigmoid(mean)
            errs.append((u_est - u_true).abs().cpu())
            widths.append((torch.sigmoid(mean + Z68 * sigma) - torch.sigmoid(mean - Z68 * sigma)).cpu() / 2)
    cat = lambda xs: torch.cat(xs).numpy()  # noqa: E731
    return {"coverage68": cat(cover68).mean(0).tolist(), "coverage90": cat(cover90).mean(0).tolist(),
            "median_error": np.median(cat(errs), 0).tolist(), "median_halfwidth68": np.median(cat(widths), 0).tolist()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--states", type=int, default=2000)
    args = parser.parse_args(argv)
    state = torch.load(args.network, map_location=args.device, weights_only=False)
    names = state["meta"]["parameters"]
    net = Network(len(names)).to(args.device)
    net.load_state_dict(state["net"])
    net.eval()
    data = load(args.data)
    n = min(args.states, len(data["unit"]))
    report = {"network": str(args.network), "test": str(args.data), "parameters": names, "states": n, "runs": {}}
    for total in (4.0, 5.0, 6.0, 7.0):
        for mode in ("all four", "0.4 only"):
            test = Batches(data, np.arange(n), args.device)
            test.set_means(*[m.to(args.device) for m in state["means"]])
            key = f"1e{int(total)} counts, {mode}"
            report["runs"][key] = evaluate(net, test, n, total, mode, args.device)
            r = report["runs"][key]
            print(key, "coverage90 median %.3f" % np.median(r["coverage90"]),
                  "median error (share of range) %.4f" % np.median(r["median_error"]), flush=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    if args.figure:
        figure(report, args.figure)
    return 0


def figure(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = report["parameters"]
    runs = report["runs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 0.32 * len(names) + 2), sharey=True)
    y = np.arange(len(names))
    colors = {"1e4": "#c6dbef", "1e5": "#6baed6", "1e6": "#2171b5", "1e7": "#08306b"}
    for key, r in runs.items():
        if "all four" not in key:
            continue
        tag = key.split()[0]
        a.plot(r["coverage90"], y, "o", color=colors[tag], label=key.split(",")[0])
        b.plot(np.array(r["median_error"]) * 100, y, "o", color=colors[tag], label=key.split(",")[0])
    a.axvline(0.9, color="#5b636e", lw=1, ls="--")
    a.set_xlim(0.5, 1.0)
    a.set_xlabel("90 % interval coverage (target 0.90)")
    b.set_xscale("log")
    b.set_xlabel("median |error|, % of the prior range")
    a.set_yticks(y, names)
    a.invert_yaxis()
    b.legend(frameon=False, fontsize=8)
    for ax in (a, b):
        ax.grid(axis="x", color="#e3e6ea")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")


if __name__ == "__main__":
    raise SystemExit(main())

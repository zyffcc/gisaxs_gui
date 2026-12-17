"""The automatic GISAXS analysis on cuts with the waves the surface reflects: which shape it reports, and how often an
upright cylinder it reports at high q₊R stands for spheres (the flag ``cyl_sphere``).

The cuts are the first N of the fresh set of ``posterior_recovery.py`` drawn with the four DWBA terms on bare Si
(``recovery_cases``, ``--scattering dwba --substrate si``): one or two populations of spheres or upright cylinders with
a paracrystal, Poisson counts. Each cut goes through Predict parameters as the automatic analysis calls it (one or two
populations of spheres and upright cylinders, with or without a paracrystal, seed 0, the shipped sampling settings) at
level 2 (the Born term at the cut's q₊, the substrate unknown: what the automatic analysis does) and at level 3 (both
angles: spheres with the exit-reflected path and a free effective reflection coefficient). The reported solution is
the first, as in the automatic analysis.

Per level: how often the reported families are the true ones, how often every R is within 15 % of the truth (same
number of populations), the median of the largest relative R error, the median time per cut on one core; and the same
split by whether the reported solution carries ``cyl_sphere`` (Physics and Methods 8.5 and 9.13).
usage: python tools/benchmarks/auto_shape.py [--n 200] [--workers 10] [--levels 2,3]
Writes auto_shape.json and per_cut/auto_shape.json.gz beside the script.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
GIMAP = HERE.parents[1]
for _path in (str(HERE), str(GIMAP)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import recovery_cases as fr  # noqa: E402
from case_streams import SETS  # noqa: E402
from src.gimap.features.fitting.domain.posterior import encoding as E  # noqa: E402
from src.gimap.features.fitting.domain.posterior import network, refine  # noqa: E402
from src.gimap.features.fitting.infrastructure.reproduce_fit import predict_options  # noqa: E402

SET = "fresh"
SEED0 = SETS[SET][1]
FAMILY = {"sphere": "sphere", "vc": "vertical_cylinder"}
WITHIN = 0.15
NETWORK = None


def _init():
    global NETWORK
    fr.set_truth("dwba", "si")
    NETWORK = network.load()


def _populations(solution) -> list[dict]:
    """The reported populations by increasing radius: family and R."""
    types = E.composition_types(solution.composition)
    return [dict(family=family, R=float(solution.values[f"R_{n}"].best))
            for n, (family, _structure) in enumerate(types, 1)]


def run(job) -> dict:
    index, levels = job
    case = fr.draw(index, SEED0, set_name=SET)
    intensity, sigma = fr.curve(case)
    qz, qz_minus = float(fr.GEOM.qz_vacuum), float(fr.qz_minus())
    out = dict(index=index, truth=[dict(family=FAMILY[p["shape"]], R=float(p["R"]))
                                   for p in sorted(case["populations"], key=lambda p: p["R"])])
    for level in levels:
        tick = time.perf_counter()
        payload = dict(seed=0, qz=qz, reflected_beam=True, allowed=E.select(("sphere", "vertical_cylinder"), 2))
        if level == 3:
            payload["qz_minus"] = qz_minus
        best = refine.predict(NETWORK, fr.Q, intensity, sigma, **predict_options(payload))[0]
        out[f"level{level}"] = dict(model=best.name, populations=_populations(best), flags=list(best.flags),
                                    chi2=float(best.chi2_reduced), probability=float(best.probability),
                                    seconds=time.perf_counter() - tick)
    return out


def _score(results, level) -> dict:
    groups = {"all": [], "cyl_sphere": [], "no cyl_sphere": []}
    for r in results:
        got, truth = r[f"level{level}"]["populations"], r["truth"]
        family = sorted(p["family"] for p in got) == sorted(p["family"] for p in truth)
        error = (max(abs(g["R"] - t["R"]) / t["R"] for g, t in zip(got, truth)) if len(got) == len(truth)
                 else float("inf"))
        row = (family, error <= WITHIN, error, r[f"level{level}"]["seconds"])
        groups["all"].append(row)
        flagged = any(flag.startswith("cyl_sphere") for flag in r[f"level{level}"]["flags"])
        groups["cyl_sphere" if flagged else "no cyl_sphere"].append(row)
    summary = {}
    for name, rows in groups.items():
        errors = [row[2] for row in rows if np.isfinite(row[2])]
        summary[name] = dict(cuts=len(rows), families_right=sum(row[0] for row in rows),
                             all_R_within_15_percent=sum(row[1] for row in rows),
                             median_largest_R_error_percent=round(100 * float(np.median(errors)), 2) if errors else None)
    summary["median_seconds"] = round(float(np.median([row[3] for row in groups["all"]])), 1)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--levels", default="2,3")
    a = ap.parse_args()
    levels = tuple(int(level) for level in a.levels.split(","))
    results = []
    with Pool(a.workers, initializer=_init) as pool:
        for n, r in enumerate(pool.imap_unordered(run, [(i, levels) for i in range(a.n)]), 1):
            results.append(r)
            print(f"[{n}/{a.n}] cut {r['index']}: " + ", ".join(f"level {lv} {r[f'level{lv}']['model']}"
                                                                for lv in levels), flush=True)
    results.sort(key=lambda r: r["index"])
    summary = dict(cuts=a.n, set=SET, seed0=SEED0, truth="four-term DWBA on Si", network=network.path().name,
                   levels={str(level): _score(results, level) for level in levels})
    (HERE / "auto_shape.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (HERE / "per_cut").mkdir(exist_ok=True)
    with gzip.open(HERE / "per_cut" / "auto_shape.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(results, handle)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

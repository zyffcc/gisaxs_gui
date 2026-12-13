"""The GALAXI frame fitted in 2D with GIMaP's layered model (Physics and Methods 13.6), and what the whole map
determines that the Yoneda cut does not.

1. Cells: rows of one pixel in alpha_f (0.05-1.6 deg), |q_y| columns logarithmic (x 1.05) but at least two pixels wide
   (0.08-1.2 nm^-1); module gaps, pixels within 12 px of the specular spot and the band alpha_f 0.40-0.53 deg below
   |q_y| = 0.12 nm^-1 (the specular rod) are left out. Geometry as tests/data/external/README.md documents it.
2. The sample of BornAgain r23 (rawEx/fit/scatter2d/hardcode_galaxi.py): Si / PTFE 22.1 nm / HMDSO 18.5 nm with its
   indices at 1.34 A, Ag particles resting on the bottom of the HMDSO. Fits: spheres; spheroids; spheroids with an
   exit-angle resolution of a core and a tail and an alpha_f offset; BornAgain's own particles (R 5.75 nm, D 53.6 nm,
   disorder 10.5 nm, one size or a log-normal width 0.4) with only the smear and the scales free.
3. Recovery: the spheroid fit with Poisson noise, fitted on the whole map and on the Yoneda rows alone (alpha_f
   0.169-0.192 deg, the rows of Analyze's cut), from a grid of starts: the best end and how much worse the next
   distinct end is.

usage: python tools/benchmarks/galaxi_2d.py [--quick] [--out FILE]    (default: galaxi_2d.json next to this script)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("GIMAP_HOME", tempfile.mkdtemp(prefix="gimap_home_"))

from src.gimap.features.prediction.domain.spray.layered import Film, LayeredPattern, Sample  # noqa: E402
from src.gimap.features.prediction.domain.spray.layered_fit import Cells, expected, fit  # noqa: E402
from src.gimap.features.prediction.domain.spray.optics import Index  # noqa: E402

FRAME = REPO / "tests/data/external/gisaxs_galaxi/galaxi_data.tif"
WAVELENGTH_NM, ALPHA_I, DISTANCE_MM, PIXEL_MM = 0.134, 0.463, 1730.0, 0.172
BEAM = (597.1, 719.6)  # canonical pixels (x, y): corners on integers, row 0 at the top
K0 = 2.0 * math.pi / WAVELENGTH_NM
SI, AG = Index(5.7816e-6, 1.0229e-7), Index(2.2475e-5, 1.6152e-6)
PTFE, HMDSO = Index(5.20509e-6, 1.9694e-8), Index(2.0888e-6, 1.3261e-8)
FILMS = (Film("HMDSO", HMDSO, 18.5), Film("PTFE", PTFE, 22.1))
CUT_ROWS = (0.169, 0.192)
BORNAGAIN = {"R": 5.75, "D": 53.6, "omega": 10.5 / 53.6}


def frame() -> np.ndarray:
    from src.gimap.shared.detector_io import load_detector_image
    image = load_detector_image(str(FRAME))
    return np.asarray(getattr(image, "data", image), float)


def angles(shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """alpha_f (deg), q_y and q_x (nm^-1) of every pixel's centre; no tilt."""
    i, j = np.indices(shape)
    x = (j + 0.5 - BEAM[0]) * PIXEL_MM
    y = (BEAM[1] - i - 0.5) * PIXEL_MM
    ai = math.radians(ALPHA_I)
    r = np.sqrt(DISTANCE_MM**2 + x**2 + y**2)
    kx = (DISTANCE_MM * math.cos(ai) + y * math.sin(ai)) / r
    kz = (y * math.cos(ai) - DISTANCE_MM * math.sin(ai)) / r
    return np.degrees(np.arcsin(kz)), K0 * x / r, K0 * (kx - math.cos(ai))


def cells(data: np.ndarray, q_min: float = 0.08):
    """(exit angles of the rows, q_par (rows, columns), Cells) of the frame."""
    af, qy, qx = angles(data.shape)
    i, j = np.indices(data.shape)
    specular = BEAM[1] - DISTANCE_MM * math.tan(2.0 * math.radians(ALPHA_I)) / PIXEL_MM
    valid = np.isfinite(data) & (data >= 0) & ((i + 0.5 - specular) ** 2 + (j + 0.5 - BEAM[0]) ** 2 > 12.0**2)
    step = math.degrees(math.atan(PIXEL_MM / DISTANCE_MM))
    edges_af = np.arange(0.03, 1.6 + step, step)
    pixel_q = K0 * PIXEL_MM / DISTANCE_MM
    edges_q = [0.04]
    while edges_q[-1] < 1.2:
        edges_q.append(max(edges_q[-1] * 1.05, edges_q[-1] + 2.0 * pixel_q))
    edges_q = np.array(edges_q)
    aq = np.abs(qy)
    inside = valid & (af >= edges_af[0]) & (af < edges_af[-1]) & (aq >= edges_q[0]) & (aq < edges_q[-1])
    row, column = np.digitize(af[inside], edges_af) - 1, np.digitize(aq[inside], edges_q) - 1
    shape = (len(edges_af) - 1, len(edges_q) - 1)
    counts, pixels, sum_q, sum_qx = (np.zeros(shape) for _ in range(4))
    for target, value in ((counts, data[inside]), (pixels, 1.0), (sum_q, aq[inside]), (sum_qx, qx[inside])):
        np.add.at(target, (row, column), value)
    rows_af = 0.5 * (edges_af[:-1] + edges_af[1:])
    columns_q = np.sqrt(edges_q[:-1] * edges_q[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        q_par = np.where(pixels > 0, np.hypot(sum_qx / pixels, sum_q / pixels), columns_q[None, :])
    keep_rows = (rows_af >= 0.05) & (rows_af <= 1.6)
    ok = (pixels > 0) & keep_rows[:, None] & (columns_q[None, :] >= q_min)
    ok &= ~((rows_af[:, None] > 0.40) & (rows_af[:, None] < 0.53) & (columns_q[None, :] < 0.12))
    used = np.flatnonzero(keep_rows)
    sub = ok[used]
    r, c = np.nonzero(sub)
    return rows_af[used], q_par[used], Cells(counts[used][sub], pixels[used][sub], r, c)


def rows_only(alpha_f, q_par, data: Cells, low: float, high: float):
    """The same cells on the rows with low <= alpha_f <= high alone."""
    keep = (alpha_f[data.row] >= low) & (alpha_f[data.row] <= high)
    used = np.unique(data.row[keep])
    remap = {r: k for k, r in enumerate(used)}
    return alpha_f[used], q_par[used], Cells(data.counts[keep], data.pixels[keep],
                                             np.array([remap[r] for r in data.row[keep]]), data.column[keep])


def sample(shape: str) -> Sample:
    return Sample(FILMS, SI, AG, host=1, resting="bottom", shape=shape)


def report(label: str, result, seconds: float) -> dict:
    line = {e.name: [round(e.value, 4), round(e.low, 4), round(e.high, 4)] for e in result.estimates}
    print(f"{label}: chi2/nu {result.misfit:.3f}  " + "  ".join(f"{n} {v[0]:.4g} [{v[1]:.4g}, {v[2]:.4g}]"
                                                              for n, v in line.items()) + f"  ({seconds:.0f} s)", flush=True)
    return {"misfit": round(result.misfit, 4), "estimates": line, "scale": result.scale,
            "background_per_pixel": round(result.background, 4), "start": result.start, "iterations": result.iterations,
            "seconds": round(seconds, 1)}


def run(label, pattern, data, fixed, free, starts, out):
    began = time.perf_counter()
    result = fit(pattern, data, fixed, free, starts)
    out[label] = report(label, result, time.perf_counter() - began)
    return result


def ends(pattern, data, fixed, free, starts) -> list[tuple[float, dict]]:
    """χ² and values at the end of every start, best first."""
    found = []
    for start in starts:
        result = fit(pattern, data, fixed, free, [start])
        chi2 = result.misfit * max(len(data.counts) - len(free) - 2, 1)
        found.append((chi2, {n: round(result.values[n], 4) for n in free}))
    return sorted(found, key=lambda item: item[0])


def recovery(truth: dict, alpha_f, q_par, data: Cells, seed: int, quick: bool) -> dict:
    pattern = LayeredPattern(sample("spheroid"), K0, ALPHA_I, alpha_f, q_par)
    mean = expected(pattern, data, truth)[0]
    noisy = Cells(np.random.default_rng(seed).poisson(mean).astype(float), data.pixels, data.row, data.column)
    grid = [dict(R=R, s=0.3, D=D, omega=0.25, aspect=e, smear=truth["smear"])
            for R in (2.5, 6.0) for D in (30.0, 60.0, 120.0, 240.0) for e in (0.5, 1.2)]
    out = {"seed": seed}
    for label in ("map", "cut"):
        if label == "map":
            here, free, starts = pattern, ["R", "s", "aspect", "D", "omega", "smear"], grid[::4 if quick else 2]
            cells_here, fixed = noisy, {}
        else:
            af_cut, q_cut, cells_here = rows_only(alpha_f, q_par, noisy, *CUT_ROWS)
            here = LayeredPattern(sample("spheroid"), K0, ALPHA_I, af_cut, q_cut)
            free, starts, fixed = ["R", "s", "aspect", "D", "omega"], grid[::2 if quick else 1], {"smear": truth["smear"]}
        found = ends(here, cells_here, fixed, free, [{n: s[n] for n in free} for s in starts])
        best = found[0][0]
        distinct = [(c, v) for c, v in found if any(abs(v[n] / found[0][1][n] - 1.0) > 0.05 for n in ("R", "aspect", "D"))]
        result = fit(here, cells_here, fixed, free, [found[0][1]])
        out[label] = {"cells": int(len(cells_here.counts)), "best": report(f"seed {seed} {label}", result, 0.0),
                      "next_distinct_delta_chi2": round(distinct[0][0] - best, 1) if distinct else None,
                      "ends": [[round(c - best, 2), v] for c, v in found]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer starts and one recovery seed")
    parser.add_argument("--out", type=Path, default=HERE / "galaxi_2d.json")
    options = parser.parse_args()
    alpha_f, q_par, data = cells(frame())
    print(f"cells {len(data.counts)} on {len(alpha_f)} rows x {q_par.shape[1]} columns, {data.counts.sum():.0f} counts")
    out = {"cells": int(len(data.counts)), "rows": int(len(alpha_f)), "columns": int(q_par.shape[1]), "fits": {}}
    fits = out["fits"]
    spheres = LayeredPattern(sample("sphere"), K0, ALPHA_I, alpha_f, q_par)
    spheroids = LayeredPattern(sample("spheroid"), K0, ALPHA_I, alpha_f, q_par)
    grid = [dict(R=R, s=0.3, D=D, omega=0.25, smear=0.02, aspect=0.7)
            for R in (2.5, 6.0) for D in (40.0, 80.0)][: 2 if options.quick else None]
    shape = ["R", "s", "D", "omega", "smear"]
    run("spheres", spheres, data, {}, shape, [{n: s[n] for n in shape} for s in grid], fits)
    best = run("spheroids", spheroids, data, {}, shape + ["aspect"], grid, fits)
    start = {**{n: best.values[n] for n in shape + ["aspect"]}, "smear": 0.01, "tail": 0.04, "tail_share": 0.5,
             "af_shift": 0.0}
    run("spheroids, core and tail, alpha_f offset", spheroids, data, {}, list(start), [start], fits)
    for width in (0.0, 0.4):
        fixed = dict(BORNAGAIN, s=width)
        run(f"BornAgain particles, s {width}", spheres, data, fixed, ["smear"], [{"smear": 0.02}], fits)
        run(f"BornAgain particles, s {width}, aspect free", spheroids, data, fixed, ["smear", "aspect"],
            [{"smear": 0.02, "aspect": 0.7}], fits)
    truth = dict(best.values)
    out["recovery"] = {"truth": {n: round(truth[n], 4) for n in shape + ["aspect"]},
                       "runs": [recovery(truth, alpha_f, q_par, data, seed, options.quick)
                                for seed in ((1,) if options.quick else (1, 2))]}
    options.out.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print("wrote", options.out)


if __name__ == "__main__":
    main()

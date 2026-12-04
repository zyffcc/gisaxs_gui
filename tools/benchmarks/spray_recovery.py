"""How well the fit of 2D Prediction finds a simulated spray state again, and whether its intervals hold the truth.

    python tools/benchmarks/spray_recovery.py --substrate si --cases 8 --start near --json si_near.json

Every case draws a state (z normal with a spread of 0.9, so the whole range of every parameter but its ends), computes
its patterns at 0.1°, 0.25°, 0.4° and 0.6° with the model itself on a Pilatus 2M at 3.5 m (3 × 10⁶ counts per frame,
20 s of the bare substrate per angle, counting noise on both) and fits them. The substrate scatters as the field at
its scatterers (in the dry cellulose film, or just below the surface of silicon) times a smooth curve. The fit is told
the dry film (``--film``: told another one, to see what a wrong film does). ``near``: from a start 0.3 away from the
truth in every z, about a network's error; ``none``: without any start, as a first fit without a network.

A fit has found the state when its misfit is within 2 % of the one reached from the truth itself. Printed per case and
at the end: the time, the model error (about 0 for a found state: the model made the data; a wrong one above 10 % is
marked as an indication only), how many values lie in their 68 % interval, and the largest distance from the truth in
σ. The model of the data is the model of the fit: this checks the fit, not the physics. It runs at below normal
priority.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.gimap.features.prediction.domain.spray import family  # noqa: E402
from src.gimap.features.prediction.domain.spray.expected import Expected, Frame  # noqa: E402
from src.gimap.features.prediction.domain.spray.fields import DRY_FILM  # noqa: E402
from src.gimap.features.prediction.domain.spray.fit import _solve, fit  # noqa: E402
from src.gimap.features.prediction.domain.spray.grid import both_sides, default_grid, ideal_pixels  # noqa: E402
from src.gimap.features.prediction.domain.spray.optics import optics  # noqa: E402
from src.gimap.features.prediction.domain.spray.pattern import Pattern  # noqa: E402
from src.gimap.integrations.jobs.priority import lower_priority  # noqa: E402

ENERGY_KEV, ANGLES = 10.0, (0.1, 0.25, 0.4, 0.6)
COUNTS, BARE_SECONDS = 3e6, 20.0
CORRELATION_NM = 10.0
"""Of the smooth curve (Debye–Bueche)."""
FOUND = 1.02
"""A misfit at most this many times the one reached from the truth: the fit found the state."""
LIMIT = 0.10
"""Above this model error GIMaP marks the values as indications only."""


def simulate(values: dict, substrate: str, generator: np.random.Generator, *, angles=ANGLES, counts: float = COUNTS,
             bare: bool = True, error: float = 0.0, dry_film=DRY_FILM) -> list[Frame]:
    """The frames of one state, with bare frames or without; ``error``: a relative model error per cell."""
    grid, constants = default_grid(), optics(ENERGY_KEV)
    ideal = ideal_pixels(grid, constants.k0, 172e-6 / 3.5)
    pixels = np.floor(ideal) + (generator.random(ideal.shape) < ideal - np.floor(ideal))
    pixels[grid.rows < 0.03] = 0
    frames = []
    for alpha in angles:
        pattern = Pattern(constants, substrate, alpha, grid.rows, grid.side, dry_film=dry_film)
        smear, deposit = pattern.smear(values["smear_deg"]), pattern.deposit(values)
        before, now = (field[:, None] for field in pattern.substrate_fields(values))
        points, beam = pattern.points, pattern.beam_path(2.0)
        q_z = constants.k0 * (np.sin(points.alpha_f) + np.sin(points.alpha_i))[:, None]
        curve = 1.0 / (1.0 + (points.q_par**2 + q_z**2) * CORRELATION_NM**2) ** 2
        curve = 0.6 * curve / np.median(curve) + 0.4 * beam / np.median(beam)
        curve *= np.median(deposit) / np.median(before * curve)
        share = values["beam_share"]
        changed = values["bare_factor"] * (1.0 - share) * now + share * before
        rate, substrate_rate = both_sides(smear @ (changed * curve + deposit)), both_sides(smear @ (before * curve))
        flux = counts / float((rate * pixels).sum())
        rate = rate * np.exp(error * generator.normal(size=rate.shape)) if error else rate
        first = (generator.poisson(substrate_rate * pixels * flux * BARE_SECONDS).astype(float), pixels * BARE_SECONDS)
        frames.append(Frame(alpha, generator.poisson(rate * pixels * flux).astype(float), pixels, *(first if bare else ())))
    return frames


def case(substrate: str, seed: int, start: str, film=DRY_FILM) -> dict:
    generator, names = np.random.default_rng(seed), [p.name for p in family.parameters(substrate)]
    truth = generator.normal(0, 0.9, len(names))
    frames = simulate(family.values(substrate, truth), substrate, generator)
    starts = [("near the truth", truth + 0.3 * generator.normal(0, 1, len(names)))] if start == "near" else None
    began = time.perf_counter()
    result = fit(frames, default_grid(), substrate, ENERGY_KEV, starts, dry_film=film)
    seconds = time.perf_counter() - began
    model = Expected(frames, default_grid(), substrate, ENERGY_KEV, dry_film=film)
    _x, reachable = _solve(model, model.start(truth)[0], False, 30, lambda: None)
    model.close()
    pulls = np.array([abs(one.z - truth[names.index(one.name)]) / max(one.sigma, 1e-9) for one in result.estimates])
    return {"seed": seed, "seconds": round(seconds, 1), "model_error": round(result.model_error, 4),
            "misfit": round(result.misfit, 4), "misfit_from_truth": round(reachable, 4),
            "found": bool(result.misfit <= FOUND * reachable), "marked": result.model_error > LIMIT,
            "other_solutions": len(result.alternatives), "in_68": round(float(np.mean(pulls < 1)), 2),
            "median_pull": round(float(np.median(pulls)), 2), "largest_pull": round(float(pulls.max()), 1),
            "water_film_nm": round(family.values(substrate, truth)["water_film"], 2)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--substrate", choices=family.SUBSTRATES, default="si")
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--start", choices=("near", "none"), default="near")
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--film", type=float, nargs=2, default=DRY_FILM, metavar=("SHARE", "NM"),
                        help="the dry film the fit assumes (the simulated one: %(default)s)")
    parser.add_argument("--json", type=Path, help="also write the result to this JSON file")
    args = parser.parse_args(argv)
    lower_priority()
    cases = []
    for seed in range(args.first_seed, args.first_seed + args.cases):
        cases.append(case(args.substrate, seed, args.start, tuple(args.film)))
        print(json.dumps(cases[-1]), flush=True)
    found = [one for one in cases if one["found"]]
    summary = {
        "substrate": args.substrate, "start": args.start, "film": list(args.film), "cases": len(cases),
        "found": len(found),
        "not_found_and_not_marked": sum(not one["found"] and not one["marked"] for one in cases),
        "median_seconds": float(np.median([one["seconds"] for one in cases])),
        "in_68_of_found": round(float(np.mean([one["in_68"] for one in found])), 2) if found else None,
        "largest_pull_of_found": max((one["largest_pull"] for one in found), default=None),
    }
    print(json.dumps(summary, indent=1))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "cases": cases}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

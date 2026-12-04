"""Reference images from BornAgain 24 for the forward model of tools/ml2d (DERIVATION.md §4–5; Sputter library rule
3: a component is compared with BornAgain before any fit). Runs in an environment with BornAgain (GIMaP's GUI env):

    python tools/ml2d/checks/bornagain_cases.py --out <folder>

writes one ``<case>.npz`` per case (the image on a (α_f, φ_f) grid and every input), compared by ``compare.py``
(PyTorch env). Dilute particles (no interference), averaged materials off, 10 keV. Nothing measured is used.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.ml2d.physics.optics import decrement, k0, mix, wavelength_nm  # noqa: E402

ENERGY = 10.0
N_PHI, N_ALPHA = 120, 110


def materials():
    return {
        "Au": decrement("Au", ENERGY), "Ag": decrement("Ag", ENERGY), "Si": decrement("Si", ENERGY),
        "SiO2": decrement("SiO2", ENERGY), "CNF": mix({"cellulose": 0.7}, ENERGY),
    }


CASES = {
    # name: (stack [(material, thickness)], particle, alpha_i, q_max)
    "sphere5_si_a04": ([], ("sphere", "Au", dict(radius=5.0), ("top", 0.0)), 0.4, 2.0),
    "sphere25_si_a01": ([], ("sphere", "Au", dict(radius=25.0), ("top", 0.0)), 0.1, 0.6),
    "sphere5_oncnf_a025": ([("CNF", 200.0), ("SiO2", 2.0)], ("sphere", "Au", dict(radius=5.0), ("top", 0.0)), 0.25, 2.0),
    "sphere5_incnf_a01": ([("CNF", 200.0), ("SiO2", 2.0)], ("sphere", "Au", dict(radius=5.0), ("film", 50.0)), 0.1, 2.0),
    "sphere5_incnf_a04": ([("CNF", 200.0), ("SiO2", 2.0)], ("sphere", "Au", dict(radius=5.0), ("film", 50.0)), 0.4, 2.0),
    "rod_x_si_a04": ([], ("cylinder", "Au", dict(radius=5.0, length=50.0, phi=0.0), ("top", 0.0)), 0.4, 1.5),
    "rod_30_si_a04": ([], ("cylinder", "Au", dict(radius=5.0, length=50.0, phi=30.0), ("top", 0.0)), 0.4, 1.5),
    "wire_x_cnf_a025": ([("CNF", 200.0), ("SiO2", 2.0)],
                        ("cylinder", "Ag", dict(radius=20.0, length=3000.0, phi=0.0), ("top", 0.0)), 0.25, 0.8),
}


def grid(alpha_i, q_max):
    k = k0(ENERGY)
    a_lo, a_hi = math.radians(0.02), math.radians(1.6)
    phi_max = math.asin(min(0.99, q_max / k))
    return dict(phi_min=1e-5, phi_max=phi_max, alpha_min=a_lo, alpha_max=a_hi)


def run_case(name, spec):
    import bornagain as ba

    layers, (shape, metal, size, (where, depth)), alpha_i, q_max = spec
    mats = materials()
    vacuum = ba.Vacuum()
    ba_mat = {key: ba.RefractiveMaterial(key, (0.5, 0.5, 0.5), d.delta, d.beta) for key, d in mats.items()}
    if shape == "sphere":
        ff = ba.Sphere(size["radius"] * ba.nm)
    else:
        ff = ba.Cylinder(size["radius"] * ba.nm, size["length"] * ba.nm)
    particle = ba.Particle(ba_mat[metal], ff)
    below0 = particle.height_below_center()
    if shape == "cylinder":  # axis along z → along x, then turned about z by φ
        particle.rotate(ba.RotationY(90 * ba.deg))
        particle.rotate(ba.RotationZ(size["phi"] * ba.deg))
    below = particle.height_below_center()
    # BornAgain 24 puts a particle's bottom at the *bottom* interface of its layer (the surface for the vacuum on top)
    # and moves it from there — found by comparison: a translation by R put a sphere's centre at 2R on Si, and an
    # untranslated sphere in a 200 nm film matched our model with its centre 5 nm above the film's bottom (median
    # deviation 6 × 10⁻⁴); translations below the bottom all give one identical (invalid) image.
    # Centre height above the layer's bottom: on the surface R; in the film t_f − depth.
    centre = size["radius"] if where == "top" else layers[0][1] - depth
    particle.translate(ba.R3(0, 0, centre - below))
    layout = ba.Dilute2D(0.001, particle)
    sample = ba.Sample()
    top = ba.Layer(vacuum)
    films = [ba.Layer(ba_mat[m], t * ba.nm) for m, t in layers]
    if where == "top":
        top.deposit2D(layout)
    else:
        films[0].deposit2D(layout)
    sample.addLayer(top)
    for film in films:
        sample.addLayer(film)
    sample.addLayer(ba.Layer(ba_mat["Si"]))
    g = grid(alpha_i, q_max)
    detector = ba.SphericalDetector(N_PHI, g["phi_min"], g["phi_max"], N_ALPHA, g["alpha_min"], g["alpha_max"])
    beam = ba.Beam(1.0, wavelength_nm(ENERGY) * ba.nm, alpha_i * ba.deg)
    simulation = ba.ScatteringSimulation(beam, sample, detector)
    simulation.options().setUseAvgMaterials(False)
    result = simulation.simulate()
    image = np.asarray(result.npArray() if hasattr(result, "npArray") else result.intensities(), float)
    info = dict(below_center_before=below0, below_center_after=below, centre=centre)
    return image, g, info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    mats = {k: [v.delta, v.beta] for k, v in materials().items()}
    for name in args.cases:
        image, g, info = run_case(name, CASES[name])
        np.savez(args.out / f"{name}.npz", image=image, spec=json.dumps(CASES[name]), grid=json.dumps(g),
                 materials=json.dumps(mats), info=json.dumps(info), n_phi=N_PHI, n_alpha=N_ALPHA, energy=ENERGY)
        print(name, image.shape, f"max {image.max():.3e}", info, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

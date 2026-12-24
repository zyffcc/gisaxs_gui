"""cut_model's particles inside a film against BornAgain (Physics and Methods 9.21).

Spheres (R = 6 nm, δ 1.4e-5, β 1.2e-6) in a film (δ 2.0e-6, β 3e-9, 40 nm) on a substrate (δ 3.2e-6, β 4e-8),
λ 0.1 nm, α_i 0.20°; synthetic constants. Cases:
  depth    every centre 12 nm below the film's top (BornAgain: ``suspend2D``, the sphere moved down by 6 nm)
  spread   centres uniform in depth (BornAgain: ``fill3D`` of ``Dilute3D``, which keeps them inside the film)
each on a horizontal cut at α_f = 0.25° (φ_f 0.02–1.4°) and on a vertical cut at φ_f = 0.05° (α_f 0.02–0.80°, below
and above the film's critical angle 0.115°). A third case, slices, checks the DA's coherent term: spheres of
R = 4 and 7 nm (number weights 0.6 and 0.4) spread through the film, ordered by a radial paracrystal (D 22 nm, Gaussian
spread 3 nm) on the horizontal cut; BornAgain with one layout per depth (a Mixture of the sizes present there,
abundances ρ_n = w_n / (t − 2R_n), summed with the weight ρ(d) dd), cut_model's P̂ + C (S − 1) with the paracrystal's
S(q) (Physics and Methods 9.21). BornAgain's average layer materials are switched off: cut_model takes
the film's δ and β as given. Compared after one scale per curve (``deviation``). Also writes the
BornAgain curves to tests/data/film_particles_bornagain.json for the tests (BornAgain is not a test dependency).
Needs BornAgain 24.
usage: python tools/benchmarks/film_particles_bornagain.py   (writes film_particles_bornagain.json next to itself)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.gimap.features.fitting.domain.cut_model.film import Film, channels, sphere_average  # noqa: E402
from src.gimap.features.fitting.domain.cut_model.geometry import Geometry  # noqa: E402
from src.gimap.features.fitting.domain.cut_model.model import size_averages  # noqa: E402

WAVELENGTH_NM, ALPHA_I = 0.1, 0.20
FILM, SUBSTRATE, PARTICLE = (2.0e-6, 3e-9), (3.2e-6, 4e-8), (1.4e-5, 1.2e-6)
THICKNESS, RADIUS, DEPTH = 40.0, 6.0, 12.0
K = 2 * math.pi / WAVELENGTH_NM
SIZES, NUMBER_WEIGHTS = (4.0, 7.0), (0.6, 0.4)
PEAK_DISTANCE, PEAK_SPREAD = 22.0, 3.0
DEPTH_STEP = 0.25


def q_parallel(alpha_f_deg, phi_deg):
    a_i, a_f, phi = (np.radians(v) for v in (ALPHA_I, alpha_f_deg, phi_deg))
    return np.hypot(K * (np.cos(a_f) * np.cos(phi) - np.cos(a_i)), K * np.cos(a_f) * np.sin(phi))


def bornagain(placement, alpha_f_deg, phi_deg):
    import bornagain as ba
    grey = (0.5, 0.5, 0.5)
    film = ba.RefractiveMaterial("film", grey, *FILM)
    substrate = ba.RefractiveMaterial("substrate", grey, *SUBSTRATE)
    sphere = ba.Particle(ba.RefractiveMaterial("particle", grey, *PARTICLE), ba.Sphere(RADIUS * ba.nm))
    layer = ba.Layer(film, THICKNESS * ba.nm)
    if placement == "depth":
        sphere.translate(ba.R3(0, 0, -(DEPTH - RADIUS) * ba.nm))
        layer.suspend2D(ba.Dilute2D(1e-4, sphere))
    else:
        layer.fill3D(ba.Dilute3D(1e-7, sphere))
    sample = ba.Sample()
    for item in (ba.Layer(ba.Vacuum()), layer, ba.Layer(substrate)):
        sample.addLayer(item)
    out = []
    for a_f in np.atleast_1d(alpha_f_deg):
        phi = np.radians(np.atleast_1d(phi_deg))
        step = phi[1] - phi[0] if phi.size > 1 else 1e-4
        detector = ba.SphericalDetector(phi.size, phi[0] - step / 2, phi[-1] + step / 2, 1,
                                        math.radians(a_f) - 1e-7, math.radians(a_f) + 1e-7)
        simulation = ba.ScatteringSimulation(ba.Beam(1e8, WAVELENGTH_NM * ba.nm, ALPHA_I * ba.deg), sample, detector)
        simulation.options().setUseAvgMaterials(False)
        out.append(np.asarray(simulation.simulate().intensities(), float).reshape(-1))
    return np.array(out)


def paracrystal(q):
    """The radial paracrystal's S(q) (Gaussian nearest-neighbour distances)."""
    damping = np.exp(-0.5 * (q * PEAK_SPREAD) ** 2)
    return (1 - damping ** 2) / (1 - 2 * damping * np.cos(q * PEAK_DISTANCE) + damping ** 2)


def bornagain_slices(phi_deg):
    """Two sizes spread through the film in the DA: one BornAgain layout per depth, summed with the weight ρ(d) dd."""
    import bornagain as ba
    grey = (0.5, 0.5, 0.5)
    radii, weights = np.array(SIZES), np.array(NUMBER_WEIGHTS)
    density = weights / (THICKNESS - 2 * radii)
    phi = np.radians(np.asarray(phi_deg, float))
    step = phi[1] - phi[0]
    total = np.zeros(phi.size)
    for depth in np.arange(radii.min() + DEPTH_STEP / 2, THICKNESS - radii.min(), DEPTH_STEP):
        present = (radii <= depth) & (radii <= THICKNESS - depth)
        mixture = ba.Mixture()
        for radius, rho in zip(radii[present], density[present]):
            sphere = ba.Particle(ba.RefractiveMaterial("particle", grey, *PARTICLE), ba.Sphere(radius * ba.nm))
            sphere.translate(ba.R3(0, 0, -(depth - radius) * ba.nm))
            mixture.addParticle(sphere, float(rho))
        order = ba.RadialParacrystal(mixture, PEAK_DISTANCE * ba.nm, 1e9 * ba.nm)
        order.setProbabilityDistribution(ba.Profile1DGauss(PEAK_SPREAD * ba.nm))
        layer = ba.Layer(ba.RefractiveMaterial("film", grey, *FILM), THICKNESS * ba.nm)
        layer.suspend2D(order)
        sample = ba.Sample()
        for item in (ba.Layer(ba.Vacuum()), layer, ba.Layer(ba.RefractiveMaterial("substrate", grey, *SUBSTRATE))):
            sample.addLayer(item)
        detector = ba.SphericalDetector(phi.size, phi[0] - step / 2, phi[-1] + step / 2, 1,
                                        math.radians(0.25) - 1e-7, math.radians(0.25) + 1e-7)
        simulation = ba.ScatteringSimulation(ba.Beam(1e8, WAVELENGTH_NM * ba.nm, ALPHA_I * ba.deg), sample, detector)
        simulation.options().setUseAvgMaterials(False)
        total += density[present].sum() * DEPTH_STEP * np.asarray(simulation.simulate().intensities(), float).ravel()
    return total


def model_slices(q):
    """P̂ + C (S − 1) of the two sizes spread through the film, and P̂ alone."""
    film = Film(*FILM, THICKNESS, "spread", 0.0)
    field = channels(K, ALPHA_I, 0.25, film, *SUBSTRATE)
    form, coherent = sphere_average(q, np.array([SIZES]), np.array([NUMBER_WEIGHTS]), film, field, True)
    return form[0] + coherent[0] * (paracrystal(q) - 1), form[0]


def model(placement, alpha_f_deg, q):
    film = Film(*FILM, THICKNESS, placement, DEPTH if placement == "depth" else 0.0)
    geometry = Geometry("film", WAVELENGTH_NM, ALPHA_I, float(alpha_f_deg), delta=SUBSTRATE[0], beta=SUBSTRATE[1],
                        film=film)
    return size_averages("sphere", q, radius=RADIUS, radius_spread=0.0, geometry=geometry)[0][0]


def deviation(reference, values):
    """The largest relative deviation where the curve is above 10⁻³ of its maximum, and the largest deviation in
    units of the maximum (at the form factor's zeros the relative one says nothing)."""
    scale = float(np.sum(reference * values) / np.sum(values * values))
    away = reference >= 1e-3 * reference.max()
    return {"relative": float(np.max(np.abs(scale * values[away] / reference[away] - 1.0))),
            "of_maximum": float(np.max(np.abs(scale * values - reference)) / reference.max())}


def main():
    cases, curves = {}, {}
    horizontal_phi = np.linspace(0.02, 1.4, 24)
    vertical_af = np.linspace(0.02, 0.80, 24)
    for placement in ("depth", "spread"):
        q = q_parallel(0.25, horizontal_phi)
        ba_h = bornagain(placement, [0.25], horizontal_phi)[0]
        ours_h = model(placement, 0.25, q)
        ba_v = bornagain(placement, vertical_af, [0.05, 0.06])[:, 0]
        q_v = np.array([q_parallel(a, 0.05) for a in vertical_af])
        ours_v = np.array([model(placement, a, np.array([qv]))[0] for a, qv in zip(vertical_af, q_v)])
        cases[placement] = {"horizontal": deviation(ba_h, ours_h), "vertical": deviation(ba_v, ours_v)}
        curves[placement] = {"horizontal": {"alpha_f_deg": 0.25, "q_nm": q.tolist(), "bornagain": ba_h.tolist()},
                             "vertical": {"alpha_f_deg": vertical_af.tolist(), "q_nm": q_v.tolist(),
                                          "bornagain": ba_v.tolist()}}
    q = q_parallel(0.25, horizontal_phi)
    ba_s = bornagain_slices(horizontal_phi)
    ours_s, without = model_slices(q)
    cases["slices"] = {"horizontal": deviation(ba_s, ours_s), "without_structure_factor": deviation(ba_s, without)}
    setup = {"wavelength_nm": WAVELENGTH_NM, "alpha_i_deg": ALPHA_I, "film": FILM, "substrate": SUBSTRATE,
             "thickness_nm": THICKNESS, "radius_nm": RADIUS, "depth_nm": DEPTH,
             "slices": {"radii_nm": SIZES, "number_weights": NUMBER_WEIGHTS, "peak_distance_nm": PEAK_DISTANCE,
                        "peak_spread_nm": PEAK_SPREAD, "depth_step_nm": DEPTH_STEP}}
    (HERE / "film_particles_bornagain.json").write_text(json.dumps({"setup": setup, "cases": cases}, indent=1) + "\n")
    (ROOT / "tests" / "data" / "film_particles_bornagain.json").write_text(
        json.dumps({"setup": setup, "curves": curves}) + "\n")
    print(json.dumps(cases, indent=1))


if __name__ == "__main__":
    main()

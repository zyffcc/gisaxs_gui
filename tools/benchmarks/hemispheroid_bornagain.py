"""Hemispheroids on a substrate in Fitting's four-term DWBA against BornAgain (Physics and Methods 9.4, 9.17, 9.18).

Islands of base radius R and height H = a R stand on Si (GIMaP's table at λ 0.1045 nm; BornAgain gets the same δ and
β), α_i 0.40°; BornAgain's ``SpheroidalSegment(R, H, 0, H)`` (the upper half of a spheroid, its base on the
substrate), ``deposit2D`` on the vacuum layer above it, average layer materials off, as ``joint_dwba_bornagain.py``.

* Horizontal cuts at the Yoneda row of Si and at α_f = 0.60°: Fitting's model with the substrate known
  (``fit_model.evaluate``, level *Four-term DWBA*) for (R, a) = (6, 1.0), (8, 0.5), (5, 1.6) nm of one size; sizes by
  number (R 6 nm, σ_R/R = 0.10, a 0.6: the radii and number weights of a quadrature, given to both, each radius
  weighted by R⁶ in Fitting); and one size with a radial paracrystal (D = 18 nm, σ_nn = 3.6 nm).
* Vertical cut at φ_f = asin(0.3 nm⁻¹ / k), α_f from 0.02° to 1.2°: ``hemispheroid.vertical_averages`` at each
  pixel's own q_∥ = √(q_x² + q_y²), for the same particles.

Compared after one scale: the largest and the median relative deviation, and where the largest lies.
usage: python tools/benchmarks/hemispheroid_bornagain.py   (writes hemispheroid_bornagain.json next to itself)
       python tools/benchmarks/hemispheroid_bornagain.py --reference   (writes BornAgain's curves of three cases,
       every 5th point, to tests/data/hemispheroid_bornagain_reference.json for ``tests/test_hemispheroid.py``)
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

from src.gimap.features.fitting.domain import fit_model as fm  # noqa: E402
from src.gimap.features.fitting.domain import hemispheroid  # noqa: E402
from src.gimap.features.fitting.domain.cut_model import sizes  # noqa: E402
from src.gimap.features.fitting.domain.substrates import Substrate  # noqa: E402
from src.gimap.features.fitting.domain.vertical_cut import VerticalCut  # noqa: E402

WAVELENGTH, ALPHA_I = 0.1045, 0.40
SUBSTRATE = Substrate("Si")
DELTA, BETA = SUBSTRATE.optical(WAVELENGTH)
ALPHA_C = SUBSTRATE.critical_angle_deg(WAVELENGTH)
ABOVE = 0.60
K = 2 * math.pi / WAVELENGTH
Q_Y = 0.3
N_PHI, N_ALPHA = 500, 300
ALPHA_RANGE = (0.02, 1.2)
STRUCTURE = (18.0, 3.6)


def sample_of(particles, structure=None):
    """``particles``: (radius, aspect, number weight) of each island."""
    import bornagain as ba

    vacuum, substrate = ba.Vacuum(), ba.RefractiveMaterial("Si", (0.5, 0.5, 0.5), DELTA, BETA)
    gold = ba.RefractiveMaterial("Au", (0.9, 0.8, 0.2), 4.9e-5, 4.9e-6)

    def island(radius, aspect):
        height = aspect * radius
        return ba.Particle(gold, ba.SpheroidalSegment(radius * ba.nm, height * ba.nm, 0.0, height * ba.nm))

    if len(particles) == 1:
        content = island(*particles[0][:2])
    else:
        content = ba.Mixture()
        for radius, aspect, abundance in particles:
            content.addParticle(island(radius, aspect), float(abundance))
    if structure is None:
        layout = ba.Dilute2D(0.001, content)
    else:
        distance, sigma_nn = structure
        layout = ba.RadialParacrystal(content, distance * ba.nm, 0.0)
        layout.setProbabilityDistribution(ba.Profile1DGauss(sigma_nn * ba.nm))
    top = ba.Layer(vacuum)
    top.deposit2D(layout)
    sample = ba.Sample()
    sample.addLayer(top)
    sample.addLayer(ba.Layer(substrate))
    return sample


def run(sample, detector):
    import bornagain as ba

    beam = ba.Beam(1.0, WAVELENGTH * ba.nm, ALPHA_I * ba.deg)
    simulation = ba.ScatteringSimulation(beam, sample, detector)
    simulation.options().setUseAvgMaterials(False)
    result = simulation.simulate()
    return np.asarray(result.npArray() if hasattr(result, "npArray") else result.intensities(), float)


def horizontal(particles, exit_deg, structure=None):
    """BornAgain's row at the exit angle ``exit_deg``: (q_∥, I)."""
    import bornagain as ba

    af = math.radians(exit_deg)
    phi_max = math.asin(2.6 / (K * math.cos(af)))
    detector = ba.SphericalDetector(N_PHI, 1e-6, phi_max, 1, af - 1e-7, af + 1e-7)
    image = run(sample_of(particles, structure), detector).reshape(-1)
    phi = 1e-6 + (np.arange(N_PHI) + 0.5) * (phi_max - 1e-6) / N_PHI
    q_y = K * math.cos(af) * np.sin(phi)
    q_x = K * (math.cos(af) * np.cos(phi) - math.cos(math.radians(ALPHA_I)))
    return np.hypot(q_x, q_y), image


def vertical(particles, structure=None):
    """BornAgain's column at φ_f = asin(Q_Y/k): (α_f in degrees, q_∥ of each pixel, I)."""
    import bornagain as ba

    phi = math.asin(Q_Y / K)
    lo, hi = (math.radians(a) for a in ALPHA_RANGE)
    detector = ba.SphericalDetector(1, phi - 1e-7, phi + 1e-7, N_ALPHA, lo, hi)
    image = run(sample_of(particles, structure), detector).reshape(-1)
    alpha = lo + (np.arange(N_ALPHA) + 0.5) * (hi - lo) / N_ALPHA
    q_y = K * np.cos(alpha) * math.sin(phi)
    q_x = K * (np.cos(alpha) * math.cos(phi) - math.cos(math.radians(ALPHA_I)))
    return np.degrees(alpha), np.hypot(q_x, q_y), image


def compare(name, x, reference, ours, low=None, high=None):
    keep = reference > 0
    if low is not None:
        keep &= (x >= low) & (x <= high)
    ratio = ours[keep] / reference[keep]
    ratio = ratio / np.exp(np.median(np.log(ratio)))
    deviation = np.abs(ratio - 1.0)
    row = dict(name=name, max_rel=float(deviation.max()), median_rel=float(np.median(deviation)),
               x_at_max=float(x[keep][np.argmax(deviation)]), points=int(keep.sum()))
    print(f"{name:66s} max {row['max_rel']:.2e}  median {row['median_rel']:.2e}  at {row['x_at_max']:.4g}", flush=True)
    return row


def fitting_model(radius, aspect, exit_deg, spread=0.0, structure=None):
    """Fitting's model of the horizontal cut, the substrate known (Si of the table)."""
    component = fm.new_component("hemispheroid", radius=radius, structure=structure is not None,
                                 distance=None if structure is None else structure[0], law="number_gauss")
    model = fm.FitModel((component,), substrate=SUBSTRATE)
    values = {(0, "sigma_R"): spread, (0, "aspect"): aspect, ("globals", "alpha_i"): ALPHA_I,
              ("globals", "alpha_f"): exit_deg, ("globals", "wavelength"): WAVELENGTH}
    if structure is not None:
        values[(0, "sigma_nn")] = structure[1] / structure[0]
    return model.with_values(values)


def horizontal_model(q, exit_deg, terms):
    """Σ over ``terms`` of (number weight, radius, aspect) of Fitting's one-size curves, each weighted by R⁶."""
    return sum(weight * radius**6 * fm.evaluate(fitting_model(radius, aspect, exit_deg), q)
               for weight, radius, aspect in terms)


def vertical_model(alpha_deg, q_par, terms):
    """The vertical cut at each point's q_∥: Σ over ``terms`` of (number weight, radius, aspect) one-size averages."""
    alpha_deg = np.asarray(alpha_deg, float)
    sin_i = math.sin(math.radians(ALPHA_I))
    qz = K * (sin_i + np.sin(np.radians(alpha_deg)))
    out = np.zeros(alpha_deg.size)
    for point in range(alpha_deg.size):
        cut = VerticalCut(float(q_par[point]), WAVELENGTH, ALPHA_I, DELTA, BETA)
        paths = cut.paths(qz[point:point + 1])
        for weight, radius, aspect in terms:
            form, _c = hemispheroid.vertical_averages(cut.q_parallel, *paths, "number_gauss", radius, 0.0, aspect,
                                                      False)
            out[point] += weight * radius**6 * form[0]
    return out


def main():
    rows = []
    singles = ((6.0, 1.0), (8.0, 0.5), (5.0, 1.6))
    radii, weights = sizes.nodes("number_gauss", 6.0, 0.10, power=6, panels=3)
    spread = [(r, 0.6, w) for r, w in zip(radii[0], weights[0])]
    for exit_deg, where in ((ALPHA_C, "Yoneda"), (ABOVE, f"α_f {ABOVE}°")):
        for radius, aspect in singles:
            q, curve = horizontal([(radius, aspect, 1.0)], exit_deg)
            rows.append(compare(f"horizontal at {where}: R {radius} a {aspect}", q, curve,
                                fm.evaluate(fitting_model(radius, aspect, exit_deg), q), 0.05, 2.5))
        q, curve = horizontal(spread, exit_deg)
        rows.append(compare(f"horizontal at {where}: R 6 σ_R/R 0.10 a 0.6 ({radii.shape[1]} radii)", q, curve,
                            horizontal_model(q, exit_deg, [(w, r, a) for r, a, w in spread]), 0.05, 2.5))
    q, curve = horizontal([(6.0, 0.6, 1.0)], ALPHA_C, structure=STRUCTURE)
    rows.append(compare("horizontal at Yoneda: R 6 a 0.6, radial paracrystal", q, curve,
                        fm.evaluate(fitting_model(6.0, 0.6, ALPHA_C, structure=STRUCTURE), q), 0.05, 2.5))
    for radius, aspect in singles:
        alpha, q_par, curve = vertical([(radius, aspect, 1.0)])
        rows.append(compare(f"vertical: R {radius} a {aspect}", alpha, curve,
                            vertical_model(alpha, q_par, [(1.0, radius, aspect)])))
    alpha, q_par, curve = vertical(spread)
    rows.append(compare(f"vertical: R 6 σ_R/R 0.10 a 0.6 ({radii.shape[1]} radii)", alpha, curve,
                        vertical_model(alpha, q_par, [(w, r, a) for r, a, w in spread])))
    out = dict(wavelength_nm=WAVELENGTH, alpha_i_deg=ALPHA_I, substrate="Si (GIMaP's table)", delta=DELTA, beta=BETA,
               horizontal_alpha_f_deg=[ALPHA_C, ABOVE], vertical_q_y=Q_Y, vertical_alpha_f_deg=list(ALPHA_RANGE),
               average_materials=False, checks=rows)
    (HERE / "hemispheroid_bornagain.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def write_reference():
    cases = []
    for radius, aspect, exit_deg in ((8.0, 0.5, ALPHA_C), (5.0, 1.6, ABOVE)):
        q, curve = horizontal([(radius, aspect, 1.0)], exit_deg)
        keep = slice(4, None, 5)
        cases.append(dict(cut="horizontal", radius=radius, aspect=aspect, alpha_f_deg=exit_deg,
                          q=q[keep].round(8).tolist(), intensity=curve[keep].tolist()))
    alpha, q_par, curve = vertical([(6.0, 1.0, 1.0)])
    keep = slice(2, None, 5)
    cases.append(dict(cut="vertical", radius=6.0, aspect=1.0, alpha_f_deg=alpha[keep].round(8).tolist(),
                      q_parallel=q_par[keep].round(10).tolist(), intensity=curve[keep].tolist()))
    import bornagain as ba

    out = dict(source="BornAgain " + str(ba.version_str() if callable(ba.version_str) else ba.version_str),
               wavelength_nm=WAVELENGTH, alpha_i_deg=ALPHA_I, delta=DELTA, beta=BETA, cases=cases)
    target = ROOT / "tests" / "data" / "hemispheroid_bornagain_reference.json"
    target.write_text(json.dumps(out, indent=0, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    write_reference() if "--reference" in sys.argv else main()

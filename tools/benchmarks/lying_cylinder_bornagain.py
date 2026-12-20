"""Lying cylinders on a substrate in Fitting's four-term DWBA against BornAgain (Physics and Methods 9.14, 9.18).

Cylinders of radius R and length L lie on Si (GIMaP's table at λ 0.1045 nm; BornAgain gets the same δ and β),
α_i 0.40°; BornAgain's ``Cylinder(R, L)`` turned by ``RotationY(90°)`` and centred in a ``Compound`` (the same
intensities as its ``HorizontalCylinder(R, L)`` to 1e-14, dilute or under a paracrystal; BornAgain 24.1 refuses to
build ``HorizontalCylinder`` for some radii, e.g. 2.3–2.6 nm), rotated about z to ``copies(L)`` azimuths equally
spaced over 180° (``Mixture``, equal abundances: the average over the azimuth), ``Dilute2D`` on the vacuum layer
above the substrate, average layer materials off, as ``hemispheroid_bornagain.py``. Turned alone, the cylinder would
pivot about one end: a dilute layer does not see that, a paracrystal does.

* Horizontal cuts at the Yoneda row of Si and at α_f = 0.60°: Fitting's model with the substrate known
  (``fit_model.evaluate``, level *Four-term DWBA*) for (R, L) = (4, 25), (5, 80), (3, 200) nm of one size; radii by
  number (R 4 nm, σ_R/R = 0.10, L 25 nm: the radii and number weights of a quadrature, given to both, each radius
  weighted by R⁴ in Fitting); lengths by number (R 4 nm, L 40 nm, σL/L = 0.2: BornAgain gets the lengths of a
  Gauss–Legendre rule over L ± 5σ with Gaussian weights, Fitting its closed form); and one size with a radial
  paracrystal (D = 30 nm, σ_nn = 6 nm) in the decoupling approximation (BornAgain's for a mixture).
* Vertical cut at φ_f = asin(0.3 nm⁻¹ / k), α_f from 0.02° to 1.2°: ``lying_cylinder.vertical_averages`` at each
  pixel's own q_∥ = √(q_x² + q_y²), for (4, 25) and (4, 40, σL/L = 0.2).

Compared after one scale: the largest and the median relative deviation, and where the largest lies.
usage: python tools/benchmarks/lying_cylinder_bornagain.py   (writes lying_cylinder_bornagain.json next to itself)
       python tools/benchmarks/lying_cylinder_bornagain.py --reference   (writes BornAgain's curves of three cases,
       every 5th point, to tests/data/lying_cylinder_bornagain_reference.json for ``tests/test_lying_cylinder.py``)
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.gimap.features.fitting.domain import fit_model as fm  # noqa: E402
from src.gimap.features.fitting.domain import lying_cylinder  # noqa: E402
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
Q_TOP = 2.6
N_PHI, N_ALPHA = 400, 300
ALPHA_RANGE = (0.02, 1.2)
STRUCTURE = (30.0, 6.0)
LENGTHS = 96


def copies(length: float) -> int:
    """Azimuths of BornAgain's average: at least 8 per main lobe of the sinc at the largest q (width 2π/(q L))."""
    return max(720, math.ceil(8.0 * Q_TOP * length))


def sample_of(particles, structure=None):
    """``particles``: (radius, length, number weight) of each cylinder."""
    import bornagain as ba

    vacuum, substrate = ba.Vacuum(), ba.RefractiveMaterial("Si", (0.5, 0.5, 0.5), DELTA, BETA)
    gold = ba.RefractiveMaterial("Au", (0.9, 0.8, 0.2), 4.9e-5, 4.9e-6)
    content = ba.Mixture()
    for radius, length, abundance in particles:
        count = copies(length)
        for k in range(count):
            turned = ba.Particle(gold, ba.Cylinder(radius * ba.nm, length * ba.nm))
            turned.rotate(ba.RotationY(math.pi / 2))
            rod = ba.Compound()
            rod.addComponent(turned, ba.R3(-0.5 * length * ba.nm, 0, 0))
            rod.rotate(ba.RotationZ((k + 0.5) * math.pi / count))
            content.addParticle(rod, float(abundance) / count)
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
    phi_max = math.asin(Q_TOP / (K * math.cos(af)))
    detector = ba.SphericalDetector(N_PHI, 1e-6, phi_max, 1, af - 1e-7, af + 1e-7)
    image = run(sample_of(particles, structure), detector).reshape(-1)
    phi = 1e-6 + (np.arange(N_PHI) + 0.5) * (phi_max - 1e-6) / N_PHI
    q_y = K * math.cos(af) * np.sin(phi)
    q_x = K * (math.cos(af) * np.cos(phi) - math.cos(math.radians(ALPHA_I)))
    return np.hypot(q_x, q_y), image


def vertical(particles):
    """BornAgain's column at φ_f = asin(Q_Y/k): (α_f in degrees, q_∥ of each pixel, I)."""
    import bornagain as ba

    phi = math.asin(Q_Y / K)
    lo, hi = (math.radians(a) for a in ALPHA_RANGE)
    detector = ba.SphericalDetector(1, phi - 1e-7, phi + 1e-7, N_ALPHA, lo, hi)
    image = run(sample_of(particles), detector).reshape(-1)
    alpha = lo + (np.arange(N_ALPHA) + 0.5) * (hi - lo) / N_ALPHA
    q_y = K * np.cos(alpha) * math.sin(phi)
    q_x = K * (np.cos(alpha) * math.cos(phi) - math.cos(math.radians(ALPHA_I)))
    return np.degrees(alpha), np.hypot(q_x, q_y), image


def length_rule(length: float, rel: float) -> list:
    """(length, number weight) of a Gauss–Legendre rule over L ± 5σ, Gaussian weights summing to 1."""
    x, w = np.polynomial.legendre.leggauss(LENGTHS)
    s = rel * length
    values = length + 5.0 * s * x
    weights = w * np.exp(-0.5 * ((values - length) / s) ** 2)
    keep = values > 0
    weights = weights[keep] / weights[keep].sum()
    return list(zip(values[keep], weights))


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


def fitting_model(radius, length, exit_deg, spread=0.0, length_spread=0.0, structure=None):
    """Fitting's model of the horizontal cut, the substrate known (Si of the table)."""
    component = fm.new_component("lying_cylinder", radius=radius, structure=structure is not None,
                                 distance=None if structure is None else structure[0], law="number_gauss")
    if structure is not None:
        component = replace(component, coupling="da")
    model = fm.FitModel((component,), substrate=SUBSTRATE)
    values = {(0, "sigma_R"): spread, (0, "L"): length, (0, "sigma_L"): length_spread,
              ("globals", "alpha_i"): ALPHA_I, ("globals", "alpha_f"): exit_deg, ("globals", "wavelength"): WAVELENGTH}
    if structure is not None:
        values[(0, "sigma_nn")] = structure[1] / structure[0]
    return model.with_values(values)


def horizontal_model(q, exit_deg, terms):
    """Σ over ``terms`` of (number weight, radius, length) of Fitting's one-size curves, each weighted by R⁴."""
    return sum(weight * radius**4 * fm.evaluate(fitting_model(radius, length, exit_deg), q)
               for weight, radius, length in terms)


def vertical_model(alpha_deg, q_par, radius, length, length_spread=0.0):
    """The vertical cut at each point's q_∥ (one radius)."""
    alpha_deg = np.asarray(alpha_deg, float)
    sin_i = math.sin(math.radians(ALPHA_I))
    qz = K * (sin_i + np.sin(np.radians(alpha_deg)))
    out = np.zeros(alpha_deg.size)
    for point in range(alpha_deg.size):
        cut = VerticalCut(float(q_par[point]), WAVELENGTH, ALPHA_I, DELTA, BETA)
        paths = cut.paths(qz[point:point + 1])
        form, _c = lying_cylinder.vertical_averages(cut.q_parallel, *paths, "number_gauss", radius, 0.0, length,
                                                    length_spread, False)
        out[point] = form[0]
    return out


def main():
    rows = []
    singles = ((4.0, 25.0), (5.0, 80.0), (3.0, 200.0))
    radii, weights = sizes.nodes("number_gauss", 4.0, 0.10, power=4, panels=3)
    spread = [(r, 25.0, w) for r, w in zip(radii[0], weights[0])]
    lengths = [(4.0, value, w) for value, w in length_rule(40.0, 0.2)]
    for exit_deg, where in ((ALPHA_C, "Yoneda"), (ABOVE, f"α_f {ABOVE}°")):
        for radius, length in singles:
            q, curve = horizontal([(radius, length, 1.0)], exit_deg)
            rows.append(compare(f"horizontal at {where}: R {radius} L {length}", q, curve,
                                fm.evaluate(fitting_model(radius, length, exit_deg), q), 0.05, 2.5))
        q, curve = horizontal(spread, exit_deg)
        rows.append(compare(f"horizontal at {where}: R 4 σ_R/R 0.10 L 25 ({radii.shape[1]} radii)", q, curve,
                            horizontal_model(q, exit_deg, [(w, r, length) for r, length, w in spread]), 0.05, 2.5))
        q, curve = horizontal(lengths, exit_deg)
        rows.append(compare(f"horizontal at {where}: R 4 L 40 σL/L 0.2 ({len(lengths)} lengths)", q, curve,
                            fm.evaluate(fitting_model(4.0, 40.0, exit_deg, length_spread=0.2), q), 0.05, 2.5))
    q, curve = horizontal([(4.0, 25.0, 1.0)], ALPHA_C, structure=STRUCTURE)
    rows.append(compare("horizontal at Yoneda: R 4 L 25, radial paracrystal (DA)", q, curve,
                        fm.evaluate(fitting_model(4.0, 25.0, ALPHA_C, structure=STRUCTURE), q), 0.05, 2.5))
    alpha, q_par, curve = vertical([(4.0, 25.0, 1.0)])
    rows.append(compare("vertical: R 4 L 25", alpha, curve, vertical_model(alpha, q_par, 4.0, 25.0)))
    alpha, q_par, curve = vertical(lengths)
    rows.append(compare(f"vertical: R 4 L 40 σL/L 0.2 ({len(lengths)} lengths)", alpha, curve,
                        vertical_model(alpha, q_par, 4.0, 40.0, 0.2)))
    out = dict(wavelength_nm=WAVELENGTH, alpha_i_deg=ALPHA_I, substrate="Si (GIMaP's table)", delta=DELTA, beta=BETA,
               horizontal_alpha_f_deg=[ALPHA_C, ABOVE], vertical_q_y=Q_Y, vertical_alpha_f_deg=list(ALPHA_RANGE),
               average_materials=False, checks=rows)
    (HERE / "lying_cylinder_bornagain.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                        encoding="utf-8")


def _digits(values) -> list:
    """Ten significant digits: far below the test's tolerances, and a stable file."""
    return [float(f"{value:.10g}") for value in values]


def write_reference():
    cases = []
    for radius, length, length_spread, exit_deg in ((4.0, 25.0, 0.0, ALPHA_C), (4.0, 40.0, 0.2, ABOVE)):
        rods = [(radius, length, 1.0)] if not length_spread else [
            (radius, value, w) for value, w in length_rule(length, length_spread)]
        q, curve = horizontal(rods, exit_deg)
        keep = slice(4, None, 5)
        cases.append(dict(cut="horizontal", radius=radius, length=length, length_spread=length_spread,
                          alpha_f_deg=exit_deg, q=q[keep].round(8).tolist(), intensity=_digits(curve[keep])))
    alpha, q_par, curve = vertical([(4.0, 25.0, 1.0)])
    keep = slice(2, None, 5)
    cases.append(dict(cut="vertical", radius=4.0, length=25.0, length_spread=0.0,
                      alpha_f_deg=alpha[keep].round(8).tolist(), q_parallel=q_par[keep].round(10).tolist(),
                      intensity=_digits(curve[keep])))
    import bornagain as ba

    out = dict(source="BornAgain " + str(ba.version_str() if callable(ba.version_str) else ba.version_str),
               wavelength_nm=WAVELENGTH, alpha_i_deg=ALPHA_I, delta=DELTA, beta=BETA, cases=cases)
    target = ROOT / "tests" / "data" / "lying_cylinder_bornagain_reference.json"
    target.write_text(json.dumps(out, indent=0, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    write_reference() if "--reference" in sys.argv else main()

"""The layered sample of 2D Prediction (Physics and Methods 13.6): it is the spray model for the spray model's sample,
its spheroids are their volume integral, its smear keeps the counts, and a fit recovers a simulated sample."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.prediction.domain.spray.fields import SIO2_NM, WATER_NM
from src.gimap.features.prediction.domain.spray.grid import default_grid
from src.gimap.features.prediction.domain.spray.layered import Film, LayeredPattern, Sample, smearing
from src.gimap.features.prediction.domain.spray.layered_fit import Cells, expected, fit
from src.gimap.features.prediction.domain.spray.optics import Index, optics
from src.gimap.features.prediction.domain.spray.pattern import Pattern, size_nodes

SPRAY = {"h_small": 0.3, "R_small": 8.0, "s_small": 0.2, "h_large": 0.0, "R_large": 20.0, "s_large": 0.2,
         "spacing": 1.6, "omega": 0.3, "cluster_share": 0.0, "fractal_df": 2.0, "fractal_xi": 100.0,
         "water_film": 0.1, "surface": 1.0, "depth": 10.0, "cnf_solid": 0.7, "cnf_thickness": 200.0, "pore_water": 0.1}
"""Dry gold on silicon, one population: so dry that the spray model leaves the wet position out."""
STACK = (Film("upper", Index(2.1e-6, 1.3e-8), 18.0), Film("lower", Index(5.2e-6, 2.0e-8), 22.0))
SUBSTRATE, SILVER = Index(5.78e-6, 1.02e-7), Index(2.25e-5, 1.6e-6)


def test_the_layered_pattern_is_the_spray_pattern_for_the_spray_models_sample() -> None:
    grid, table = default_grid(), optics(10.0)
    x, w = size_nodes()
    number = SPRAY["h_small"] / float(w @ (4.0 / 3.0 * math.pi * (SPRAY["R_small"] * np.exp(SPRAY["s_small"] * x)) ** 3))
    sample = Sample((Film("water", table["water"], WATER_NM), Film("oxide", table["SiO2"], SIO2_NM)), table["Si"],
                    table["Au"], host=0, shape="sphere")
    for alpha in (0.1, 0.25, 0.4):
        spray = Pattern(table, "si", alpha, grid.rows, grid.side, np.float64)
        layered = LayeredPattern(sample, table.k0, alpha, np.degrees(spray.points.alpha_f), spray.points.q_par)
        ours = layered.scattering({"R": 8.0, "s": 0.2, "D": 1.6 * 2 * 8.0, "omega": 0.3})
        np.testing.assert_allclose(ours * number, spray.deposit(SPRAY), rtol=1e-9)


def test_a_spheroid_scatters_as_its_volume_integral() -> None:
    """Without any contrast in the stack the amplitude is the form factor: against ∫ cos(q·r) d³r over the
    spheroid, in slices z = c sin θ of discs of radius R cos θ (smooth integrands, Gauss–Legendre)."""
    nothing = Index(0.0, 0.0)
    sample = Sample((), nothing, Index(1.0, 0.0), host=0, shape="spheroid")
    k0, alpha_i = 2.0 * math.pi / 0.1, 0.5
    alpha_f = np.array([0.3, 0.9])
    q_par = np.array([[0.4, 1.1], [0.9, 0.2]])
    radius, aspect = 3.0, 0.6
    half = radius * aspect
    _radii, amplitude = LayeredPattern(sample, k0, alpha_i, alpha_f, q_par).amplitudes({"R": radius, "aspect": aspect})
    theta, w_theta = np.polynomial.legendre.leggauss(80)
    theta, w_theta = theta * math.pi / 2, w_theta * math.pi / 2
    u, w_u = np.polynomial.legendre.leggauss(40)
    phi = np.linspace(0.0, 2.0 * math.pi, 128, endpoint=False)
    disc_radius = radius * np.cos(theta)
    r, w_r = disc_radius[:, None] * (u + 1.0) / 2.0, disc_radius[:, None] / 2.0 * w_u
    for row, exit_angle in enumerate(alpha_f):
        q_z = k0 * (math.sin(math.radians(alpha_i)) + math.sin(math.radians(exit_angle)))
        for column in range(2):
            ring = np.cos(q_par[row, column] * r[..., None] * np.cos(phi)).sum(-1) * (2.0 * math.pi / len(phi))
            disc = (r * w_r * ring).sum(-1)
            integral = (w_theta * half * np.cos(theta) * np.cos(q_z * half * np.sin(theta)) * disc).sum()
            assert abs(amplitude[row, 0, column]) == pytest.approx(abs(integral), rel=1e-8)


def test_the_smear_keeps_the_counts_and_a_spheroid_of_aspect_one_is_the_sphere() -> None:
    angles = np.linspace(0.05, 1.5, 90)
    matrix = smearing(angles, 0.01, 0.05, 0.4)
    np.testing.assert_allclose(matrix.sum(1), 1.0, rtol=1e-12)
    assert np.array_equal(smearing(angles, 0.0), np.eye(90))
    q = np.tile(np.geomspace(0.05, 1.5, 30), (90, 1))
    values = {"R": 3.0, "s": 0.4, "aspect": 1.0, "D": 40.0, "omega": 0.25, "lift": 1.0}
    spheroid = LayeredPattern(Sample(STACK, SUBSTRATE, SILVER, host=1), 75.0, 0.4, angles, q).scattering(values)
    sphere = LayeredPattern(Sample(STACK, SUBSTRATE, SILVER, host=1, shape="sphere"), 75.0, 0.4, angles, q)
    np.testing.assert_allclose(spheroid, sphere.scattering(values), rtol=1e-12)
    assert np.all(np.isfinite(spheroid)) and spheroid.min() > 0.0


def test_a_sample_says_where_particles_cannot_be() -> None:
    for host, resting in ((3, "bottom"), (-1, "bottom"), (0, "top")):
        with pytest.raises(ValueError):
            Sample(STACK, SUBSTRATE, SILVER, host=host, resting=resting)
    Sample(STACK, SUBSTRATE, SILVER, host=3, resting="top")  # buried in the substrate, below its surface


def test_a_fit_recovers_a_simulated_sample_within_its_intervals() -> None:
    angles = np.linspace(0.05, 1.2, 70)
    q = np.tile(np.geomspace(0.08, 1.0, 24), (70, 1))
    pattern = LayeredPattern(Sample(STACK, SUBSTRATE, SILVER, host=1), 2.0 * math.pi / 0.134, 0.46, angles, q)
    truth = {"R": 3.0, "s": 0.3, "aspect": 0.7, "D": 50.0, "omega": 0.25, "smear": 0.01}
    rows, columns = (index.ravel() for index in np.indices(q.shape))
    pixels = np.full(rows.shape, 50.0)
    shape = pattern.smeared(truth)[rows, columns]
    mean = pixels * (2000.0 * shape / shape.max() + 2.0)
    counts = np.random.default_rng(4).poisson(mean).astype(float)
    data = Cells(counts, pixels, rows, columns)
    start = {name: value * 1.2 for name, value in truth.items()}
    result = fit(pattern, data, {}, list(truth), [start])
    assert result.misfit < 1.2  # below 1: the 5 % model error in the variance outweighs the counting noise here
    for estimate in result.estimates:
        width = 0.5 * (estimate.high - estimate.low)
        assert abs(estimate.value - truth[estimate.name]) < 4.0 * width, estimate
        assert width < 0.2 * truth[estimate.name], estimate
    model, _scale, background = expected(pattern, data, result.values)
    assert background == pytest.approx(2.0, rel=0.2) and np.all(model > 0)

"""Refine's start for a height that Model does not give (Fit Several Curves Together, Physics and Methods 9.18).

The fringes of a vertical cut give the joint residual a local minimum every few nanometres of height, and a local
fit ends in the nearest: upright cylinders 14 nm tall, started from 10 nm, end some nanometres off with a poor vertical
fit. Refine scans starting heights and refines from the lowest minima of the scan.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.gimap.features.fitting.application import joint_fit as joint
from src.gimap.features.fitting.application.single_fit import FitModel, evaluate, new_component
from src.gimap.features.fitting.domain.joint_fit import fit_curves
from src.gimap.features.fitting.domain.substrates import Substrate

WAVELENGTH, ALPHA_I, Q_PARALLEL = 0.1, 0.4, 0.11
SILICON = Substrate("Si")


def _cylinders(radius: float, height=None, spread: float = 0.1) -> FitModel:
    component = new_component("vertical_cylinder", radius=radius)
    model = FitModel((component,)).with_values({(0, "sigma_R"): spread, ("globals", "background"): 0.0})
    model = model.with_parameter(("globals", "res_amplitude"), value=0.0, free=False)
    if height is not None:
        model = joint.with_heights(model).with_values({(0, "h"): height, (0, "sigma_h"): spread})
    return model


def _cuts(height: float, seed: int = 3) -> list[joint.CurveSpec]:
    """Both cuts of dilute upright cylinders (R = 6 nm) on Si, Poisson counts peaking near 10⁴."""
    critical = SILICON.critical_angle_deg(WAVELENGTH)
    q = np.linspace(0.05, 2.5, 240)
    angles = np.linspace(0.02, 1.2, 240)
    qz = 2 * np.pi / WAVELENGTH * (np.sin(np.radians(ALPHA_I)) + np.sin(np.radians(angles)))
    row = joint.CurveSpec("row", q, np.ones_like(q), alpha_i=ALPHA_I, alpha_f=critical, wavelength=WAVELENGTH)
    column = joint.CurveSpec("column", qz, np.ones_like(qz), kind="vertical", alpha_i=ALPHA_I,
                             wavelength=WAVELENGTH, q_parallel=Q_PARALLEL)
    truth = _cylinders(6.0, height)
    rng, specs = np.random.default_rng(seed), []
    for spec in (row, column):
        expected = evaluate(joint.curve_model(spec, truth, SILICON, True), spec.q)
        counts = rng.poisson(1e4 * expected / expected.max() + 5.0).astype(float)
        specs.append(joint.CurveSpec(spec.name, spec.q, counts, np.sqrt(np.maximum(counts, 1.0)), spec.kind,
                                     alpha_i=spec.alpha_i, alpha_f=spec.alpha_f, wavelength=spec.wavelength,
                                     q_parallel=spec.q_parallel))
    return specs


def test_a_height_model_does_not_give_is_found_beyond_the_nearest_fringe() -> None:
    specs, start = _cuts(14.0), _cylinders(5.0)  # as the page has it after a horizontal fit: no height
    assert "h" not in start.components[0].params
    shared = joint.default_shared(start)
    curves = joint.joint_curves(specs, start, SILICON, min_exit_angle_ac=joint.DEFAULT_MIN_EXIT_ANGLE_AC)
    heights = {(0, "h"), (0, "sigma_h")}
    nearest = fit_curves([c.__class__(c.name, c.data, c.model.with_values({(0, "h"): 10.0})) for c in curves],
                         frozenset(shared) | heights)
    assert abs(nearest.models[0].get((0, "h")).value - 14.0) > 2 and nearest.curve_chi2[1] > 10  # one start fails
    said = [template for template, _values in joint.needs_attention(nearest, specs)]
    assert said.count(joint.SEARCH_AGAIN) == 1 and said.index(joint.SEARCH_AGAIN) == said.index(joint.LAYER_WARNING) + 1
    searched = [template for template, _values in joint.needs_attention(replace(nearest, method="global"), specs)]
    assert joint.LAYER_WARNING in searched and joint.SEARCH_AGAIN not in searched  # a search needs no second search
    starts = joint.start_heights(curves, (0, "h"))
    assert 1 < len(starts) <= joint.START_HEIGHT_FITS and any(abs(h - 14.0) < 2 for h in starts)
    progress = []
    result = joint.run_joint_fit(specs, start, SILICON, shared, method="local",
                                 progress=lambda fraction, line: progress.append((fraction, line)))
    fitted = result.models[0].get((0, "h")).value
    assert abs(fitted - 14.0) < 0.1 and result.curve_chi2[1] < 1.5 and result.converged
    assert result.start_curves[0].model.get((0, "h")).value in starts  # the record keeps the start it came from
    assert progress[0] == (0.0, joint.CHOOSING_HEIGHT)
    assert all(0.0 <= fraction <= 1.0 for fraction, _line in progress)


def test_a_height_in_model_is_refined_from_where_it_is() -> None:
    """A height the user set (or Use in Model kept) is the start: no scan, one fit."""
    specs, start = _cuts(6.0), _cylinders(5.0, height=6.5)
    progress = []
    result = joint.run_joint_fit(specs, start, SILICON, joint.default_shared(start), method="local",
                                 progress=lambda fraction, line: progress.append(line))
    assert joint.CHOOSING_HEIGHT not in progress
    assert result.start_curves[0].model.get((0, "h")).value == 6.5
    assert abs(result.models[0].get((0, "h")).value - 6.0) < 0.1

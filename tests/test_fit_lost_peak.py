"""A model with S(q) whose distance starts far from the curve's interference peak can wash the peak out (σnn/D runs
to its upper bound) instead of moving to it. After such a poor fit the next step names the peak and one click starts
the distance from it (σnn/D from its default) and refines. Invented curves."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from src.gimap.features.fitting.application.fit_quality import POOR_FIT, caution, lost_peak, with_structure_from_peak
from src.gimap.features.fitting.domain import fit_model as fm
from tests.test_fit_quality_warning import _curve_of, _page, _wait

LATTICE = fm.FitModel((fm.new_component("vertical_cylinder", radius=10.0, distance=40.0, interference="hex2d"),))
LATTICE = LATTICE.with_values({(0, "sigma_R"): 0.08, (0, "sigma_nn"): 0.1})
"""Upright cylinders of R 10 nm on a hexagonal lattice of a = 40 nm: the first peak at 4π/(√3 a) = 0.181 nm⁻¹."""


def test_a_peak_lost_by_a_fit_with_sq_is_named_and_the_distance_restarts_from_it(tmp_path) -> None:
    from src.gimap.features.fitting.presentation.single.method_hint import START_FROM_PEAK

    p = _page()
    try:
        assert p.open_curve(_curve_of(LATTICE, tmp_path, "lattice_fit_input.dat"))
        # where a fit from a distance far from the peak ends on a curve the model does not follow exactly: the
        # distance at its upper bound and σnn/D at 1 (held here, so that the fit ends there)
        washed = LATTICE.with_values({(0, "D"): fm.INFO["D"].upper, (0, "sigma_nn"): 1.0, (0, "R"): 8.0})
        washed = washed.with_parameter((0, "D"), free=False).with_parameter((0, "sigma_nn"), free=False)
        p.set_model(washed)
        p.run_fit("local")
        _wait(p)
        assert caution(p.session.result) == POOR_FIT
        line, action = p.poor_fit_next(p.session.result)
        assert line.startswith("Next: the curve has a peak near q = 0.1") and action[0] == START_FROM_PEAK  # (0.181)
        action[1]()
        _wait(p)
        component = p.session.model.components[0]
        assert component.params["D"].free and component.params["sigma_nn"].free
        assert component.value("D") == pytest.approx(40.0, rel=0.02) and p.session.result.chi2_reduced < 1.5
        assert lost_peak(p.session.model, p._data()) is None
    finally:
        p.dispose()


def test_restarting_from_the_peak_takes_a_washed_out_disorder_back_to_its_default() -> None:
    washed = LATTICE.with_values({(0, "sigma_nn"): 1.0})
    restarted = with_structure_from_peak(washed, 0.181).components[0]
    assert restarted.value("D") == pytest.approx(4 * math.pi / (math.sqrt(3) * 0.181))
    assert restarted.value("sigma_nn") == pytest.approx(fm.INFO["sigma_nn"].value)
    kept = with_structure_from_peak(LATTICE, 0.181).components[0]
    assert kept.value("sigma_nn") == pytest.approx(0.1)  # a disorder that leaves a peak is kept
    assert lost_peak(replace(LATTICE, components=(replace(LATTICE.components[0], structure=False),)), None) is None

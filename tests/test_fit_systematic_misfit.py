"""A fit whose residuals stay on one side along stretches of the curve needs attention, whatever its χ²ᵣ: after Refine
and Search, and for the solution of Predict parameters in Model (Physics and Methods 9.8, equation 9.17a)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.fitting.application.fit_quality import (
    POOR_FIT, SYSTEMATIC_FIT, caution, solution_caution)
from src.gimap.features.fitting.application.fit_state import result_from_dict, result_to_dict
from src.gimap.features.fitting.application.single_fit import FitModel, new_component
from src.gimap.features.fitting.domain.fit_engine import FitResult, systematic_misfit


def _result(systematic: float, *, weighting: str = "sigma", chi2: float = 1.3) -> FitResult:
    return FitResult(model=FitModel(), method="local", weighting=weighting, points=300, free=4, chi2_reduced=chi2,
                     log_rmse=0.05, evaluations=40, seconds=0.1, converged=True, stopped=False, message="",
                     systematic=systematic)


def test_noise_averages_away_and_a_misfit_along_the_curve_does_not() -> None:
    rng = np.random.default_rng(3)
    q = np.linspace(0.05, 2.0, 600)
    noise = rng.normal(size=q.size)
    assert 0.2 < systematic_misfit(noise) < 0.45  # about 1/√11
    assert systematic_misfit(3.0 * noise) < 1.0  # σ three times too small: χ²ᵣ 9, a matter for the χ²ᵣ test
    bent = noise + 1.5 * np.sin(4.0 * q)  # the model 1.5 σ off, one way then the other
    assert systematic_misfit(bent) > 1.0
    shuffled = rng.permutation(q.size)  # the points in any order: averaged in order of |q|
    assert systematic_misfit(bent[shuffled], -q[shuffled]) == pytest.approx(systematic_misfit(bent))
    assert math.isnan(systematic_misfit(noise[:21]))  # fewer than two windows: not tested


def test_refine_says_it_with_sigma_from_the_file_only_and_keeps_it_in_the_record() -> None:
    assert caution(_result(0.5)) == "" and caution(_result(1.4)) == SYSTEMATIC_FIT
    assert caution(_result(1.4, chi2=12.0)) == POOR_FIT  # (χ²ᵣ above 10 says it first)
    assert caution(_result(1.4, weighting="relative")) == ""  # residuals not in σ: no scale to judge them by
    assert caution(_result(math.nan)) == ""
    kept = result_from_dict(result_to_dict(_result(1.4)))
    assert kept.systematic == pytest.approx(1.4) and caution(kept) == SYSTEMATIC_FIT


def _spheres(tmp_path):
    from src.gimap.features.fitting.domain.cut_model import model as cut

    q = np.linspace(0.02, 2.0, 300)
    population = cut.Population("sphere", 4.0, 0.15, distance=14.0, distance_spread=0.2)
    y = np.random.default_rng(0).poisson(1e4 * cut.unit_terms([population], cut.Settings(), q)[0] + 2.0).astype(float)
    path = tmp_path / "spheres.dat"
    np.savetxt(path, np.column_stack([q / 10, y, np.sqrt(np.maximum(y, 1))]))
    return path


def test_a_solution_of_predict_that_misses_the_curve_needs_attention(tmp_path) -> None:
    from src.gimap.features.fitting.presentation.single.session import Solution
    from tests.test_fit_page import _page

    page = _page()
    try:
        assert page.open_curve(_spheres(tmp_path)), page.status_label.text()
        far = FitModel((new_component("sphere", radius=2.0),))
        # (its χ²ᵣ as Predict would give it, below the poor-fit limit: the residuals alone say it)
        page._solutions_found([Solution(far, 2.0, "Predict parameters · sphere", probability=1.0, tried=1)])
        assert page.solution_caution() == SYSTEMATIC_FIT
        assert page.quality_label.text().startswith("Needs attention")
        assert page.warnings_label.text().startswith("⚠ " + SYSTEMATIC_FIT)
        assert page.step_rail.state("results") == "warn" and SYSTEMATIC_FIT in page.status_label.text()
        assert page.parameters_table.horizontalHeaderItem(2).text() == "± 68 %"  # half the interval of Predict
        assert "Which radius to report" in page.warnings_label.text()
        from src.gimap.features.fitting.presentation.single.export_context import model_state
        assert model_state(page.session) == "poor"  # an exported figure or report says it too
        page.set_model(far.with_parameter(("globals", "background"), value=5.0))  # an edit: no longer the solution
        assert page.solution_caution() == ""
    finally:
        page.dispose()
    assert solution_caution(far, None, 2.0) == ""

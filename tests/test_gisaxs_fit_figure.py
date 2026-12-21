"""The saved figure of a GISAXS fit of the automatic analysis: drawn as Fitting saves its own — the fitted points
with σ, the points not fitted in grey, the fit, the residuals under it, the state of the fit in the title — and a q
axis that starts near the fitted range, not inside the beam stop. Synthetic fit record."""

from __future__ import annotations

import numpy as np

from src.gimap.features.assistant.presentation.gisaxs_fit_figure import fit_figure, fit_state, write_fit_figure


def _fit(chi2=(1.2, 1.6)):
    q = np.linspace(-0.08, 0.08, 321)  # Å⁻¹, through the beam: |q| down to 0
    intensity = 1e4 / (1 + (np.abs(q) / 0.02) ** 4) + 5.0
    sigma = np.sqrt(intensity)
    fitted = np.linspace(0.1, 0.7, 120)  # nm⁻¹: 0.01–0.07 Å⁻¹
    curve = {"q_inv_nm": fitted.tolist(), "intensity": (1e4 / (1 + (fitted / 0.2) ** 4) + 5.0).tolist()}
    solutions = [{"model": "sphere", "chi2": chi2[0], "probability": 0.7, "converged": True},
                 {"model": "vertical_cylinder", "chi2": chi2[1], "probability": 0.3, "converged": True}]
    return {"curve": "horizontal cut at αf = 0.21°", "solutions": solutions, "chosen": 0, "curves": [curve, curve],
            "data": {"q_inv_angstrom": q.tolist(), "intensity": intensity.tolist(), "sigma": sigma.tolist()}}


def test_the_figure_has_the_residuals_the_state_and_a_q_axis_from_the_fitted_range() -> None:
    figure = fit_figure(_fit())
    top, below = figure.axes[:2]
    assert top.get_title() == "horizontal cut at αf = 0.21°\nMost probable of 2 models"
    assert below.get_ylabel() == "(I − fit)/σ" and below.get_xlabel() == "|qy| (Å⁻¹)"
    assert top.get_xscale() == "log" and top.get_xlim()[0] > 0.005  # not from 10⁻⁴ (the beam stop)
    labels = figure.legends[0].get_texts()
    assert labels[0].get_text() == "data (±σ)" and labels[2].get_text() == "not fitted"
    assert labels[1].get_text() == "most probable fit: sphere (probability 0.70, χ²ᵣ 1.2)"


def test_an_alternative_and_a_poor_fit_say_so_in_the_title() -> None:
    assert fit_state(_fit(), 1) == "Solution 2 of 2, not the most probable"
    assert fit_state(_fit(chi2=(30.0, 40.0)), 0) == "Poor fit · check residuals"


def test_it_is_written_as_png_and_svg(tmp_path) -> None:
    for name in ("fit.png", "fit.svg"):
        path = write_fit_figure(_fit(), 1, tmp_path / name)
        assert path.stat().st_size > 5000


def test_a_cut_without_sigma_shows_the_relative_residual() -> None:
    import warnings

    fit = _fit()
    fit["data"]["sigma"] = [0.0] * len(fit["data"]["sigma"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # no division by a σ of 0
        figure = fit_figure(fit)
    top, below = figure.axes[:2]
    assert below.get_ylabel() == "(I − fit)/fit" and len(below.collections[0].get_offsets()) > 50
    assert figure.legends[0].get_texts()[0].get_text() == "data"

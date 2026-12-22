"""The fit of one GISAXS cut (``create_curve_fit``) takes both angles of the cut when they are known, keeps the level
of a replayed record, and says how far it is while it runs."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from src.gimap.features.fitting.bootstrap import create_curve_fit, exit_path_qz

GRAZING = {"wavelength": .105, "alpha_i": .4, "alpha_f": .15}


def _cut():
    from src.gimap.features.fitting.domain.cut_model import population_terms

    q = np.linspace(.05, 2., 120)
    y = 1e5 * population_terms("sphere", q, radius=4.5, radius_spread=.15, distance=16., distance_spread=.19)[0] + 3.
    return q / 10., y, np.sqrt(y)  # q in Å⁻¹, as the analyses give it


def _cut_qz() -> float:
    k = 2 * math.pi / GRAZING["wavelength"]
    return k * (math.sin(math.radians(GRAZING["alpha_i"])) + math.sin(math.radians(GRAZING["alpha_f"])))


def test_both_angles_without_a_substrate_fit_the_exit_reflected_path_and_the_fit_says_how_far_it_is() -> None:
    heard = []
    q, y, sigma = _cut()
    rows = create_curve_fit()(q, y, sigma, components=(1,), cut_qz=_cut_qz(), grazing=GRAZING, report=heard.append)
    diagnostics = rows[0]["diagnostics"]
    assert diagnostics["substrate_level"] == 3
    assert diagnostics["cut_qz_minus"] == pytest.approx(exit_path_qz(GRAZING))
    assert rows[0]["reproduction"]["options"]["qz_minus"] == pytest.approx(exit_path_qz(GRAZING))
    kept = {key: rows[0]["global_params"][key] for key in GRAZING}  # the measured geometry, as Fitting shows it
    assert kept == pytest.approx(GRAZING)
    stages = [item["stage"] for item in heard if "stage" in item]
    assert stages[0] == "proposals" and "refinement" in stages and stages[-1] == "sampling"
    assert all(0 <= item["done"] <= item["total"] for item in heard if "stage" in item)
    best = [item for item in heard if "best" in item]
    assert best and best[-1]["best"] == "sphere (S)" and best[-1]["chi2"] > 0
    # The reported solution carries its Methods and Results paragraphs (``predict_methods``), the others none.
    methods = rows[0]["methods"]
    assert methods.startswith("The curve (")
    assert "proposed starting values for this model (given by the user)" in methods
    assert "substrate-reflected exit beam" in methods and "\n\nThe fit gave " in methods
    assert all("methods" not in row for row in rows[1:])


def test_the_methods_paragraph_counts_and_judges_the_points_the_fit_took() -> None:
    """Two points below the network's q window (q_max / 300) are not fitted: the Methods paragraph gives χ²ᵣ over the
    120 points fitted and judges the residuals there, as the row's verdict (what the Results card shows) does."""
    q, y, sigma = _cut()
    below = np.array([.0002, .0004])  # Å⁻¹, under the window; far above the model, as a beam tail would be
    q, y = np.concatenate([below, q]), np.concatenate([[1e9, 1e9], y])
    rows = create_curve_fit()(q, y, np.sqrt(y), components=(1,))
    assert rows[0]["points"]["below_window"] == 2 and rows[0]["points"]["fitted"] == 120
    methods = rows[0]["methods"]
    assert ", 120 points, " in methods.split("\n\n")[1]
    assert rows[0]["misfit"] in ("", "precise")
    assert "Poor fit" not in methods and "systematically" not in methods


def test_a_replayed_record_of_the_born_term_alone_is_fitted_so_again() -> None:
    q, y, sigma = _cut()
    plan = create_curve_fit()(q, y, sigma, components=(1,), cut_qz=_cut_qz())[0]["reproduction"]["options"]
    assert plan["qz_minus"] is None  # no grazing geometry: level 2
    rows = create_curve_fit(predict_settings=plan)(q, y, sigma, components=(1,), cut_qz=_cut_qz(), grazing=GRAZING)
    assert rows[0]["diagnostics"]["substrate_level"] == 2
    seeded = create_curve_fit(predict_settings={"seed": 1})  # settings that do not name the level: the angles decide
    assert seeded(q, y, sigma, components=(1,), cut_qz=_cut_qz(), grazing=GRAZING)[0]["diagnostics"]["substrate_level"] == 3


def test_the_exit_reflected_path_needs_both_angles() -> None:
    assert exit_path_qz(GRAZING) == pytest.approx(
        2 * math.pi / .105 * (math.sin(math.radians(.4)) - math.sin(math.radians(.15))))
    with pytest.raises(ValueError, match="both positive grazing angles"):
        exit_path_qz({**GRAZING, "alpha_f": 0.})


def test_a_solution_saved_with_angles_at_a_tenth_of_a_nanometre_keeps_the_measured_geometry_in_fitting() -> None:
    """Solutions of earlier versions hold angles at λ = 0.1 nm that give the cut's k_i ± k_f: shown in Fitting,
    Model keeps the measured αi, αf and λ of the curve (the same curve); other angles are the solution's."""
    from src.gimap.features.fitting.application.single_fit import cut_model_solution, model_from_solution

    q, y, sigma = _cut()
    row = create_curve_fit()(q, y, sigma, components=(1,), cut_qz=_cut_qz(), grazing=GRAZING)[0]
    plus, minus = _cut_qz(), exit_path_qz(GRAZING)
    k = 2 * math.pi / 0.1
    equivalent = {"wavelength": 0.1, "alpha_i": math.degrees(math.asin(0.5 * (plus + minus) / k)),
                  "alpha_f": math.degrees(math.asin(0.5 * (plus - minus) / k))}
    record = copy.deepcopy(row["model"])
    for key, value in equivalent.items():
        record["globals"][key]["value"] = value
    older = dict(row, model=record, global_params={**row["global_params"], **equivalent})
    base = cut_model_solution(row)  # Model of the curve, with its measured geometry
    model, _ = model_from_solution(older, base)
    assert {key: model.globals[key].value for key in GRAZING} == pytest.approx(GRAZING)
    elsewhere = base.with_parameter(("globals", "alpha_i"), value=0.6)  # another cut: the solution's angles
    model, _ = model_from_solution(older, elsewhere)
    assert model.globals["wavelength"].value == pytest.approx(0.1)

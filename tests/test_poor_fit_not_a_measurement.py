"""A fit that does not describe the curve (χ²ᵣ above 10) gives no measurement: the Results card says its values are
not measurements, and so do the paragraphs written for a paper (Predict parameters and Refine: the values without a
68 % interval or ± error, one sentence saying why) and the fit table saved from Analyze (a fit_quality column, and
not_determined naming the values the card calls not determined). Invented solutions and curves."""

from __future__ import annotations


from src.gimap.features.assistant.application.gisaxs_export import fit_solutions_csv
from src.gimap.features.fitting.application import fit_methods as fmt
from src.gimap.features.fitting.application import predict_methods as pm
from src.gimap.features.fitting.application.single_fit import FitModel, new_component
from tests.test_fit_methods_text import _data as _refine_data
from tests.test_fit_methods_text import _result
from tests.test_predict_methods_text import MODEL, _data, _solution


def test_the_paragraph_of_a_poor_predict_solution_gives_its_values_without_intervals() -> None:
    poor = _solution(1.0, chi2=40.0)
    results = pm.predict_methods_text(poor, _data(MODEL.with_values({(0, "R"): 9.0})), solutions=(poor,)).split(
        "\n\n")[1]
    assert "R = 6 nm" in results and "68 % interval" not in results and "±" not in results
    assert pm.POOR_STATED.format(limit="10") in results and "not measurements" in results
    good = pm.predict_methods_text(_solution(1.0), _data(), solutions=(_solution(1.0),)).split("\n\n")[1]
    assert "68 % interval" in good and "not measurements" not in good


def test_the_paragraph_of_a_poor_refined_fit_gives_its_values_without_errors() -> None:
    model = FitModel((new_component("sphere", radius=6.0, distance=25.0),))
    errors = {(0, "R"): 0.1, (0, "D"): 0.5}
    results = fmt.fit_methods_text(model, _refine_data(model), _result(model, errors, chi2=14.0)).split("\n\n")[1]
    assert "R = 6 nm" in results and "±" not in results and results.endswith(fmt.POOR_STATED.format(limit="10"))
    good = fmt.fit_methods_text(model, _refine_data(model), _result(model, errors)).split("\n\n")[1]
    assert "R = 6.00 ± 0.10 nm" in good


def _fit(chi2: float) -> dict:
    row = {"rank": 1, "model": "sphere (S)", "chi2": chi2, "probability": 1.0, "log_rmse": 0.1, "converged": True,
           "components": [{"type": "sphere", "R": 4.5, "sigma_R": 0.5, "D": 179.0, "sigma_D": 0.46}],
           "intervals": {"R_1": {"low68": 4.5, "high68": 5.9}},
           "at_bounds": [{"parameter": "sigma_R", "component": 0, "bound": "upper"}]}
    return {"curve": "horizontal cut", "solutions": [row], "reported_rank": 1}


def test_the_fit_table_says_the_fit_quality_and_the_values_not_determined() -> None:
    table = fit_solutions_csv(_fit(10.5)).splitlines()
    header = next(line for line in table if line.startswith("rank,")).split(",")
    row = dict(zip(header, next(line for line in table if line.startswith("1,")).split(",")))
    assert row["fit_quality"] == "poor" and "sigma_R" in row["not_determined"].split()
    assert "fit_quality: poor (chi2 above 10) or unconverged (no value of the solution is a measurement)" in \
        "\n".join(table)
    good = fit_solutions_csv(_fit(1.1)).splitlines()
    row = dict(zip(header, next(line for line in good if line.startswith("1,")).split(",")))
    assert row["fit_quality"] == "" and row["R_low68"] == "4.5"
    unconverged = _fit(1.1)
    unconverged["solutions"][0]["converged"] = False
    lines = fit_solutions_csv(unconverged).splitlines()
    assert dict(zip(header, next(line for line in lines if line.startswith("1,")).split(",")))["fit_quality"] == \
        "unconverged"
    assert "precise (beyond the noise by at most 1% of the intensity" in "\n".join(lines)


def test_the_report_table_of_a_poor_fit_says_its_values_are_not_measurements() -> None:
    from src.gimap.features.assistant.application.gisaxs_report import POOR_TABLE, _posterior_rows

    fit = _fit(10.5)
    row = fit["solutions"][0]
    row.update(posterior_summary={"R_1": {"median": 5.7, "low68": 5.5, "high68": 5.9}},
               least_squares_values={"R_1": 4.5})
    assert POOR_TABLE.format(limit="10") in _posterior_rows(row, fit)
    row["chi2"] = 1.1
    assert POOR_TABLE.format(limit="10") not in _posterior_rows(row, fit)


def test_the_results_step_of_a_poor_fit_has_the_orange_mark_and_no_value() -> None:
    from src.gimap.features.assistant.presentation.guided_outcome import automatic_outcome

    fit = _fit(10.5)
    report = {"procedure": "gisaxs", "ok": True, "needs_attention": [], "gisaxs": {"fit": fit}}
    state, line = automatic_outcome(report)
    assert state == "warn" and "poor fit with sphere (S) (χ²ᵣ 10.5): its values are not measurements" in line
    assert "4.5" not in line
    fit["solutions"][0]["chi2"] = 1.1
    state, line = automatic_outcome(report)
    assert state == "ok" and "R 4.50 nm" in line


def test_a_fit_that_did_not_converge_gives_no_measurement_either() -> None:
    from src.gimap.features.assistant.application.gisaxs_report import UNCONVERGED_TABLE, _posterior_rows
    from src.gimap.features.assistant.presentation.guided_outcome import automatic_outcome

    fit = _fit(1.1)
    row = fit["solutions"][0]
    row.update(converged=False, posterior_summary={"R_1": {"median": 5.7, "low68": 5.5, "high68": 5.9}},
               least_squares_values={"R_1": 4.5})
    assert UNCONVERGED_TABLE in _posterior_rows(row, fit)
    del row["chi2"]  # (a solution saved without it)
    state, line = automatic_outcome({"procedure": "gisaxs", "ok": True, "needs_attention": [], "gisaxs": {"fit": fit}})
    assert state == "warn" and "did not converge: its values are not measurements" in line


def test_a_rod_longer_than_the_cut_shows_in_a_poor_fit_without_its_error() -> None:
    """The length of a rod beyond what the cut resolves is said without ± when the fit is poor, as every value."""
    import numpy as np
    from tests.test_fit_methods_text import _rods

    model = _rods()
    data = _refine_data(model, np.linspace(0.1, 2.0, 60))
    errors = {(0, "R"): 0.02, (0, "sigma_R"): 0.01, (0, "L"): 5.0, (0, "Int"): 3.0}
    good = fmt.fit_methods_text(model, data, _result(model, errors)).split("\n\n")[1]
    assert "L = 400.0 ± 5.0 nm, beyond" in good  # (the sentence of a length beyond the cut)
    results = fmt.fit_methods_text(model, data, _result(model, errors, chi2=14.0)).split("\n\n")[1]
    assert "±" not in results and "62.8" in results and fmt.POOR_STATED.format(limit="10") in results

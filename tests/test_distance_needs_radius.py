"""A paracrystal distance D belongs to particles of a size: when the curve does not determine their radius R (at a
bound of its range, spread over it, or placed elsewhere by the second search), D is not determined either, and every
place that gives the values says so the same way — the answer card, report.md (the posterior table, the fit
intervals of Decisions, the Methods paragraph) and Fitting (Methods, the Parameters table, Fit details). The card
gives the refined D, as the table does. Invented solutions and curves."""

from __future__ import annotations

import copy

import numpy as np

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.assistant.application.gisaxs_choice import (population_values, sizeless_distances, sizes,
                                                                     undetermined_radii, undetermined_values)
from src.gimap.features.assistant.application.gisaxs_report import SIZELESS_ROW
from src.gimap.features.fitting.application import predict_methods as pm
from src.gimap.features.fitting.application.single_fit import FitData, FitModel, evaluate, new_component
from src.gimap.features.fitting.application.single_predict import Predicted
from src.gimap.features.fitting.application.solution_export import sizeless_paths
from tests.test_guided_gisaxs import _decision, _fit_report, _weighted_row, shoulder_run  # noqa: F401 (fixture)


def _radius_at_bound_row():
    # Invented: the sphere's R ended on the lower bound of its range; its D (50 nm) has a narrow interval of its own.
    row = _weighted_row(1, "sphere (S) + upright cylinder", 0.9, 0.9, 1, "probability", composition_count=2)
    row["at_bounds"] = [{"component": 0, "parameter": "R", "bound": "lower"}]
    row["flags"] = ["at_bound:R_1"]
    return row


def test_the_rule_names_radii_at_a_bound_flagged_or_placed_elsewhere_and_the_distances_of_those_particles():
    solution = {"components": [{"R": 3.0, "D": 50.0}, {"R": 6.0}]}
    assert undetermined_radii(solution) == set()
    assert undetermined_radii({**solution, "at_bounds": [{"component": 0, "parameter": "R"}]}) == {0}
    # the flags number the populations by increasing radius, not by their place in the solution
    swapped = {"components": [{"R": 6.0}, {"R": 3.0, "D": 50.0}], "flags": ["unconstrained:R_1"]}
    assert undetermined_radii(swapped) == {1} and sizeless_distances(swapped) == {1}
    # a radius said with the error such radii have (qzR_cov with a stated error) is determined
    covered = {**solution, "flags": ["qzR_cov:R_1"]}
    assert undetermined_radii(covered) == {0} and undetermined_radii(covered, error=0.1) == set()
    # another solution of the composition, or the second search, with another R (``undecided_values``)
    assert undetermined_radii(solution, {("R", 1): [9.0]}) == {0}
    assert undetermined_radii(solution, {("D", 1): [90.0]}) == set()
    # the cylinder has no D: nothing to say of its distance
    assert sizeless_distances({**solution, "flags": ["unconstrained:R_2"]}) == set()
    # a population of a negligible share: its D follows its R all the same (the report gives both)
    shares = {"components": [{"R": 3.0, "D": 50.0, "intensity_share": 0.005}, {"R": 6.0, "intensity_share": 0.995}],
              "flags": ["unconstrained:R_1"]}
    assert sizeless_distances(shares) == {0}
    # no neighbour order (σnn/D at its upper bound) leaves D open; at its lower bound only σnn/D
    upper = {**solution, "at_bounds": [{"component": 0, "parameter": "sigma_nn", "bound": "upper"}]}
    lower = {**solution, "at_bounds": [{"component": 0, "parameter": "sigma_nn", "bound": "lower"}]}
    assert undetermined_values(upper) == {("sigma_nn", 0), ("D", 0)}
    assert undetermined_values(lower) == {("sigma_nn", 0)}


def test_the_summaries_of_the_solutions_give_such_a_value_not_determined_first_with_three_digits():
    # Invented: D (2) 771 nm with an interval spanning its range (which rounded it to "1000" / "1e+3")
    solution = {"components": [{"type": "vertical_cylinder", "R": 2.36}, {"type": "sphere", "R": 30.55, "D": 771.4}],
                "least_squares_values": {"R_1": 2.36, "R_2": 30.55, "D_2": 771.4},
                "intervals": {"D_2": {"low68": 5.2, "high68": 2.2e4}, "R_2": {"low68": 29.6, "high68": 31.5}},
                "flags": ["unconstrained:D_2"]}
    assert sizes(solution).endswith("D = – / not determined (771) nm")
    assert population_values(solution, "D", undetermined_values(solution), "{value}") == "– / 771"


def test_report_md_gives_no_number_first_for_the_distance_of_particles_of_no_determined_size():
    report = _fit_report([_radius_at_bound_row()])
    intervals = _decision(report, "fit intervals")["decision"]
    assert "R (1)" not in intervals and "D (1)" not in intervals  # (their narrow intervals would read as a precision)
    assert "R (2) 6.0 [5.0, 7.0] nm" in intervals and "h (2) 8.0 [7.0, 9.0] nm" in intervals


def test_the_posterior_table_of_report_md_says_it_without_a_median():
    from src.gimap.features.assistant.application.gisaxs_report import _posterior_rows

    summary = {name: {"median": value, "low68": 0.9 * value, "high68": 1.1 * value}
               for name, value in (("R_1", 3.0), ("D_1", 50.0), ("R_2", 6.0), ("h_2", 8.0))}
    solution = {"components": [{"type": "sphere", "R": 3.0, "D": 50.0}, {"type": "vertical_cylinder", "R": 6.0}],
                "at_bounds": [{"component": 0, "parameter": "R", "bound": "lower"}], "flags": ["at_bound:R_1"],
                "posterior_summary": summary, "least_squares_values": {"R_1": 3.0, "D_1": 50.0, "R_2": 6.0, "h_2": 8.0}}
    rows = "\n".join(_posterior_rows(solution, {"solutions": [solution]}))
    assert "| R_1 | not determined (this fit 3 nm) | — | — |" in rows
    assert "| D_1 | " + SIZELESS_ROW.format(value="50 nm", radius="R (1)") + " | — | — |" in rows
    assert "| D_1 | not determined (this fit 50 nm; R (1) not determined) | — | — |" in rows
    # a D with a reason of its own (at a bound) gives that reason, not its radius's
    bounded = {**solution, "flags": ["at_bound:R_1", "at_bound:D_1"]}
    assert "| D_1 | not determined (this fit 50 nm) | — | — |" in "\n".join(_posterior_rows(bounded, {}))
    assert "| R_2 | 6" in rows and "| — | — |" not in rows.split("| R_2 |")[1]  # (the other keeps its interval)


Q = np.geomspace(0.05, 1.5, 200)
MODEL = FitModel((new_component("sphere", radius=6.0, distance=50.0),)).with_values(
    {(0, "Int"): 4000.0, (0, "sigma_R"): 0.2, (0, "sigma_nn"): 0.3})
VALUES = {"R_1": (6.0, 6.02, 5.9, 6.2, 5.8, 6.3, 0.1), "sigma_R_1": (0.2, 0.2, 0.18, 0.22, 0.16, 0.24, 0.01),
          "D_1": (50.0, 50.1, 48.0, 52.0, 46.0, 54.0, 1.0), "sigma_nn_1": (0.3, 0.3, 0.28, 0.32, 0.26, 0.34, 0.01)}


def _predicted(flags, intervals=None):
    return Predicted(MODEL, 1.1, "sphere (S)", 0.9, intervals or dict(VALUES), tuple(flags), 300.0,
                     {"fitted": Q.size, "given": Q.size}, None)


def test_fitting_says_the_distance_not_determined_when_the_radius_is_not():
    clean = evaluate(MODEL, Q)
    data = FitData(Q, clean, 0.03 * clean)
    assert sizeless_paths(_predicted(())) == {}
    for flag in ("at_bound:R_1", "unconstrained:R_1"):
        solution = _predicted((flag,))
        assert sizeless_paths(solution) == {(0, "D"): (0, "R")}
        results = pm.predict_methods_text(solution, data).split("\n\n")[1]
        assert "D not determined (this fit 50 nm; the radius of these particles is not determined)" in results
        assert "D = 50.0 nm" not in results
    assert translate(pm.SIZELESS, "zh") and pm.SIZELESS in pm.TEMPLATES


def test_fit_details_say_it_too_with_each_value_s_own_reason_first():
    from src.gimap.features.fitting.presentation.single import predict_texts

    solution = _predicted(("unconstrained:R_1",), tuple(VALUES.items()))
    lines = "\n".join(predict_texts.solution_lines(solution, [], False))
    assert "R not determined (6 nm here; its 68 % interval spans most of its range)" in lines
    assert "D not determined (50 nm here; the radius of these particles is not determined)" in lines
    assert "[5.90, 6.20]" not in lines and "[48.0, 52.0]" not in lines  # (neither narrow interval)
    both = _predicted(("at_bound:R_1", "at_bound:D_1"), tuple(VALUES.items()))
    lines = "\n".join(predict_texts.solution_lines(both, [], False))
    assert "D not determined (50 nm here; at a bound of its range)" in lines
    assert [text for text in (predict_texts.SIZELESS_PART, *predict_texts.OWN_PARTS.values())
            if not translate(text, "zh")] == []


def test_the_parameters_table_says_it_with_one_warning_sign(tmp_path):
    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.presentation.single.results import SIZELESS_VALUE
    from src.gimap.features.fitting.presentation.single.session import Solution
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        model = fm.FitModel((fm.new_component("sphere", radius=4, distance=30.0),))
        intervals = (("R_1", (4, 4, 3.9, 4.1, 3.8, 4.2, None)), ("D_1", (30, 30, 29, 31, 28, 32, None)))
        summary = {"R_1": {"median": 4.0, "low68": 3.9, "high68": 4.1},
                   "D_1": {"median": 30, "low68": 29, "high68": 31}}
        for flags, d_text, reason in ((("unconstrained:R_1",), "not determined (this fit 30 nm)", "radius R"),
                                      (("unconstrained:R_1", "unconstrained:D_1"), "30.0 nm", "says little about D")):
            solution = Solution(model, 1.2, "Predict parameters · sphere (S)", probability=1., flags=flags,
                                intervals=intervals, posterior_summary=summary)
            page.session.solutions = [solution]
            page.session.solutions_selection = page.session.selection()
            page.set_model(model)
            page.render_results()
            row = page._row_paths.index((0, "D"))
            cell = page.parameters_table.item(row, 2)
            assert page.parameters_table.item(row, 1).text() == d_text, flags
            assert cell.text().count("⚠") == 1 and reason in cell.toolTip(), (flags, cell.text(), cell.toolTip())
        assert translate(SIZELESS_VALUE, "zh")
    finally:
        page.dispose()


def test_the_run_s_methods_call_a_radius_its_q_z_r_flag_leaves_open_not_determined_and_its_distance_too():
    clean = evaluate(MODEL, Q)
    data = FitData(Q, clean, 0.03 * clean)
    for kind, why in (("qzR_fail", "the model does not describe this q_z·R"),
                      ("qzR_cov", "its interval is not calibrated at this q_z·R")):
        solution = _predicted((f"{kind}:R_1",))
        plain = pm.predict_methods_text(solution, data).split("\n\n")[1]
        assert "R = 6.00 nm (68 % interval" in plain  # (Fitting: approximate, said by the flag's sentence)
        run = pm.predict_methods_text(solution, data, open_flags={kind}).split("\n\n")[1]
        assert f"R not determined (this fit 6 nm; {why})" in run
        assert "D not determined (this fit 50 nm; the radius of these particles is not determined)" in run
    assert [text for text in pm.OPEN_RADIUS.values() if not translate(text, "zh")] == []


def test_the_card_gives_the_refined_distance_as_the_table_does(shoulder_run):
    from src.gimap.features.assistant.application import chosen_solution
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    report = copy.deepcopy(shoulder_run[1])
    fit = report["gisaxs"]["fit"]
    _index, best = chosen_solution(fit)
    fit["solutions"] = [best]
    with_d = [i for i, component in enumerate(best["components"]) if component.get("D") is not None]
    assert with_d, best["components"]
    index = with_d[0]
    best["least_squares_values"] = {**(best.get("least_squares_values") or {}), f"D_{index + 1}": 777.0}
    best["components"][index]["D"] = 1000.0  # (the record's rounded value: not what the card says)
    text = "\n".join(f"{row}" for row in gisaxs_rows(report))
    assert "777" in text and "1000" not in text and "1e+03" not in text

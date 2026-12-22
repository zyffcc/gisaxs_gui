"""A value the curve does not determine is said with one reason in every place, and the most specific one: its own
(a second search, a bound, an interval over most of its range, no neighbour order) before the run's q_z·R flag, at a
bound before spread over the range whatever the order of the flags; such a value shows no median beside it, and the
Analyze solutions' tooltip and Fit details say it as the table's cell does. The run and the Results card call the
same radii not determined. Invented curves and solutions."""

from __future__ import annotations

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.application import predict_methods as pm
from src.gimap.features.fitting.application.single_fit import FitData, evaluate
from tests.test_distance_needs_radius import MODEL, Q, VALUES, _predicted

UPPER_NN = MODEL.with_values({(0, "sigma_nn"): 1.0})  # σnn/D at the upper end of its range (1.0)


def test_the_run_and_the_card_call_the_same_radii_not_determined():
    from src.gimap.features.assistant.application.gisaxs_choice import radius_error

    for shape in ("", "sphere", "vertical_cylinder"):
        for level in (1, 2, 3, 4):
            stated = radius_error({"shape": shape, "substrate_level": level}) is not None
            assert ("qzR_cov" not in pm.run_open_flags(shape, level)) == stated, (shape, level)
            assert "qzR_fail" in pm.run_open_flags(shape, level)


def test_a_radius_s_own_reason_comes_before_the_run_s_q_z_r_flag():
    clean = evaluate(MODEL, Q)
    data = FitData(Q, clean, 0.03 * clean)
    solution = _predicted(("qzR_cov:R_1", "unconstrained:R_1"))
    run = pm.predict_methods_text(solution, data, open_flags={"qzR_cov"}).split("\n\n")[1]
    assert "R not determined by the curve (its 68 % interval spans most of its range)" in run
    assert "not calibrated at this q_z·R" not in run
    alone = pm.predict_methods_text(_predicted(("qzR_cov:R_1",)), data, open_flags={"qzR_cov"}).split("\n\n")[1]
    assert "R not determined (this fit 6 nm; its interval is not calibrated at this q_z·R)" in alone


def test_fit_details_say_a_value_at_a_bound_at_its_bound_whatever_the_order_of_its_flags():
    from src.gimap.features.fitting.presentation.single import predict_texts

    for flags in (("at_bound:R_1", "unconstrained:R_1"), ("unconstrained:R_1", "at_bound:R_1")):
        lines = "\n".join(predict_texts.solution_lines(_predicted(flags, tuple(VALUES.items())), [], False))
        assert "R not determined (6 nm here; at a bound of its range)" in lines, flags


def test_fit_details_say_a_distance_without_neighbour_order_not_determined_without_a_median():
    from src.gimap.features.fitting.application.single_predict import Predicted
    from src.gimap.features.fitting.presentation.single import predict_texts

    import dataclasses

    solution = Predicted(UPPER_NN, 1.1, "sphere (S)", 0.9, tuple(VALUES.items()), ("at_bound:sigma_nn_1",), 300.0,
                         {"fitted": Q.size, "given": Q.size}, None)
    solution = dataclasses.replace(solution, posterior_summary={"D_1": {"median": 50.1, "low68": 48.0, "high68": 52.0}})
    lines = predict_texts.solution_lines(solution, [], False)
    text = "\n".join(lines)
    assert "D not determined (50 nm here; σnn/D is at its upper limit: no neighbour order)" in text
    assert "[48.0, 52.0]" not in text and not any(line.startswith("Median") for line in lines)
    assert translate(predict_texts.NO_ORDER_PART, "zh")


def test_the_parameters_table_shows_no_median_beside_a_distance_without_neighbour_order(tmp_path):
    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.presentation.single.session import Solution
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        model = fm.FitModel((fm.new_component("sphere", radius=4, distance=30.0),)).with_values(
            {(0, "sigma_nn"): 1.0})
        intervals = (("R_1", (4, 4, 3.9, 4.1, 3.8, 4.2, None)), ("D_1", (30, 30, 29, 31, 28, 32, None)))
        summary = {"R_1": {"median": 4.0, "low68": 3.9, "high68": 4.1},
                   "D_1": {"median": 30, "low68": 29, "high68": 31}}
        solution = Solution(model, 1.2, "Predict parameters · sphere (S)", probability=1.,
                            flags=("at_bound:sigma_nn_1",), intervals=intervals, posterior_summary=summary)
        page.session.solutions = [solution]
        page.session.solutions_selection = page.session.selection()
        page.set_model(model)
        page.render_results()
        row = page._row_paths.index((0, "D"))
        assert page.parameters_table.item(row, 1).text() == "not determined (30 nm)"
        assert page.parameters_table.item(row, 3).text() == "—"
        assert page.parameters_table.item(page._row_paths.index((0, "R")), 3).text() != "—"  # (R keeps its median)
    finally:
        page.dispose()


def _analyze_fit():
    """One solution whose D (771 nm, rounded to 1000 by its wide interval) is at its upper bound."""
    solution = {"rank": 1, "model": "sphere (S)", "probability": 0.9, "chi2": 1.1,
                "components": [{"type": "sphere", "R": 6.0, "sigma_R": 0.2, "D": 1000.0, "sigma_nn": 0.3,
                                "weight": 1.0}],
                "least_squares_values": {"R_1": 6.0, "D_1": 771.0},
                "intervals": {"R_1": [5.9, 6.1], "D_1": [20.0, 2000.0]},
                "at_bounds": [{"component": 0, "parameter": "D", "bound": "upper"}],
                "posterior_summary": {"R_1": {"median": 6.0, "low68": 5.9, "high68": 6.1},
                                      "D_1": {"median": 900.0, "low68": 20.0, "high68": 2000.0}}}
    return {"solutions": [solution], "chosen": 0}


def test_the_solutions_tooltip_says_an_undetermined_value_as_its_cell_does():
    from src.gimap.features.assistant.application.gisaxs_choice import undetermined_values
    from src.gimap.features.assistant.presentation.guided_gisaxs import _details
    from src.gimap.features.assistant.presentation.guided_populations import OPEN_DETAIL

    fit = _analyze_fit()
    row = fit["solutions"][0]
    tip = _details(row, fit["solutions"], undetermined_values(row, fit["solutions"], fit))
    assert "D not determined (this fit 771 nm)" in tip and "1000" not in tip
    assert translate(OPEN_DETAIL, "zh") == "未确定（此拟合 {value}）"


def test_fit_details_say_it_too_without_its_median():
    from PyQt5.QtWidgets import QLabel

    from src.gimap.features.assistant.presentation.guided_details import SolutionDetails

    details = SolutionDetails()
    try:
        details.show_solution(_analyze_fit(), 0)
        texts = [label.text() for label in details.findChildren(QLabel)]
    finally:
        details.deleteLater()
    assert "not determined (this fit 771 nm)" in texts
    assert "D_1" not in texts and "R_1" in texts  # (the posterior median of D is not listed; R's is)

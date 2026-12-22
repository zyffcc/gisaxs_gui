"""A radius whose interval is not calibrated at its q_z·R (flag ``qzR_cov``) of a fit with the shape given at level 3
is said one way: two digits and the error such radii have on simulated cuts (*within about 23 %*), on the Results
card, in the run's Methods paragraph, in report.md's tables and *fit intervals* and in Fit details; a 68 % interval
wider than that error is said instead. Elsewhere (the network's choice of shape, another level) the stated error is
not used. Invented curves and solutions."""

from __future__ import annotations

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.application import predict_methods as pm
from src.gimap.features.fitting.application.single_fit import FitData, evaluate
from src.gimap.shared import fit_names
from tests.test_distance_needs_radius import MODEL, Q, VALUES, _predicted

GIVEN = {"shape": "sphere", "substrate_level": 3}


def test_the_rule_and_its_numbers():
    assert fit_names.stated_radius_error("sphere", 3) == fit_names.GIVEN_SHAPE_RADIUS_ERROR == 0.23
    assert fit_names.stated_radius_error("", 3) is None and fit_names.stated_radius_error("sphere", 4) is None
    assert fit_names.error_holds(5.55, 4.66, 6.61, 0.23) and not fit_names.error_holds(5.55, 3.0, 10.4, 0.23)
    assert fit_names.error_holds(5.55, None, None, 0.23)  # (no interval: the stated error holds)
    assert [fit_names.two_digits(v) for v in (5.55, 25.4, 113.0, 0.534)] == ["5.5", "25", "110", "0.53"]


def test_the_run_s_methods_paragraph_states_it():
    clean = evaluate(MODEL, Q)
    data = FitData(Q, clean, 0.03 * clean)
    solution = _predicted(("qzR_cov:R_1",))
    stated = pm.predict_methods_text(solution, data, open_flags=pm.run_open_flags("sphere", 3),
                                     stated_error=fit_names.stated_radius_error("sphere", 3)).split("\n\n")[1]
    assert "R = 6.0 nm (within about 23 %: 9 in 10 fits of simulated cuts like this)" in stated
    assert "R = 6.00 nm (68 % interval" not in stated and "D = 50.0 nm (68 % interval" in stated
    wide = _predicted(("qzR_cov:R_1",), {**VALUES, "R_1": (6.0, 6.02, 3.0, 10.4, 2.5, 12.0, 2.0)})
    wider = pm.predict_methods_text(wide, data, open_flags=pm.run_open_flags("sphere", 3), stated_error=0.23)
    assert "R = 6.0 nm (68 % interval 3.0–10.4 nm)" in wider.split("\n\n")[1]  # (the larger error, as the card)
    plain = pm.predict_methods_text(solution, data).split("\n\n")[1]  # Fitting itself: the approximate interval
    assert "within about" not in plain
    assert translate(fit_names.STATED_RADIUS, "zh") and fit_names.STATED_RADIUS in pm.TEMPLATES


def _solution(flags=("qzR_cov:R_1",), low=5.9, high=6.2, at_bound=False):
    return {"rank": 1, "model": "sphere (S)", "probability": 0.9, "chi2": 1.1, "flags": list(flags),
            "components": [{"type": "sphere", "R": 6.0, "sigma_R": 0.2, "D": 50.0, "sigma_nn": 0.3, "weight": 1.0}],
            "least_squares_values": {"R_1": 6.04, "D_1": 50.0},
            "intervals": {"R_1": {"low68": low, "high68": high}, "D_1": {"low68": 48.0, "high68": 52.0}},
            "at_bounds": [{"component": 0, "parameter": "R", "bound": "lower"}] if at_bound else [],
            "posterior_summary": {"R_1": {"median": 6.1, "low68": low, "high68": high},
                                  "D_1": {"median": 50.1, "low68": 48.0, "high68": 52.0}}}


def test_the_rule_is_the_card_s():
    from src.gimap.features.assistant.application.gisaxs_choice import radius_error, stated_radii
    from src.gimap.features.assistant.presentation.guided_populations import population_facts

    for solution, fit, expected in ((_solution(), GIVEN, {0}), (_solution(low=3.0, high=10.4), GIVEN, set()),
                                    (_solution(at_bound=True), GIVEN, set()), (_solution(), {}, set()),
                                    (_solution(flags=()), GIVEN, set())):
        facts = population_facts(solution, {}, radius_error(fit))
        card = {fact["index"] for fact in facts
                if fact["within"] and not fact["undetermined"] and not fact["competing"]}
        assert set(stated_radii(solution, [solution], fit)) == card == expected, (solution["flags"], fit)


def test_report_md_states_it_in_its_table_and_fit_intervals():
    from src.gimap.features.assistant.application.gisaxs_procedure import _interval_text
    from src.gimap.features.assistant.application.gisaxs_report import _posterior_rows

    solution = _solution()
    fit = {**GIVEN, "solutions": [solution]}
    rows = "\n".join(_posterior_rows(solution, fit))
    assert "| R_1 | 6.0 nm (within about 23 %: 9 in 10 fits of simulated cuts like this) | — | — |" in rows
    assert "| D_1 | 50" in rows and "48.0–52.0" in rows  # (D keeps its interval)
    text = _interval_text(solution, [solution], fit)
    assert text.startswith("R 6.0 nm (within about 23 %") and "D 50.0 [48.0, 52.0] nm" in text
    assert "within about" not in _interval_text(solution, [solution], {})  # the network's shape: not stated


def test_fit_details_state_it_without_the_interval_and_median():
    from PyQt5.QtWidgets import QLabel

    from src.gimap.features.assistant.presentation.guided_details import SolutionDetails

    solution = _solution()
    details = SolutionDetails()
    try:
        details.show_solution({**GIVEN, "solutions": [solution], "chosen": 0}, 0)
        texts = [label.text() for label in details.findChildren(QLabel)]
    finally:
        details.deleteLater()
    assert "6.0 nm, within about 23 % (9 in 10 fits of simulated cuts like this)" in texts
    assert "R_1" not in texts and "D_1" in texts  # (R's posterior median is not listed; D's is)


def test_a_radius_not_determined_is_not_stated_and_no_value_has_no_error():
    clean = evaluate(MODEL, Q)
    data = FitData(Q, clean, 0.03 * clean)
    both = _predicted(("qzR_cov:R_1", "qzR_fail:R_1"))  # the stated error is void where q_z·R fails
    text = pm.predict_methods_text(both, data, open_flags=frozenset({"qzR_fail"}), stated_error=0.23)
    assert "within about 23 %" not in text.split("\n\n")[1]
    assert not fit_names.error_holds(None, 4.0, 6.0, 0.23) and not fit_names.error_holds(float("nan"), None, None, 0.23)
    assert not fit_names.error_holds(0.0, None, None, 0.23)

"""Predict's second search of the leading composition (Physics and Methods 9.13): a radius or distance that another
solution of about the same BIC places elsewhere is flagged, with that value, and the ranking stays as it was."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.fitting.domain.cut_model import model as cut
from src.gimap.features.fitting.domain.posterior import prediction, refine
from src.gimap.features.fitting.domain.posterior.flow import Network

DATA = Path(__file__).resolve().parent / "data" / "ml1d"
TWO_SPHERES = 13  # sphere + sphere, without paracrystals
ONE_SPHERE = 1


def _interval(best, low95, high95):
    return refine.Interval(best, best, best - 0.01 * best, best + 0.01 * best, low95, high95)


def _solution(bic, **values):
    """A solution as ``second_searched`` reads it: BIC in its diagnostics, R and D as intervals."""
    return SimpleNamespace(extras={"diagnostics": {"mode_bic": bic}}, flags=("bic",),
                           values={name: _interval(*ends) for name, ends in values.items()})


def test_a_value_another_solution_of_about_the_same_bic_places_elsewhere_is_flagged_with_that_value():
    leader = _solution(500.0, R_1=(3.0, 2.8, 3.2), R_2=(6.0, 5.6, 6.4), sigma_R_2=(0.2, 0.1, 0.3))
    near = _solution(502.0, R_1=(3.05, 2.9, 3.2), R_2=(11.0, 10.0, 12.0), sigma_R_2=(0.4, 0.3, 0.5))
    better = _solution(495.0, R_1=(2.0, 1.9, 2.1), R_2=(6.1, 5.8, 6.4))
    poor = _solution(500.0 + prediction.SECOND_SEARCH_BIC + 0.1, R_1=(9.0, 8.0, 10.0))
    solutions = [leader]
    assert prediction.second_searched(solutions, [poor, near, better], seed=4) is solutions
    record = leader.extras["diagnostics"]["second_search"]
    assert record["seed"] == 4 and record["solutions"] == 3 and record["bic_limit"] == prediction.SECOND_SEARCH_BIC
    # the lowest BIC first: R (1) from the better solution (5 lower), R (2) from the near one; σR/R is not compared,
    # nor the poor solution beyond the limit
    assert record["values"] == {"R_1": {"value": 2.0, "bic_difference": -5.0},
                                "R_2": {"value": 11.0, "bic_difference": 2.0}}
    assert leader.flags == ("bic", "second_search:R_1~R_2")


@pytest.mark.parametrize("other", [
    (3.5, "inside the leader's 95 % interval"),
    (3.6, "within 25 % of the leader's value, though outside its interval"),
])
def test_a_value_close_to_the_leader_or_inside_its_interval_is_not_flagged(other):
    leader = _solution(500.0, R_1=(3.0, 2.0, 3.55))
    prediction.second_searched([leader], [_solution(500.0, R_1=(other[0], 0, 0))], seed=1)
    assert leader.flags == ("bic",), other[1]
    assert leader.extras["diagnostics"]["second_search"]["values"] == {}


def test_a_leader_without_an_interval_is_compared_by_the_shift_alone():
    leader = _solution(500.0, D_1=(20.0, math.nan, math.nan))
    prediction.second_searched([leader], [_solution(501.0, D_1=(30.0, 0, 0))], seed=1)
    assert leader.flags == ("bic", "second_search:D_1")


def _two_populations(seed=3):
    q = np.linspace(0.05, 2.5, 260)
    small, large = cut.Population("sphere", 2.5, 0.12), cut.Population("sphere", 7.0, 0.12)
    truth = 3e3 * cut.unit_terms([small], cut.Settings(), q)[0] + 4e4 * cut.unit_terms([large], cut.Settings(), q)[0]
    counts = np.random.default_rng(seed).poisson(truth + 2.0).astype(float)
    return q, counts, np.sqrt(np.maximum(counts, 1.0))


def test_predict_searches_the_leading_composition_again_with_the_next_seed_and_without_sampling(monkeypatch):
    network = Network.load(DATA / "flow_fixture.npz")
    q, counts, sigma = _two_populations()
    inner, stages, partials = [], [], []
    real = prediction.predict

    def watched(*args, **kwargs):  # the second search is the module's own call to predict
        inner.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(prediction, "predict", watched)
    solutions = real(network, q, counts, sigma, compositions=[TWO_SPHERES], samples=150, local_samples=120, seed=5,
                     progress=lambda stage, done, total: stages.append((stage, done, total)),
                     partial=lambda found: partials.append(len(found)))
    assert solutions and len(inner) == 1
    asked = inner[0]
    assert (asked["compositions"], asked["seed"], asked["local_samples"], asked["replicate"]) == ([TWO_SPHERES], 6, 0,
                                                                                                    False)
    assert all(asked.get(name) is None for name in ("partial", "preview", "progress"))  # its own stage instead
    assert stages[-2:] == [("second_search", 0, 1), ("second_search", 1, 1)]
    assert partials and partials[-1] == len(solutions)  # Stop during the second search keeps every solution
    record = solutions[0].extras["diagnostics"]["second_search"]
    assert record["seed"] == 6 and record["solutions"] >= 1
    flagged = [flag for flag in solutions[0].flags if flag.startswith("second_search:")]
    assert bool(flagged) == bool(record["values"])


def test_no_second_search_for_one_population_or_when_switched_off(monkeypatch):
    network = Network.load(DATA / "flow_fixture.npz")
    q, counts, sigma = _two_populations()
    inner = []
    real = prediction.predict
    monkeypatch.setattr(prediction, "predict", lambda *args, **kwargs: inner.append(kwargs) or real(*args, **kwargs))
    one = real(network, q, counts, sigma, compositions=[ONE_SPHERE], samples=150, local_samples=120, seed=5)
    off = real(network, q, counts, sigma, compositions=[TWO_SPHERES], samples=150, local_samples=120, seed=5,
               replicate=False)
    assert one and off and not inner
    assert "second_search" not in one[0].extras["diagnostics"] and "second_search" not in off[0].extras["diagnostics"]


def test_stop_during_the_second_search_stops_the_fit():
    network = Network.load(DATA / "flow_fixture.npz")
    q, counts, sigma = _two_populations()
    stages = []
    with pytest.raises(RuntimeError, match="cancelled"):
        prediction.predict(network, q, counts, sigma, compositions=[TWO_SPHERES], samples=150, local_samples=120,
                           seed=5, progress=lambda stage, done, total: stages.append(stage),
                           cancelled=lambda: "second_search" in stages)


SEARCHED = {"seed": 6, "solutions": 4, "bic_limit": prediction.SECOND_SEARCH_BIC,
            "values": {"R_1": {"value": 11.0, "bic_difference": 1.5}}}


def _sphere_predicted(flags, diagnostics):
    from src.gimap.features.fitting.application.single_fit import FitModel, new_component
    from src.gimap.features.fitting.application.single_predict import Predicted

    model = FitModel((new_component("sphere", radius=6.0, distance=50.0),)).with_values(
        {(0, "Int"): 4000.0, (0, "sigma_R"): 0.2, (0, "sigma_nn"): 0.3})
    values = {"R_1": (6.0, 6.02, 5.9, 6.2, 5.8, 6.3, 0.1), "D_1": (50.0, 50.1, 48.0, 52.0, 46.0, 54.0, 1.0)}
    return Predicted(model, 1.1, "sphere (S)", 0.9, values, tuple(flags), 300.0, {"fitted": 200, "given": 200},
                     None, diagnostics, {"R_1": {"median": 6.02, "low68": 5.9, "high68": 6.2}})


def test_the_methods_and_fit_details_give_both_values_and_not_the_narrow_interval():
    from src.gimap.features.fitting.application import predict_methods as pm
    from src.gimap.features.fitting.application.single_fit import FitData, evaluate
    from src.gimap.features.fitting.presentation.single import predict_texts
    from src.gimap.features.fitting.presentation.single.predict_progress import as_solutions

    solution = _sphere_predicted(("second_search:R_1",), {"second_search": SEARCHED})
    q = np.geomspace(0.05, 1.5, 200)
    clean = evaluate(solution.model, q)
    methods, results = pm.predict_methods_text(solution, FitData(q, clean, 0.03 * clean)).split("\n\n")[:2]
    assert "searched a second time from other network proposals: a radius" in methods and "seed" not in methods
    assert "with a BIC at most 9.21 higher, or lower, places more than 25 % away" in methods
    assert ("R not determined (this fit 6 nm; a second search of the same model that fits about as well gives 11 nm)"
            in results) and "5.90–6.20" not in results
    # D belongs to particles of that radius: not determined either, without its narrow interval
    assert "D not determined (this fit 50 nm; the radius of these particles is not determined)" in results
    assert "48.0–52.0" not in results
    better = _sphere_predicted(("second_search:R_1",), {"second_search": {
        **SEARCHED, "values": {"R_1": {"value": 11.0, "bic_difference": -2.0}}}})
    assert "that fits better gives 11 nm" in pm.predict_methods_text(better, FitData(q, clean, 0.03 * clean))
    kept = as_solutions([solution])[0]  # as the page keeps it
    lines = predict_texts.solution_lines(kept, [kept], many=False)
    said = "\n".join(lines)
    assert "R not determined (6 nm here, 11 nm in a second search)" in said and "[5.90, 6.20]" not in said
    assert "Median of the probable values" not in said  # its only entry is R's: left out with the interval
    assert "D not determined (50 nm here; the radius of these particles is not determined)" in said
    assert ("⚠ R: not determined by the curve; a second search of the same model found a solution that fits about "
            "as well or better with other values") in lines
    # (the search runs on two or more populations only: its line numbers them)
    assert ("Second search of the same model (seed 6): 4 solution(s); those with a BIC at most 9.21 higher, or lower, "
            "place R (1) elsewhere.") in said
    quiet = as_solutions([_sphere_predicted((), {"second_search": {**SEARCHED, "values": {}}})])[0]
    quiet_lines = "\n".join(predict_texts.solution_lines(quiet, [quiet], many=False))
    assert "none with a BIC at most 9.21 higher, or lower, places R or D elsewhere" in quiet_lines


def test_the_parameters_table_reads_not_determined_with_both_values(tmp_path):
    from src.gimap.features.fitting.application import solution_export
    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.presentation.single.session import Solution
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        model = fm.FitModel((fm.new_component("sphere", radius=4, distance=30.0),))
        solution = Solution(model, 1.2, "Predict parameters · sphere (S)", probability=1.,
                            flags=("second_search:R_1",), diagnostics={"second_search": SEARCHED},
                            intervals=(("R_1", (4, 4, 3.9, 4.1, 3.8, 4.2, None)),),
                            posterior_summary={"R_1": {"median": 4.0, "low68": 3.9, "high68": 4.1}})
        assert solution_export.second_search_paths(solution) == {(0, "R"): (11.0, 1.5)}
        page.session.solutions = [solution]
        page.session.solutions_selection = page.session.selection()
        page.set_model(model)
        page.render_results()
        row = page._row_paths.index((0, "R"))
        assert page.parameters_table.item(row, 1).text() == "not determined (this fit 4 nm; second search 11 nm)"
        assert page.parameters_table.item(row, 2).text() == "⚠"
        assert "fits about as well with 11 nm (BIC 1.5 higher)" in page.parameters_table.item(row, 2).toolTip()
        assert page.parameters_table.item(row, 3).text() == "—"  # its narrow interval would mislead
    finally:
        page.dispose()


def test_stop_during_the_second_search_keeps_every_solution_as_complete(tmp_path):
    import time

    from PyQt5.QtWidgets import QApplication

    from src.gimap.app.jobs import JobError, JobProgress, JobResult
    from tests.test_fit_page import _curve_file, _page, _wait
    from tests.test_fit_results_kept import _row, _StagedJobs

    class CheckingJobs(_StagedJobs):
        """Every solution sampled (the last report with them), then the second search, until Stop."""

        def run(self, request, on_progress):
            for stage, done, total, extra in (("sampling", 3, 3, {"partial": self.partial(request.payload)}),
                                              ("second_search", 0, 1, {})):
                on_progress(JobProgress(request.job_id, 0.9, 1, stage, {"stage": stage, "done": done, "total": total,
                                                                        "elapsed": 65.0, "left": None, **extra}))
            self.stop.wait(30)
            return JobResult(request.job_id, "cancelled", error=JobError("cancelled", "Job was cancelled."))

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        page.predict_available = lambda: True
        page.view_model.context.jobs = CheckingJobs(lambda payload: [_row(payload, 6.0, 0.7), _row(payload, 9.0, 0.3)])
        page.set_method("predict")
        page.run_fit()
        end = time.monotonic() + 10
        while time.monotonic() < end and "second time" not in page.fit_progress_text.text():
            QApplication.processEvents()
            time.sleep(0.01)
        assert page.fit_progress_text.text().startswith(
            "Step 3 of 3 · Searching the leading model a second time, from other proposals")
        page.stop_fit()
        _wait(page)
        solutions = page.session.solutions
        assert len(solutions) == 2 and not any(solution.incomplete for solution in solutions)
        assert page.session.predict_run["stopped_in"] == "second_search"
        assert page.status_label.text().startswith("Stopped during the second search: 2 solutions kept, every one "
                                                   "sampled; their radii and distances were not checked")
        assert "incomplete" not in page.solution_selector.itemText(0)
    finally:
        page.dispose()

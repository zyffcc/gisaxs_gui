"""The single-curve page of Fitting: open a curve, fit it (three methods, one button), results, save."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from src.gimap.features.fitting.application.single_fit import FitModel, evaluate, new_component, number_size
from tests.test_assistant_gui import _app

Q_NM = np.linspace(0.08, 2.0, 240)


def _truth() -> FitModel:
    model = FitModel((new_component("sphere", radius=6.0, distance=40.0),))
    return model.with_values({(0, "Int"): 2000.0, (0, "sigma_R"): 0.15, (0, "sigma_nn"): 0.25,
                              ("globals", "background"): 3.0})


def with_structure(model: FitModel) -> FitModel:
    """``model`` with S(q) on for every particle (a new model starts without it)."""
    from dataclasses import replace

    return replace(model, components=tuple(replace(c, structure=True) for c in model.components))


def _curve_file(tmp_path, *, signed=False, sigma=True, name="sample_fit_input.dat"):
    exact = evaluate(_truth(), Q_NM)
    noise = np.sqrt(exact) + 0.5
    measured = exact + np.random.default_rng(2).normal(0.0, noise)
    q_a = Q_NM / 10.0
    if signed:  # a horizontal cut through the beam: both halves
        q_a = np.concatenate([-q_a[::-1], q_a])
        measured = np.concatenate([measured[::-1] * 1.02, measured])
        noise = np.concatenate([noise[::-1], noise])
    columns = [q_a, measured] + ([noise] if sigma else [])
    path = tmp_path / name
    np.savetxt(path, np.column_stack(columns))
    return path


def _page(**kwargs):
    from src.gimap.app import AppContext
    from src.gimap.features.fitting.bootstrap import create_fitting_view_model
    from src.gimap.features.fitting.presentation.single.page import FitPage
    from src.gimap.integrations.jobs import LocalProcessJobRunner
    from src.gimap.integrations.state import (
        InMemoryInstrumentProfileRepository,
        InMemorySessionRepository,
        InMemorySettingsRepository,
        InMemoryUserPreferencesRepository,
    )

    _app()
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(), jobs=LocalProcessJobRunner(),
                         instrument_profiles=InMemoryInstrumentProfileRepository([]))
    page = FitPage(create_fitting_view_model(context), preferences=context.preferences, **kwargs)
    page.resize(1400, 900)
    page.show()
    return page


def _wait(page, limit: float = 120.0) -> None:
    end = time.monotonic() + limit
    while page.fit_running() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    page.tasks.wait(5)
    QApplication.processEvents()


def _sphere(radius: float) -> FitModel:
    """The truth with another radius."""
    return _truth().with_values({(0, "R"): radius})


def _analyze_solution(radius: float) -> dict:
    """A row of Analyze's automatic analysis (Predict parameters' rows, Fitting's conventions: ``cut_model``): the
    truth with this radius, and the curve it draws."""
    params = {"R": radius, "sigma_R": 0.15, "D": 40.0, "sigma_nn": 0.25}
    components = [{"type": "sphere", "type_id": 1, "weight": 1.0, "amplitude": 2000.0, "params": params,
                   "structure_factor": True}]
    return {"physics_backend": "cut_model", "law": "number_gauss", "combination": "sphere", "components": components,
            "global_params": {"background": 3.0}, "native_q": Q_NM.tolist(),
            "native_fit": evaluate(_sphere(radius), Q_NM).tolist()}


class PredictJobs:
    """In place of the job runner for Predict parameters (``posterior_job.run_predict``): ``answer(payload, report,
    cancelled)`` gives the job's value; ``report(done, total, message)`` is its progress, ``cancelled()`` whether the
    page cancelled it. ``payloads``: what the page asked, in order."""

    def __init__(self, answer):
        self.answer, self.payloads, self.cancelled = answer, [], set()

    def run(self, request, on_progress):
        from src.gimap.app.jobs import JobError, JobProgress, JobResult

        self.payloads.append(request.payload)

        def report(done, total, message=""):
            on_progress(JobProgress(request.job_id, done, total, message))

        try:
            value = self.answer(request.payload, report, lambda: request.job_id in self.cancelled)
        except RuntimeError as exc:
            status = "cancelled" if request.job_id in self.cancelled else "failed"
            return JobResult(request.job_id, status, error=JobError(status, str(exc)))
        return JobResult(request.job_id, "succeeded", value=value)

    def cancel(self, job_id):
        self.cancelled.add(job_id)
        return True


def _solutions(payload, radii, probabilities=None) -> dict:
    """The value of a Predict job: spheres of these radii (the rest as the truth), in this order, each with its χ²ᵣ on
    the points the job was asked to fit."""
    from src.gimap.features.fitting.application.single_fit import FitData, model_to_dict, residuals

    data = FitData.prepare(payload["q"], payload["intensity"], payload["sigma"])
    probabilities = probabilities or [round(1.0 / len(radii), 3)] * len(radii)
    rows = []
    for radius, probability in zip(radii, probabilities):
        model = _sphere(radius)
        r = residuals(model, data)
        free = sum(1 for _path, parameter in model.parameters() if parameter.free)
        rows.append({"composition": 0, "name": "sphere (S)", "probability": probability,
                     "model": model_to_dict(model), "chi2": float(r @ r) / (data.q.size - free), "values": {},
                     "flags": []})
    return {"solutions": rows}


def _predicting(page, answer) -> PredictJobs:
    """``page`` with a stand-in for Predict parameters: its network there, its job answered by ``answer`` — radii (the
    solutions ``_solutions`` makes of them, most probable first) or a function of (payload, report, cancelled)."""
    if not callable(answer):
        radii = list(answer)
        answer = lambda payload, *_rest: _solutions(payload, radii)  # noqa: E731
    jobs = PredictJobs(answer)
    page.predict_available = lambda: True
    page.view_model.context.jobs = jobs
    return jobs


def test_a_curve_opens_on_the_first_step_that_needs_the_person(tmp_path) -> None:
    page = _page()
    assert page.step_rail.state("curve") == "pending" and not page.fit_button.isEnabled()
    assert page.open_curve(_curve_file(tmp_path))
    assert page.step_rail.state("curve") == "ok" and page.fit_button.isEnabled()
    assert "240 points" in page.curve_info.text() and "σ from the file" in page.curve_info.text()
    # σ there: nothing to warn of but the unit of q, which this file does not state (assumed, and said so)
    for label in (page.sigma_warning, page.weighting_note):
        assert label.text().startswith("⚠ Unit of q assumed: Å⁻¹ (not stated in the file).") and "σ" not in label.text()
        assert len(label.text().splitlines()) == 1
    assert "1/σ from the file" in page.residual_plot.toolTip()
    assert page.side_combo.isHidden()  # one half only: nothing to choose
    model = page.session.model
    assert model.components[0].family == "sphere" and not page.session.edited
    # The starting model is brought to the level of the curve (its scales solved), not three decades below.
    level = evaluate(model, Q_NM[:5]).mean() / evaluate(_truth(), Q_NM[:5]).mean()
    assert 0.1 < level < 10
    assert page.step_stack.currentWidget() is page.step_pages["model"]  # not known to be a GISAXS cut: set up Model
    page.dispose()

    page = _page()
    _predicting(page, [])
    try:  # a horizontal cut through the beam, not fitted yet: Predict parameters first
        assert page.open_curve(_curve_file(tmp_path, signed=True, name="cut_fit_input.dat"))
        assert page.recommended_method() == "predict" and page.method() == "predict"
        assert page.step_stack.currentWidget() is page.step_pages["fit"]
        assert page.method_hint.text() == "Recommended for this curve: a GISAXS cut not fitted yet."
    finally:
        page.dispose()


def test_refine_finds_the_values_with_errors_and_undo_brings_the_start_back(tmp_path) -> None:
    page = _page()
    page.open_curve(_curve_file(tmp_path))
    # a new model has no S(q); this curve has an interference peak, so S(q) is turned on as a person would
    start = with_structure(page.session.model).with_values({(0, "R"): 5.3, (0, "D"): 44.0})
    page.set_model(start)
    page.set_method("local")
    page.run_fit()
    assert page.fit_running() and page.stop_button.isVisible()
    _wait(page)
    result = page.session.result
    assert result is not None and result.converged and not page.stop_button.isVisible()
    fitted = page.session.model
    assert fitted.get((0, "R")).value == pytest.approx(6.0, rel=0.05)
    assert result.chi2_reduced == pytest.approx(1.0, abs=0.3)
    row = page.model_editor.row((0, "R"))
    # one line per parameter: the ± without its unit (the name has it), the tooltip whole
    assert row.error.text().startswith("± ") and "nm" not in row.error.text() and row.error.toolTip().endswith("nm")
    assert page.parameters_table.rowCount() >= 5 and page.step_rail.state("fit") == "ok"
    assert page.step_stack.currentWidget() is page.step_pages["results"]
    notes = page.fit_notes_button.text()
    page.undo()  # the fit is one step of the history: back to the start, which had no fit yet
    assert page.session.model == start and page.session.result is None
    assert "changed after this fit" not in page.warnings_label.text()
    page.redo()  # the fit again, with its quality and errors
    assert page.session.model == fitted and page.session.result is result and page.session.result_is_current()
    assert page.fit_notes_button.text() == notes and row.error.text().startswith("± ")
    page.dispose()


def test_each_thing_is_said_once_and_a_missing_sigma_or_a_bound_is_a_warning(tmp_path) -> None:
    """The small-text review: the rail has the points and the quality, the Results box all of it, the status line
    only confirms; a file without σ and a value at a bound are warnings where they are seen, never folded away."""
    from dataclasses import replace
    from src.gimap.app.presentation.i18n import apply_language

    page = _page()
    try:
        assert page.curve_chip.text() == "" and page.curve_card.isHidden()  # no curve: the plot says what to do
        assert page.step_intro["curve"].isHidden() and page.residual_plot.empty_overlay.label.isHidden()
        assert page.step_intro["model"].text() == "Starting model, not set up yet"
        assert page.quality_label.text() == "No fit yet." and page.step_intro["results"].isHidden()
        assert page.open_curve(_curve_file(tmp_path, sigma=False))
        fitted = page._data().q.size  # (without σ the points I ≤ 0 cannot be fitted on ln I)
        assert page.step_rail.detail("curve") == f"{fitted} points in range"  # the file's name: on the chip
        assert page.curve_chip.text() == "sample_fit_input.dat" and "σ from the file" not in page.curve_info.text()
        assert not page.sigma_warning.isHidden() and page.sigma_warning.property("gimapRole") == "warning"
        card = page.sigma_warning.text().splitlines()  # what each method does without σ, and the points ln I lacks
        assert card[0].startswith("⚠ No σ in the file. Predict parameters: a relative σ of ")
        assert card[0].endswith("Refine and Search: ln I is fitted, every point weighted alike.")
        assert "weighted alike (ln I fitted)" not in card[0] and "were left out: without σ" in card[-1]
        assert card[1].startswith("⚠ Unit of q assumed: Å⁻¹ (not stated in the file).") and len(card) == 3
        assert "Predict parameters takes a relative σ" in page.sigma_warning.toolTip() and page.weighting_note.toolTip() == page.sigma_warning.toolTip()
        assert page.weighting_note.text().splitlines()[0] == "⚠ No σ in the file: every point weighted alike"  # Refine
        assert not page.weighting_note.isHidden()
        assert "Å⁻¹" in page.curve_card.toolTip() and "Å⁻¹" not in page.curve_info.text().splitlines()[0]
        assert page.range_min_spin.toolTip().startswith("Only the points inside the fitting range are fitted")
        apply_language("zh", [page])
        page.refresh_language()
        assert page.sigma_warning.text().startswith("⚠ 文件里没有 σ。预测参数：使用 ")
        assert "精修和搜索：拟合 ln I，每个点权重相同。" in page.sigma_warning.text()
        assert page.step_rail.detail("curve") == f"拟合范围内 {fitted} 个点"
        apply_language("en", [page])
        page.refresh_language()
        page.set_model(page.session.model.with_values({(0, "R"): 5.3, (0, "D"): 44.0}))
        assert page.step_intro["model"].isHidden()  # set up: the rail's “Sphere · n free” says the rest
        page.set_method("local")
        page.run_fit()
        _wait(page)
        result = page.session.result
        state = "converged" if result.converged else "not converged"
        assert page.step_rail.detail("fit") == f"var ln I {result.chi2_reduced:.3g} · {state}"
        assert page.status_label.text() == f"Fit finished: {state}."
        assert page.quality_label.text().startswith(f"var ln I {result.chi2_reduced:.3g} · {result.points} points")
        assert page.step_intro["results"].isHidden()
        row = page.model_editor.row((0, "R"))
        row.refresh({}, ((0, "R"),))  # as after a fit that stopped R at a bound of its range
        assert row.error.text() == "⚠ at a bound" and row.error.property("gimapRole") == "warning"
        assert row.error.toolTip().startswith("The fit stopped at a bound")
        page.session.result = replace(result, at_bounds=((0, "R"),), errors={})
        page.render_results()
        radius_error = page.parameters_table.item(page._row_paths.index((0, "R")), 2)
        assert radius_error.text() == "⚠ at a bound"
        assert "bound" in radius_error.toolTip()
        row.refresh({(0, "R"): 0.1}, ())
        assert row.error.text().startswith("± ") and row.error.property("gimapRole") == "muted"
    finally:
        apply_language("en", [page])
        page.dispose()


def test_the_range_and_the_halves_choose_the_points(tmp_path) -> None:
    page = _page()
    page.open_curve(_curve_file(tmp_path, signed=True), "mean")
    assert not page.side_combo.isHidden() and page.session.side == "mean"
    assert page._data().q.size == 240
    page.set_side("both")
    assert page._data().q.size == 480
    page.set_side("positive")
    assert page._data().q.size == 240
    page.set_range((0.5, 1.5))
    data = page._data()
    assert data.q.min() >= 0.5 and data.q.max() <= 1.5 and data.q.size < 240
    assert "in the fitting range" in page.curve_info.text()
    page._band_dragged(0.2, 1.0)  # dragging the band on the plot
    assert page.session.q_range == pytest.approx((0.2, 1.0))
    page.dispose()


def test_the_log_q_band_keeps_the_fitting_range_in_data_units(tmp_path) -> None:
    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        page.set_range((0.2, 1.5))
        selections = []
        page.plot.windowChanged.connect(lambda low, high: selections.append((low, high)))

        page.plot.log_x_check.setChecked(True)
        assert page.plot.x_window.getRegion() == pytest.approx(tuple(np.log10((0.2, 1.5))))
        assert page.session.q_range == pytest.approx((0.2, 1.5))
        assert selections == []

        page.plot.x_window.setRegion(tuple(np.log10((0.35, 1.2))))
        assert page.session.q_range == pytest.approx((0.35, 1.2))
        assert page.range_min_spin.value() == pytest.approx(0.35)
        assert page.range_max_spin.value() == pytest.approx(1.2)
        assert len(selections) == 1
        assert selections[0] == pytest.approx((0.35, 1.2))

        page.plot.log_x_check.setChecked(False)
        assert page.plot.x_window.getRegion() == pytest.approx((0.35, 1.2))
        assert page.session.q_range == pytest.approx((0.35, 1.2))
        assert len(selections) == 1
    finally:
        page.dispose()


def test_a_solution_from_analyze_becomes_the_model(tmp_path) -> None:
    page = _page()
    page.open_curve(_curve_file(tmp_path))
    row = dict(_analyze_solution(6.0), best_chi2_weighted=1.1)
    assert page.show_solution(row)
    model = page.session.model
    assert model.get((0, "R")).value == 6.0 and model.get((0, "sigma_R")).value == pytest.approx(0.15)
    assert "draws the same curve" in page.status_label.text()
    assert page.solutions_table.rowCount() == 1
    # Analyze's number is its fit's χ²ᵣ (mean r², no degrees-of-freedom correction), not a χ²ᵣ of this page.
    assert page.solutions_table.horizontalHeaderItem(4).text() == "χ²ᵣ"
    assert page.solutions_table.item(0, 4).text() == "1.1" and "χ²ᵣ" in page.solutions_table.item(0, 4).toolTip()
    page.dispose()


def test_a_solution_sent_with_log_normal_sizes_starts_from_the_same_sizes_and_is_refined(tmp_path) -> None:
    """Results ▸ Refine with Log-normal Sizes: the solution's sizes become a log-normal by number of the same mean and
    spread by number, and Refine runs at once; Undo brings the solution back."""
    from src.gimap.features.fitting.domain.fit_model import number_size
    from src.gimap.features.fitting.presentation.single.page import LOGNORMAL_START

    page = _page()
    try:
        page.open_curve(_curve_file(tmp_path))
        row = _analyze_solution(6.0)
        row["components"][0]["params"]["sigma_R"] = 0.5
        assert page.show_solution(dict(row, best_chi2_weighted=1.1))
        plain = page.session.model
        assert plain.components[0].law != "lognormal_median"
        mean, spread = number_size(plain.components[0])
        assert page.show_solution(dict(row, best_chi2_weighted=1.1, sizes="lognormal_median"))
        start = page.session.solutions[0].model.components[0]
        assert start.law == "lognormal_median"
        assert number_size(start) == pytest.approx((mean, spread), rel=1e-6)
        assert start.value("R") == pytest.approx(mean / (1 + spread**2) ** 0.5)
        assert page.fit_running() and page.status_label.text() == LOGNORMAL_START
        _wait(page)
        assert page.session.result is not None and page.session.model.components[0].law == "lognormal_median"
    finally:
        page.dispose()


def test_save_the_fit_the_plot_and_the_model_and_load_a_model(tmp_path, monkeypatch) -> None:
    from PyQt5.QtWidgets import QFileDialog

    page = _page()
    page.open_curve(_curve_file(tmp_path))
    page.run_fit()  # a curve that is not a GISAXS cut: Refine
    _wait(page)
    table = page.export_data_dialog(str(tmp_path / "fit.csv"))
    header = next(line for line in (tmp_path / "fit.csv").read_text(encoding="utf-8").splitlines()
                  if not line.startswith("#"))  # (after the # lines: source, model, columns, software)
    assert header.startswith("q_nm^-1,q_A^-1,I,sigma,model,residual")
    record = json.loads((tmp_path / "fit.json").read_text(encoding="utf-8"))
    assert record["model"]["spreads"] == "relative" and record["points"]["weighting"] == "sigma"
    assert table and "fit" in record and record["fit"]["method"] == "local"
    assert (tmp_path / "plot.png").exists() is False
    page.export_plot_dialog(str(tmp_path / "plot.png"))
    assert (tmp_path / "plot.png").stat().st_size > 5000
    page.save_model_dialog(str(tmp_path / "model.json"))
    saved = page.session.model
    page.set_model(FitModel((new_component("cylinder"),)))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(tmp_path / "model.json"), "")))
    page.load_model_dialog()
    assert page.session.model == saved
    page.dispose()


def test_predict_parameters_lists_solutions_and_puts_the_most_probable_in_the_model(tmp_path) -> None:
    page = _page()
    jobs = _predicting(page, lambda payload, *_rest: _solutions(payload, (6.0, 5.0, 7.0), (0.6, 0.3, 0.1)))
    page.open_curve(_curve_file(tmp_path))
    page.set_method("predict")
    assert page.fit_step_button.text() == "Predict parameters"
    page.run_fit()
    _wait(page)
    solutions = page.session.solutions
    assert [s.probability for s in solutions] == [0.6, 0.3, 0.1] and len(jobs.payloads) == 1
    assert page.session.model == solutions[0].model and page.method() == "local"  # next: refine it here
    assert page.solutions_table.rowCount() == len(solutions) and not page.solutions_table.isHidden()
    assert not page.solutions_table.isColumnHidden(5) and page.solutions_table.item(1, 5).text() == "0.30"
    best = solutions[0].model.components[0]
    assert best.family == "sphere" and number_size(best)[0] == pytest.approx(number_size(_truth().components[0])[0])
    page.solutions_table.selectRow(1)
    page.use_selected_solution()
    assert page.session.model == solutions[1].model
    page.dispose()


def test_in_the_window_analyze_sends_curves_here(tmp_path) -> None:
    from tests.test_fitting_presentation import _fitting_window

    app, window = _fitting_window()
    components = window.components
    path = _curve_file(tmp_path, signed=True)
    components._send_curve_to_fitting(path, "mean")
    app.processEvents()
    page = components.fitting_workspace.fit_page
    assert page.session.curve is not None and page.session.side == "mean"
    assert window.runtime.fitting.get_imported_file() == str(path)  # 1D Predict reads this curve
    window.close()


def test_the_page_comes_back_with_the_model_and_the_curve_of_last_time(tmp_path) -> None:
    from src.gimap.features.fitting.application.single_fit import model_to_dict
    from src.gimap.features.fitting.presentation.single.page import PREFERENCES_KEY

    page = _page()
    path = _curve_file(tmp_path, signed=True)
    page.open_curve(path, "positive")
    page.set_range((0.3, 1.2))
    mine = FitModel((new_component("vertical_cylinder", radius=3.0),))
    page.set_model(mine)
    stored = page.preferences.get(PREFERENCES_KEY, {})
    assert stored["curve"]["side"] == "positive" and stored["model"] == model_to_dict(mine)
    page.dispose()

    again = _page()
    again.preferences = page.preferences
    again._restore()
    for _ in range(5):
        QApplication.processEvents()
    assert again.session.model == mine and again.session.edited  # the person's model, not a starting guess
    assert again.session.curve is not None and again.session.side == "positive"
    assert again.session.q_range == pytest.approx((0.3, 1.2))
    again.dispose()


def test_a_fit_goes_stale_when_the_range_or_the_left_out_points_change(tmp_path) -> None:
    page = _page()
    page.open_curve(_curve_file(tmp_path))
    page.set_range((0.2, 1.9))
    page.set_method("local")
    page.run_fit()
    _wait(page)
    assert page.session.result_is_current() and page.step_rail.state("fit") == "ok"
    assert page.model_editor.row((0, "R")).error.text().startswith("± ")
    page.set_range((0.5, 1.5))  # a band drag: the result stays, but no longer holds
    assert page.session.result is not None and not page.session.result_is_current()
    assert "fitting range or the left-out points changed after this fit" in page.warnings_label.text()
    assert "model was changed" not in page.warnings_label.text()
    assert page.step_rail.state("fit") == "warn" and page.model_editor.row((0, "R")).error.text() == ""
    page.export_data_dialog(str(tmp_path / "stale.csv"))
    assert "fit" not in json.loads((tmp_path / "stale.json").read_text(encoding="utf-8"))
    page.set_range((0.2, 1.9))  # the range of the fit again
    assert page.session.result_is_current() and page.step_rail.state("fit") == "ok"
    assert "changed after this fit" not in page.warnings_label.text()
    assert page.model_editor.row((0, "R")).error.text().startswith("± ")
    full = page.session.all_points()
    page.exclude_button.setChecked(True)
    page._clicked(float(full.q[100]), float(full.intensity[100]))  # a point left out
    assert not page.session.result_is_current() and page.step_rail.state("fit") == "warn"
    assert "left-out points changed" in page.warnings_label.text()
    page.export_data_dialog(str(tmp_path / "left_out.csv"))
    assert "fit" not in json.loads((tmp_path / "left_out.json").read_text(encoding="utf-8"))
    page._clicked(float(full.q[100]), float(full.intensity[100]))  # taken back
    assert page.session.result_is_current() and page.step_rail.state("fit") == "ok"
    page.export_data_dialog(str(tmp_path / "current.csv"))
    assert "fit" in json.loads((tmp_path / "current.json").read_text(encoding="utf-8"))
    page.dispose()


def test_saves_report_errors_and_leave_no_table_without_its_record(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    from src.gimap.app.presentation.components.toast import visible_toasts

    page = _page()
    page.open_curve(_curve_file(tmp_path))

    def refused(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as patch:
        patch.setattr(np, "savetxt", refused)
        assert page.export_data_dialog(str(tmp_path / "a.csv")) is None  # no exception, so no error dialog
    assert page.status_label.text().startswith("Could not save:") and "Permission denied" in page.status_label.text()
    assert not (tmp_path / "a.csv").exists() and not (tmp_path / "a.json").exists()
    write_text = Path.write_text

    def no_record(self, *args, **kwargs):
        if ".json" in self.name:  # the record (also under its temporary name)
            raise PermissionError(13, "Permission denied", str(self))
        return write_text(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", no_record)
        assert page.export_data_dialog(str(tmp_path / "b.csv")) is None
        assert page.save_model_dialog(str(tmp_path / "model.json")) is None
    assert not (tmp_path / "b.csv").exists() and not (tmp_path / "b.json").exists()  # the table went with its record
    assert page.status_label.text().startswith("Could not save:")
    assert page.export_plot_dialog(str(tmp_path / "missing" / "plot.png")) is None  # no folder is made
    assert page.status_label.text().startswith("Could not save:") and "Saved" not in page.status_label.text()
    assert page.export_data_dialog(str(tmp_path / "ok.csv")) == str(tmp_path / "ok.csv")
    assert (tmp_path / "ok.csv").exists() and (tmp_path / "ok.json").exists()
    saved = [toast for toast in visible_toasts(page.window()) if toast.text().startswith("Saved ok.csv")]
    assert saved and saved[0].action_button is not None and saved[0].action_button.text() == "Open Folder"
    pair = {name: (tmp_path / name).read_bytes() for name in ("ok.csv", "ok.json")}
    page.set_range((0.5, 1.5))  # a new table, over the earlier pair
    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", no_record)
        assert page.export_data_dialog(str(tmp_path / "ok.csv")) is None
    assert {name: (tmp_path / name).read_bytes() for name in pair} == pair  # the earlier pair as it was
    replace = os.replace

    def record_in_use(source, target):
        if str(target).endswith(".json"):
            raise PermissionError(13, "The file is in use", str(target))
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", record_in_use)  # the table takes its name, then the record cannot
        assert page.export_data_dialog(str(tmp_path / "ok.csv")) is None
        assert page.export_data_dialog(str(tmp_path / "new.csv")) is None
    assert {name: (tmp_path / name).read_bytes() for name in pair} == pair  # the earlier table is back
    assert not (tmp_path / "new.csv").exists() and not (tmp_path / "new.json").exists()
    left = sorted(path.name for path in tmp_path.iterdir() if path.suffix in (".part", ".old"))
    assert left == []  # no temporary file stays behind
    page.dispose()


def test_same_named_curves_distinguish_the_source_and_the_starting_model(tmp_path, monkeypatch):
    (tmp_path / "A").mkdir()
    (tmp_path / "B").mkdir()
    a, b = [_curve_file(tmp_path / name, name="cut.dat") for name in ("A", "B")]
    page = _page()
    try:
        assert page.open_curve(a)
        page.set_method("local")
        page.run_fit()
        _wait(page)
        assert page.session.result_is_current()
        assert page.open_curve(b)
        assert page.curve_chip.text() == "B/cut.dat · Starting model from A/cut.dat"
        assert page.curve_chip.toolTip().endswith(str(b))
        assert page.session.result is None and not page.session.solutions
        assert page.quality_label.text() == "No fit yet."
        saved = []
        monkeypatch.setattr(page, "_save_path", lambda title, name, filters: saved.append(name))
        page.export_data_dialog()
        assert saved == ["B_cut_fit.csv"]
        page.run_fit()
        _wait(page)
        assert page.session.result_is_current() and page.curve_chip.text() == "B/cut.dat"
        assert page.open_curve(a)
        assert page.curve_chip.text() == "A/cut.dat · Starting model from B/cut.dat"
        assert page.session.curve.name == "cut.dat"
    finally:
        page.dispose()


def test_a_fit_that_ends_after_another_curve_was_opened_is_not_kept(tmp_path) -> None:
    first = _curve_file(tmp_path, name="a_fit_input.dat")
    q, intensity, sigma = np.loadtxt(first, unpack=True)
    second = tmp_path / "b_fit_input.dat"
    np.savetxt(second, np.column_stack([q, intensity * 7.0 + 50, sigma * 3]))  # another curve, the same q
    page = _page()
    page.open_curve(first)
    page.set_method("global")
    page.run_fit()
    assert page.fit_running()
    page.open_curve(second)  # Open Curve, Send to Fitting, a unit change … while the fit runs
    _wait(page)
    assert not page.fit_running() and page.session.curve.name == "b_fit_input.dat"
    assert page.session.result is None and not page.session.result_is_current()  # a's fit is not b's
    assert page.step_rail.state("fit") == "pending" and page.step_rail.state("results") == "pending"
    assert "fit of a_fit_input.dat ended after another curve was opened" in page.status_label.text()
    page.export_data_dialog(str(tmp_path / "b.csv"))
    assert "fit" not in json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    page.dispose()

    page = _page()
    _predicting(page, (5.0, 6.0, 7.0))
    page.open_curve(first)
    page.set_method("predict")
    page.run_fit()
    page.open_curve(second)
    model = page.session.model
    _wait(page)
    assert page.session.solutions == [] and page.session.model == model  # a's solutions, χ² on a's points
    assert page.step_rail.state("fit") == "pending" and not page.solutions_table.isVisibleTo(page)
    page.dispose()


def test_predict_parameters_shows_on_the_rail_and_its_row_is_selected(tmp_path) -> None:
    page = _page()
    _predicting(page, (6.0, 5.5, 6.5, 5.0, 7.0))
    page.open_curve(_curve_file(tmp_path))

    def cells(name: str) -> tuple:
        table = page.parameters_table
        line = next(line for line in range(table.rowCount()) if table.item(line, 0).text() == name)
        return table.item(line, 1).text(), table.item(line, 2).text()

    assert cells("R")[0].endswith(" nm")  # before any fit: the unit in the value column
    page.set_method("predict")
    page.run_fit()
    _wait(page)
    solutions = page.session.solutions
    assert len(solutions) == 5 and page.session.result is None
    assert page.step_rail.state("fit") == "ok" and page.step_rail.state("results") == "ok"
    # (ordered by probability: "best" beside χ²ᵣ read as the lowest χ²ᵣ)
    assert page.step_rail.detail("fit").startswith("5 solutions · most probable Sphere #1 · χ²ᵣ")  # one composition
    assert page.step_rail.detail("results") == "5 solutions to compare"
    assert page.solutions_table.horizontalHeaderItem(4).text() == "χ²ᵣ"
    best = next(line for line, item in enumerate(solutions) if item.model == page.session.model)
    assert page.solutions_table.currentRow() == best and page.use_solution_button.isEnabled()
    page.run_fit()  # Refine the chosen solution
    _wait(page)
    value, error = cells("R")
    assert value.endswith(" nm") and error.startswith("± ") and not error.endswith("nm")
    page.dispose()


def test_the_page_has_no_open_shortcut_of_its_own_and_short_residual_labels(tmp_path) -> None:
    from pathlib import Path

    from PyQt5.QtWidgets import QShortcut

    from src.gimap.features.fitting.presentation.single import page as page_module

    assert "Ctrl+O" not in Path(page_module.__file__).read_text(encoding="utf-8")  # File ▸ Open Data does it
    page = _page()
    keys = {shortcut.key().toString() for shortcut in page.findChildren(QShortcut)}
    assert {"Ctrl+Z", "Ctrl+Y", "Ctrl+Return"} <= keys and "Ctrl+O" not in keys
    page.open_curve(_curve_file(tmp_path))
    assert page.residual_plot.figure_state()["y_label"] == "Δ/σ" and "(I − model)/σ" in page.residual_plot.toolTip()
    page.open_curve(_curve_file(tmp_path, sigma=False, name="no_sigma_fit_input.dat"))
    assert page.residual_plot.figure_state()["y_label"] == "Δ ln I" and "ln(I / model)" in page.residual_plot.toolTip()
    assert page.add_component_button.text() == "Add Particle"
    assert page.model_editor.row(("globals", "res_width")).name.text() == "Tail w (nm⁻¹)"
    page.dispose()


def test_a_parameter_name_is_translated_and_its_unit_kept() -> None:
    from src.gimap.app.presentation.i18n import translator
    from src.gimap.features.fitting.presentation.single.model_editor import FitModelEditor

    _app()
    state = translator()
    language, state.language = state.language, "zh"
    try:
        editor = FitModelEditor()
        editor.set_model(_truth())
        assert editor.row(("globals", "res_width")).name.text() == "尾 w (nm⁻¹)"
    finally:
        state.language = language


def test_points_are_left_out_by_a_click_or_a_box_and_taken_back(tmp_path) -> None:
    page = _page()
    page.open_curve(_curve_file(tmp_path))
    full = page.session.all_points()
    page.exclude_button.setChecked(True)
    target = full.q[100]
    page._clicked(float(target), float(full.intensity[100]))  # a click on a point
    assert page._data().q.size == 239 and page.left_out() == 1 and not page.excluded_row.isHidden()
    assert page.excluded_label.text().endswith(": 1")
    page._clicked(float(target), float(full.intensity[100]))  # again: back in
    assert page._data().q.size == 240 and page.excluded_row.isHidden()
    from PyQt5.QtCore import QRectF

    xs, ys = page._shown(full.q[10:20], full.intensity[10:20])
    page._exclude_box(QRectF(float(xs.min()) - 1e-9, float(ys.min()) - 1e-9,
                             float(xs.max() - xs.min()) + 2e-9, float(ys.max() - ys.min()) + 2e-9))
    assert page.left_out() >= 10 and page._data().q.size <= 230
    page.export_data_dialog(str(tmp_path / "fit.csv"))
    record = json.loads((tmp_path / "fit.json").read_text(encoding="utf-8"))
    assert len(record["points"]["left_out_q_nm^-1"]) == page.left_out()
    page.include_all()
    assert page._data().q.size == 240 and page.left_out() == 0
    page.dispose()


def test_the_methods_that_take_one_curve_go_over_to_the_mean_when_both_halves_are_chosen(tmp_path) -> None:
    """Analyze sends a cut with both halves on |q| by default: Predict parameters takes one measurement per |q|. The
    page goes over to the mean of the halves and says so — what it shows, the points a result is of and the record of
    an export are then the points that were fitted. Refine and Search fit both halves, as they did."""
    from src.gimap.app.presentation.components.toast import visible_toasts
    from src.gimap.features.fitting.application.single_fit import BOTH_USES_MEAN, prepare_curve, residuals

    def said() -> int:
        return len([line for line in page.log_view.toPlainText().splitlines() if line.endswith(BOTH_USES_MEAN)])

    page = _page()
    jobs = _predicting(page, (5.5, 6.0, 6.5))
    page.open_curve(_curve_file(tmp_path, signed=True), "both_abs")
    assert page.session.side == "both" and page._data().q.size == 480
    assert page.recommended_method() == "predict" == page.method()  # a GISAXS cut not fitted yet
    page.run_fit()
    assert any(toast.text() == BOTH_USES_MEAN for toast in visible_toasts(page.window()))  # said as the run starts
    _wait(page)
    asked = [np.asarray(payload["q"], dtype=float) for payload in jobs.payloads]
    assert len(asked) == 1 and np.allclose(asked[0], Q_NM)  # one measurement per |q|: the 240 points of the mean
    assert page.session.solutions and "The fit failed" not in page.log_view.toPlainText()
    assert said() == 1  # (and kept in the log: a warning about the fit can take the toast's place)
    assert "Predict parameters: 240 points" in page.log_view.toPlainText()
    # The page is on the mean now, and shows it: the points drawn and the points the χ² is of are the fitted ones.
    assert page.session.side == "mean" and page.side_combo.currentData() == "mean" and page._data().q.size == 240
    assert page.session.solutions_are_current() and page.session.solutions_selection[0] == "mean"
    shown = {str(item[0]): len(item[1]) for item in page.plot._source}
    assert shown["measured"] == 240
    mean = prepare_curve(page.session.curve, "mean")
    best = page.session.solutions[0]
    free = sum(1 for _path, parameter in best.model.parameters() if parameter.free)
    on_the_page = residuals(best.model, page._data())
    assert best.chi2 == pytest.approx(float(on_the_page @ on_the_page) / (240 - free))
    # A record written now says the mean (the q < 0 half is 2 % higher: both halves would be other points).
    assert page.export_data_dialog(tmp_path / "predicted.csv")
    record = json.loads((tmp_path / "predicted.json").read_text(encoding="utf-8"))
    assert record["points"]["side"] == record["points"]["halves_used"] == "mean" and record["points"]["count"] == 240
    lines = (tmp_path / "predicted.csv").read_text(encoding="utf-8").splitlines()
    assert len([line for line in lines if line and not line.startswith("#")]) - 1 == 240  # (minus the names)

    # Within a fitting range: the same, on the points of the mean inside it.
    page.set_side("both")
    page.set_method("predict")
    page.set_range((0.3, 1.2))
    assert page._data().q.size == 2 * int(((mean.q >= 0.3) & (mean.q <= 1.2)).sum())
    page.run_fit("predict")
    _wait(page)
    data = np.asarray(jobs.payloads[-1]["q"], dtype=float)
    assert np.all(np.diff(data) > 0) and data.min() >= 0.3 and data.max() <= 1.2
    assert np.allclose(data, mean.q[(mean.q >= 0.3) & (mean.q <= 1.2)])
    assert page.session.side == "mean" and np.array_equal(page._data().q, data)
    assert page.session.solutions_selection[0] == "mean"  # the selection the solutions are of
    page.set_range(None)
    assert said() == 2

    # Refine fits both halves on |q|, and nothing is said about a mean.
    page.set_side("both")
    page.set_method("local")
    page.run_fit()
    _wait(page)
    assert page.session.result is not None and page.session.result.points == 480 and page.session.side == "both"
    assert said() == 2
    assert "Both halves on |q|" in page.quality_label.text()
    # With one half or the mean chosen, Predict takes those points and has nothing to say.
    page.set_side("negative")
    page.set_method("predict")
    page.run_fit()
    _wait(page)
    assert len(jobs.payloads) == 3 and len(jobs.payloads[2]["q"]) == 240 and page.session.side == "negative"
    assert said() == 2
    page.dispose()


def test_the_sentence_about_both_halves_is_said_in_chinese(tmp_path) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.fitting.application.single_fit import BOTH_USES_MEAN

    page = _page()
    _predicting(page, [])
    try:
        apply_language("zh", [page])
        page.open_curve(_curve_file(tmp_path, signed=True), "both_abs")
        page.set_method("predict")
        page.run_fit()
        said = [line for line in page.log_view.toPlainText().splitlines() if "两半取平均" in line]
        assert said and BOTH_USES_MEAN not in page.log_view.toPlainText()
        _wait(page)
    finally:
        apply_language("en", [page])
        page.dispose()


# -- the halves as the plot shows them, and points left out by their names ---------------------------------

def test_both_halves_on_q_are_drawn_each_in_its_own_colour(tmp_path) -> None:
    """Analyze's default sends “both halves on |qy| (two colours)”: here too the halves are told apart."""
    from src.gimap.features.fitting.presentation.single.points import DATA_COLOR, SECOND_HALF_COLOR

    page = _page()
    page.open_curve(_curve_file(tmp_path, signed=True), "both_abs")
    assert page.session.side == "both" and page._data().q.size == 480  # fitted together, as before
    state = page.plot.figure_state()
    names = [name for name, _x, _y in state["curves"]]
    assert names[:2] == ["measured (+q)", "measured (−q)"] and "measured" not in names
    assert state["colors"][:2] == [DATA_COLOR, SECOND_HALF_COLOR] and DATA_COLOR != SECOND_HALF_COLOR
    positive, negative = state["curves"][0], state["curves"][1]
    assert positive[1].size == negative[1].size == 240 and np.allclose(positive[1], negative[1])  # on the same |q|
    assert np.median(negative[2] / positive[2]) == pytest.approx(1.02, abs=0.005)  # the q < 0 half of the file
    page.set_range((0.5, 1.5))
    state = page.plot.figure_state()
    shown = {name: x for name, x, _y in state["curves"]}
    assert shown["measured (+q)"].min() >= 0.5 and shown["measured (−q)"].max() <= 1.5
    assert shown["measured (+q)"].size + shown["measured (−q)"].size == page._data().q.size
    for side in ("mean", "positive", "negative"):  # one curve: one series, as before
        page.set_side(side)
        names = [name for name, _x, _y in page.plot.figure_state()["curves"]]
        assert "measured" in names and not any(name.startswith("measured (") for name in names)
    page.dispose()


def test_a_half_sent_with_a_curve_of_one_side_is_not_kept_for_it(tmp_path) -> None:
    """Analyze's Halves is “qy < 0 half” and an I(q) with one side is sent: there is no half to choose, and the
    choice that stays hidden must not be handed on (to a series, to the record) as if it had been made."""
    page = _page()
    assert page.open_curve(_curve_file(tmp_path), "negative")
    assert page.side_combo.isHidden() and page.session.side == "mean" and page._data().q.size == 240
    assert page.project_state()["curve"]["side"] == "mean"
    assert page.open_curve(_curve_file(tmp_path, signed=True, name="cut_fit_input.dat"), "negative")
    assert not page.side_combo.isHidden() and page.session.side == "negative"  # a cut: as it was sent
    page.dispose()


def test_points_left_out_by_name_are_marked_and_counted_as_the_fit_takes_them(tmp_path) -> None:
    """The names of left-out points are their |q| to nine digits; another frame of a series has the same
    detector columns at a q that differs in the last digits. The fit leaves those points out (the nearest
    within half a step): the plot and the count must say the same."""
    from src.gimap.features.fitting.application.single_fit import point_key

    page = _page()
    page.open_curve(_curve_file(tmp_path))
    points = page.session.all_points()
    names = {point_key(points.q[index] * (1.0 + 2e-7)) for index in (50, 51, 52)}  # as named on another frame
    assert not any(point_key(value) in names for value in points.q)  # no point has exactly these names
    page.session.excluded = set(names)
    page._exclusions_changed()
    assert page._data().q.size == 237  # the fit leaves the three points out
    state = page.plot.figure_state()
    crossed = {name: x for name, x, _y in state["curves"]}["left out"]
    assert crossed.size == 3 and np.allclose(sorted(crossed), points.q[[50, 51, 52]])
    assert page.left_out() == 3 and page.excluded_label.text() == "Points left out of the fit: 3"
    page.dispose()


def test_the_fit_details_window_comes_back_after_escape() -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    page = _page()
    try:
        page.fit_notes_button.click()
        assert page.fit_notes_dialog.isVisible()
        QTest.keyClick(page.fit_notes_dialog, Qt.Key_Escape)
        assert not page.fit_notes_dialog.isVisible()
        page.fit_notes_button.click()  # the same button opens it again, in front
        assert page.fit_notes_dialog.isVisible()
    finally:
        page.fit_notes_dialog.hide()
        page.dispose()


def test_a_new_fit_closes_the_advice_of_the_last_one(tmp_path) -> None:
    from src.gimap.app.presentation.components import visible_toasts

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        poor = _sphere(2.0).with_parameter((0, "R"), free=False)  # a radius far off: a poor fit and its advice
        page.set_model(poor)
        page.run_fit("local")
        _wait(page)
        advice = page._outcome
        assert advice is not None and advice in visible_toasts(page.window())
        page.set_model(_truth())
        page.run_fit("local")  # a warning lasts 10 s; the next result must not stand beside it
        assert advice not in visible_toasts(page.window())
        _wait(page)
    finally:
        page.dispose()


def test_a_typed_value_or_a_changed_particle_drops_the_last_fit_s_bound_flag() -> None:
    from dataclasses import replace

    from src.gimap.features.fitting.presentation.single.model_editor import FitModelEditor

    _app()
    editor = FitModelEditor()
    try:
        bounds = ((0, "sigma_R"), ("globals", "background"))
        editor.set_model(_truth(), {}, bounds)
        assert "at a bound" in editor.row((0, "sigma_R")).error.text()
        editor.change((0, "sigma_R"), value=0.12)  # typed: not the fit's value any more
        assert editor.row((0, "sigma_R")).error.text() == ""
        assert "at a bound" in editor.row(("globals", "background")).error.text()  # (untouched: still the fit's)
        component = editor.model.components[0]
        editor._replace_component(0, replace(component, coupling="da"))
        assert "at a bound" not in editor.row(("globals", "background")).error.text()
    finally:
        editor.deleteLater()

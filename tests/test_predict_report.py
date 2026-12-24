"""Reporting of existing Predict results without changing the fit or its reported intervals."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.fitting.application import solution_export
from src.gimap.features.fitting.domain import fit_model as fm
from src.gimap.features.fitting.domain.posterior import refine, reporting
from src.gimap.features.fitting.presentation.single import predict_texts, project
from src.gimap.features.fitting.presentation.single.session import Solution
from src.gimap.shared import fit_names


def test_grazing_limits_depend_on_data_level_and_shape():
    sphere = fm.FitModel((fm.new_component("sphere", radius=1),))
    flags = reporting.grazing_flags
    assert flags(sphere, 1.2, 1, True) == []
    assert flags(sphere, 1.3, 1, True) == ["qzR_cov:R_1"]
    assert flags(sphere, 2, 2, True) == ["qzR_cov:R_1"]
    assert flags(sphere, 2.01, 2, True) == ["qzR_cov:R_1", "qzR_fail:R_1"]
    for family in ("sphere", "cylinder"):
        model = fm.FitModel((fm.new_component(family, radius=1, heights=False),))
        assert flags(model, 1.7, 3) == []
        assert flags(model, 1.71, 3) == ["qzR_cov:R_1"]
    assert flags(sphere, 1.3, 2, False) == []
    assert refine.interface_flags(sphere, 1.71) == ["qzR:R_1"]
    for qz in (None, 0, np.nan):
        assert flags(sphere, qz, 1, True) == []


@pytest.mark.parametrize("family", ["vertical_cylinder", "cylinder"])
def test_shape_warning_and_numbering(family):
    model = fm.FitModel((fm.new_component(family, radius=2, heights=True), fm.new_component("sphere", radius=1)))
    for aspect in (0.8, 1.25):
        m = model.with_parameter((0, "h"), value=4 * aspect)
        flags = reporting.grazing_flags(m, 0.7, 1, True)
        assert "cyl_sphere:R_2" in flags
        assert ("qzR_cov:R_2" in flags) == (family == "cylinder")
        assert reporting.grazing_flags(m, 0.6, 1, True) == []
        assert fit_names.clean_flags(flags, {"Int_2": 0}) == ("absent:2",)
    for height in (3.19, 5.01):
        m = model.with_parameter((0, "h"), value=height)
        assert "cyl_sphere:R_2" not in reporting.grazing_flags(m, 0.7, 1, True)
    upright = fm.FitModel((fm.new_component("vertical_cylinder", radius=2),))
    assert reporting.grazing_flags(upright, 1, 2) == []
    assert reporting.grazing_flags(upright, 1, 2, known_heights={"1": 4}) == ["cyl_sphere:R_1"]


@pytest.mark.parametrize("level", [2, 3, 4])
def test_high_qz_upright_shape_warning_is_independent_of_height(level):
    model = fm.FitModel((fm.new_component("vertical_cylinder", radius=3),
                         fm.new_component("vertical_cylinder", radius=2)))
    assert reporting.grazing_flags(model, 1, level) == ["cyl_sphere:R_2"]
    for heights in (None, {"1": 4, "2": 20}):
        assert reporting.grazing_flags(model, 1.01, level, known_heights=heights) == ["cyl_sphere:R_1", "cyl_sphere:R_2"]
    assert reporting.grazing_flags(model, 1.01, 1) == []


def test_level_four_high_qz_warns_only_about_the_fitted_upright_shape():
    model = fm.FitModel((fm.new_component("vertical_cylinder", radius=3),
                         fm.new_component("sphere", radius=2.5),
                         fm.new_component("cylinder", radius=3.5))).with_parameter((2, "h"), value=21)
    for reflected_beam in (False, True):
        assert reporting.grazing_flags(model, 2 / 3, 4, reflected_beam) == []
        assert reporting.grazing_flags(model, 1.0, 4, reflected_beam) == ["cyl_sphere:R_2"]


def test_reflection_phase_summary_respects_the_branch_of_the_fit():
    from src.gimap.features.fitting.domain.posterior import encoding as E

    angle = np.deg2rad([178, 179, -179, -178])
    samples = np.zeros((4, E.DIMS))
    samples[:, E.REFLECTION.start] = .8 * np.cos(angle)
    samples[:, E.REFLECTION.start + 1] = .8 * np.sin(angle)
    local = SimpleNamespace(samples=samples, tempered=lambda ess: np.full(4, .25))
    quantiles = reporting.reflection_quantiles(local, np.pi, 50)
    assert quantiles["refl_amp"]["median"] == pytest.approx(.8)
    assert quantiles["refl_phase"]["median"] == pytest.approx(np.pi)
    assert quantiles["refl_phase"]["high68"] - quantiles["refl_phase"]["low68"] < .08


@pytest.mark.parametrize("n,warning", [(79, fit_names.SPARSE_SAMPLING), (80, None), (397, None),
                                       (400, None), (401, fit_names.DENSE_SAMPLING)])
def test_sampling_notice_uses_the_fitted_count_and_local_peak_spacing(n, warning):
    q = np.geomspace(.02, 2, n)
    peak = n // 2
    d = reporting.density_record(q, -(q - q[peak])**2)
    spacing = (q[peak + 1] - q[peak - 1]) / 2
    assert d["point_count"] == n and d["points_per_decade"] == n / 2
    assert d["validation_points_per_decade"] == 198.5
    assert d["peak_q_nm_inv"] == q[peak] and d["peak_spacing_nm_inv"] == pytest.approx(spacing)
    assert d["density_notice"] == (warning is not None)
    lines = fit_names.diagnostic_lines(d)
    assert lines[:2] == [(fit_names.DENSITY_NOTICE, {"count": n}), (fit_names.PEAK_SPACING, {
        "peak": f"{q[peak]:.4g}", "spacing": f"{spacing:.4g}", "ratio": f"{spacing / .005:.3g}"})]
    assert lines[2:] == ([(warning, {})] if warning else [])


def test_spacing_at_window_edges_and_legacy_record():
    q = np.linspace(.02, 2., 397)
    for y in (q, -q):
        assert reporting.density_record(q, y)["peak_spacing_nm_inv"] == pytest.approx(.005)
    d = reporting.density_record(np.array([.1, .2, .2, .3]), [1, 2, 3, 1])
    assert d["point_count"] == 4 and d["peak_spacing_nm_inv"] == pytest.approx(.1)
    assert fit_names.diagnostic_lines({"point_count": 150, "points_per_decade": 75, "density_notice": True}) == [
        (fit_names.DENSITY_NOTICE, {"count": 150})]


def test_bootstrap_keeps_each_proposals_allocation_in_the_composition_integral():
    weights = np.linspace(0.1, 1.9, 24)
    groups = [0, 0, 2]
    results = [SimpleNamespace(index=c) for c in groups]
    locals_ = [SimpleNamespace(log_weights=np.log(weights) + 900, log_evidence=900. + np.log(share),
                               trace=SimpleNamespace(round_sizes=(8, 16))) for share in (.5, .5, 1.)]
    pools = {c: SimpleNamespace(log_evidence=900., ess=24., locals=[v for j, v in zip(groups, locals_) if j == c],
                                log_weights=np.tile(np.log(weights) + 900, groups.count(c))) for c in set(groups)}
    records = reporting.comparison_diagnostics(results, locals_, pools, False, {0: .5, 2: .5})
    rng = np.random.default_rng(reporting.BOOTSTRAP_SEED)
    draws = np.array([(rng.choice(weights[:8], (200, 8)).sum(axis=1)
                       + rng.choice(weights[8:], (200, 16)).sum(axis=1)) / 24 for _ in groups])
    first = draws[:2].mean(axis=0)
    expected = np.quantile(first / (first + draws[2]), [0.16, 0.84])
    for record in records[:2]:
        assert record["composition_probability_mc68"] == pytest.approx(expected)
    assert records[0]["log_evidence_mc_error"] == pytest.approx(np.std(np.log(draws[0]), ddof=1))
    assert records == reporting.comparison_diagnostics(results, locals_, pools, False, {0: .5, 2: .5})
    results[0] = SimpleNamespace(index=0, log_weights=np.zeros(24), log_evidence=0.)
    locals_[0] = None
    fallbacks = reporting.comparison_diagnostics(results, locals_, pools, True, {0: .8, 2: .2})
    assert fallbacks[0]["log_evidence_mc_error"] == 0 and fallbacks[0]["log_evidence_source"] == "network"
    assert all("composition_probability_mc68" not in r and r["compared_by"] == "bic" for r in fallbacks)


def test_bic_record_csv_project_and_report_preserve_separate_estimates(tmp_path):
    from src.gimap.features.fitting.application import fit_report
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        model = fm.FitModel((fm.new_component("sphere", radius=4),))
        raw = {"median": 5., "low68": 4.5, "high68": 6., "low95": 4.1, "high95": 7.}
        solution = Solution(model, 1.2, "Predict parameters · sphere", probability=.7, ess=25,
                            flags=("bic", "qzR_cov:R_1"), intervals=(("R_1", (4, 4, 3, 5, 2, 6, 1)),),
                            posterior_summary={"R_1": raw}, diagnostics={"compared_by": "bic", "interval_kind": "bic",
                                "posterior_kind": "tempered", **reporting.density_record(np.linspace(.1, 1, 20), np.arange(20))})
        page.session.solutions = [solution]
        page.session.solutions_selection = page.session.selection()
        page.set_model(model)
        page.render_results()
        assert page.parameters_table.horizontalHeaderItem(3).text() == "posterior\nmedian"
        # which of the two numbers to report, in the headers' tooltips; and which radius, beside the size averages
        assert "Report it with its 68 % interval" in page.parameters_table.horizontalHeaderItem(1).toolTip()
        assert "report the interval" in page.parameters_table.horizontalHeaderItem(3).toolTip()
        assert page._size_lines()[1].startswith("Which radius to report: R of the table, the mean by number,")
        row = page._row_paths.index((0, "R"))
        assert page.parameters_table.item(row, 3).text() == "5.00"
        assert "5.00 [4.50, 6.00]" in page.parameters_table.item(row, 3).toolTip()
        for flag in ("qzR_cov:R_1", "qzR_fail:R_1", "cyl_sphere:R_1"):
            page.session.solutions = [replace(solution, flags=("bic", flag))]
            page.render_results()
            assert "Needs attention" in page.quality_label.text()
        page.session.solutions = [solution]
        page.render_results()
        assert page.solutions_table.horizontalHeaderItem(5).text() == "BIC weight"
        assert "BIC weight" in predict_texts.probability_line(solution, [solution])
        record = solution_export.solution_record(solution, 1, "sphere", True)
        assert record["bic_weight"] == .7 and "probability" not in record and record["ess"] == 25
        param = next(p for p in record["parameters"] if p["name"] == "R")
        assert (param["least_squares_value"], param["posterior_median"], param["posterior_low68"]) == (4, 5, 4.5)
        assert param["posterior_high95"] == 7 and param["reported_interval_kind"] == "bic"
        assert fit_names.reported_interval_kind(("bic",), None, "tempered") == "tempered"
        assert fit_names.reported_interval_kind(("bic",), None) == "network_proposal"
        old = replace(solution, posterior_summary={}, diagnostics={}, flags=(), intervals=(("R_1", (4, 5, 4, 6, 3, 7, 1)),))
        assert solution_export.posterior_by_path(old)[(0, "R")] == {"median": 5}
        assert not solution_export.posterior_by_path(replace(old, flags=("bic",)))
        columns, rows = solution_export.solutions_table([solution], model)
        assert "probability" not in columns and "bic_weight" in columns and len(columns) == len(rows[0])
        assert project.solution_from_dict(project.solution_to_dict(solution)) == solution
        for fmt in fit_report.FORMATS:
            report = page._report_text(fmt)
            assert "BIC weight 0.7" in report and "Posterior median" in report
            assert "20 fitted points" in report and "0.005 nm⁻¹" in report and "9.47 times" in report
    finally:
        page.dispose()


def test_automatic_report_uses_each_estimates_own_interval():
    from src.gimap.features.assistant.application.gisaxs_report import _posterior_rows

    solution = {
        "least_squares_values": {"R_1": 4.0},
        "intervals": {"R_1": {"low68": 3, "high68": 5}},
        "posterior_summary": {"R_1": {"median": 5, "low68": 4.5, "high68": 6}},
    }
    assert _posterior_rows(solution)[-1] == "| R_1 | 4.0 | 5.00 | 4.50–6.00 |"
    assert "not converged" not in _posterior_rows(solution)[1]
    # a sampling that did not converge (compared by BIC): its median and interval columns say they are rough
    assert _posterior_rows(dict(solution, flags=["bic"]))[1] == (
        "| parameter | least-squares value | posterior median (sampling not converged: rough) | posterior 68 % "
        "(sampling not converged: rough) |")
    assert "(few effective samples: rough)" in _posterior_rows(dict(solution, flags=["low_ess"]))[1]


def test_guided_solution_maps_global_and_derived_intervals_to_the_displayed_parameter():
    from src.gimap.features.assistant.application.gisaxs_choice import component_number
    from src.gimap.features.assistant.presentation.guided_details import _parameter_text

    scale = np.sqrt(2 * np.pi)
    solution = {
        "components": [{"sigma_D": 0.1235}],
        "globals": {"sigma_Res": 0.056789112, "nu_Res": 2.125379, "q_resolution": 0.00126789},
        "least_squares_values": {"sigma_nn_1": 0.123456789 * scale},
        "intervals": {
            "sigma_nn_1": {"low68": 0.123445 * scale, "high68": 0.123465 * scale},
            "tail_width": {"low68": 0.05666, "high68": 0.05698},
            "tail_exponent": {"low68": 2.1231, "high68": 2.1291},
            "q_resolution": {"low68": 0.00120, "high68": 0.00136},
        },
    }
    assert component_number(solution, "sigma_D", 0) == "0.123457"
    assert _parameter_text(solution, "sigma_D", "", 0) == "0.123457 (68 %: 0.123445–0.123465)"
    assert _parameter_text(solution, "sigma_Res", "nm⁻¹") == "0.05679 nm⁻¹ (68 %: 0.05666–0.05698)"
    assert _parameter_text(solution, "nu_Res", "") == "2.1254 (68 %: 2.1231–2.1291)"
    assert _parameter_text(solution, "q_resolution", "nm⁻¹") == "0.001268 nm⁻¹ (68 %: 0.001200–0.001360)"


def test_a_value_the_curve_says_little_about_keeps_its_digits_and_says_what_to_do(tmp_path):
    """A Predict value whose 68 % interval spans most of its range: the value Model holds (not ``0.0e+4``), its ±
    marked, and the tooltip naming the next step."""
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        model = fm.FitModel((fm.new_component("sphere", radius=4),))
        solution = Solution(model, 1.2, "Predict parameters · sphere", probability=1.,
                            flags=("unconstrained:R_1",), intervals=(("R_1", (4, 4, 1, 22000, .5, 40000, None)),))
        page.session.solutions = [solution]
        page.session.solutions_selection = page.session.selection()
        page.set_model(model)
        page.render_results()
        row = page._row_paths.index((0, "R"))
        assert page.parameters_table.item(row, 1).text() == "4.0 nm"
        assert page.parameters_table.item(row, 2).text() == "+2.2e+4 / −3.0 ⚠"  # (lopsided: both sides)
        tip = page.parameters_table.item(row, 2).toolTip()
        assert tip.startswith("The curve says little about R") and "Next: fix it" in tip and "[1.0, 2.2e+4]" in tip
        assert solution_export.unconstrained_paths(solution) == {(0, "R")}
        page.session.solutions = [replace(solution, flags=())]
        page.render_results()
        assert page.parameters_table.item(row, 2).text() == "+2.2e+4 / −3.0"
    finally:
        page.dispose()


def test_a_predicted_value_on_a_bound_is_marked_beside_it_and_a_distance_without_order_is_not_determined(tmp_path):
    """A value of Predict parameters that ended on a bound of its range: its ± is marked and the tooltip says what to
    do, as after Refine; D whose population's σnn/D ended at its upper limit is not determined, its number after."""
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        component = fm.new_component("sphere", radius=5.5, distance=222.0)
        sigma_nn = component.params["sigma_nn"]
        component = replace(component, params={**component.params, "sigma_nn": replace(sigma_nn, value=sigma_nn.upper)})
        model = fm.FitModel((component,))
        intervals = (("R_1", (5.5, 5.5, 5.0, 6.0, .5, 40000, None)), ("D_1", (222, 222, 203, 241, 1, 1000, None)))
        solution = Solution(model, 1.17, "Predict parameters · sphere (S)", probability=1.,
                            flags=("at_bound:R_1", "at_bound:sigma_nn_1"), intervals=intervals)
        assert solution_export.at_bound_paths(solution) == {(0, "R"), (0, "sigma_nn")}
        page.session.solutions = [solution]
        page.session.solutions_selection = page.session.selection()
        page.set_model(model)
        page.render_results()
        radius = page._row_paths.index((0, "R"))
        assert page.parameters_table.item(radius, 2).text() == "± 0.50 ⚠"
        assert page.parameters_table.item(radius, 2).toolTip().startswith(
            "R stopped at a bound of its range: widen the range or fix it.")
        distance = page._row_paths.index((0, "D"))
        assert page.parameters_table.item(distance, 1).text() == "not determined (222 nm)"
        assert page.parameters_table.item(distance, 2).text() == "⚠"
        page.session.solutions = [replace(solution, flags=())]
        page.render_results()
        assert page.parameters_table.item(radius, 2).text() == "± 0.50"
        assert page.parameters_table.item(distance, 1).text() != "not determined (222 nm)"
    finally:
        page.dispose()


def test_the_report_of_a_prediction_says_its_points_and_keeps_its_value_inside_every_interval(tmp_path):
    """A Predict solution fitted fewer points than the curve has (some below the network's q window): the report says
    so beside the curve's count and gives χ²ᵣ over its own points; an interval known only from the samples (|r|, arg r)
    is extended to the value in Model, as the reported intervals are."""
    from src.gimap.features.fitting.application import fit_report
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        count = int(page._data().q.size)
        model = fm.FitModel((fm.new_component("sphere", radius=4),))
        model = model.with_parameter(("globals", "refl_phase"), value=2.68, free=True, lower=-0.4, upper=5.9)
        solution = Solution(model, 1.27, "Predict parameters · sphere", probability=1.,
                            intervals=(("R_1", (4, 4, 3.6, 4.4, 3.2, 4.8, None)),),
                            posterior_summary={"refl_phase": {"median": 2.48, "low68": 2.405, "high68": 2.555,
                                                              "low95": 2.3, "high95": 2.6}},
                            points=(count - 2, count, 2, 0))
        page.session.solutions = [solution]
        page.session.solutions_selection = page.session.selection()
        page.set_model(model)
        page.render_results()
        text = page._report_text("markdown")
        assert f"Points fitted: {count}," in text
        assert f"Predict parameters fitted {count - 2} of them (2 below the network's q window)" in text
        assert f"Reduced χ² = 1.27 over {count - 2} points." in text
        row = next(line for line in text.splitlines() if "refl_phase" in line)
        assert "– 2.68" in row and "– 2.56" not in row  # the value in Model is inside its interval
        assert fit_report.FORMATS
    finally:
        page.dispose()


def test_which_radius_to_report_names_the_centre_of_a_gaussian_cut_at_zero(tmp_path):
    """A Gaussian by number wider than σR/R = 1/4 is cut at R = 0, so R of the table is its centre and the mean by
    number shown above it is larger: the line says so instead of calling R the mean."""
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        narrow = fm.FitModel((fm.new_component("sphere", radius=5),))
        page.set_model(narrow)
        assert page._size_lines()[1].startswith("Which radius to report: R of the table, the mean by number,")
        wide = narrow.with_parameter((0, "sigma_R"), value=0.5)
        page.set_model(wide)
        lines = page._size_lines()
        assert "R 5.14 nm" in lines[0]
        assert lines[1].startswith("Which radius to report: R of the table, the centre of the Gaussian by number (at "
                                   "this width the Gaussian is cut at R = 0")
    finally:
        page.dispose()


def test_after_a_prediction_the_errors_tab_says_where_the_plus_minus_comes_from(tmp_path):
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        model = fm.FitModel((fm.new_component("sphere", radius=4),))
        solution = Solution(model, 1.2, "Predict parameters · sphere", probability=1.,
                            intervals=(("R_1", (4, 4, 3.6, 4.4, 3.2, 4.8, None)),))
        page.session.solutions = [solution]
        page.session.solutions_selection = page.session.selection()
        page.set_model(model)
        page.render_results()
        page.render_uncertainty()
        assert page.uncertainty_summary.text().startswith("The ± in Results is half the 68 % interval of the Predict")
        page.session.solutions = []
        page.render_uncertainty()
        assert page.uncertainty_summary.text().startswith("Fit first (Refine or Search)")
    finally:
        page.dispose()


def test_a_diffuse_value_at_its_bound_is_named_as_the_diffuse_term(monkeypatch):
    """The beam tail and the diffuse term are told apart in the Results warnings (a novice read “Beam tail: Diffuse H”
    as a wrong label)."""
    from src.gimap.features.fitting.presentation.single import uncertainty
    from tests.test_fit_page import _page

    page = _page()
    try:
        monkeypatch.setattr(uncertainty, "sensitive_tail_errors", lambda _result: False)
        monkeypatch.setattr(uncertainty, "undetermined", lambda _result: ())
        monkeypatch.setattr(uncertainty, "tail_flags", lambda _result: (
            (("globals", "diffuse_hurst"), "bound"), (("globals", "res_width"), "bound")))
        lines = page.flag_lines(SimpleNamespace())
        assert lines[0].startswith("⚠ Diffuse term: ") and "Diffuse A = 0" in lines[0]
        assert lines[1].startswith("⚠ Beam tail: ")
    finally:
        page.dispose()


def test_the_tail_caution_is_left_to_the_tail_a_line_when_the_tail_sits_at_zero(monkeypatch):
    """One tail warning, with its action, rather than two (a novice read them as two problems)."""
    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.presentation.single import uncertainty
    from tests.test_fit_page import _page

    page = _page()
    try:
        monkeypatch.setattr(uncertainty, "sensitive_tail_errors", lambda _result: True)
        monkeypatch.setattr(uncertainty, "undetermined", lambda _result: ())
        monkeypatch.setattr(uncertainty, "tail_flags", lambda _result: ())
        model = fm.FitModel((fm.new_component("sphere", radius=3.0, structure=False),))
        model = model.with_values({("globals", "res_amplitude"): 0.0})
        off = SimpleNamespace(at_bounds=(("globals", "res_amplitude"),), model=model)
        assert page.flag_lines(off) == []
        on = SimpleNamespace(at_bounds=(), model=model)
        assert page.flag_lines(on) == ["⚠ " + uncertainty.TAIL_CAUTION]
    finally:
        page.dispose()


def test_sizes_in_a_solution_column_read_as_plain_numbers() -> None:
    """A wide interval rounds D to tens or hundreds; the column then reads 400 beside 620, not 4e+2."""
    from src.gimap.features.assistant.application.gisaxs_choice import plain_digits

    assert [plain_digits(text) for text in ("4.0e+2", "4e+2", "7.6e+2", "1.50e+3", "620", "5.55")] == [
        "400", "400", "760", "1500", "620", "5.55"]
    assert plain_digits("2.1e+7") == "2.1e+7" and plain_digits("3.0e-5") == "3.0e-5" and plain_digits("—") == "—"

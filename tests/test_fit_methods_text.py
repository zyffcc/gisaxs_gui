"""Fitting ▸ Results ▸ Copy Methods Text: the Methods and Results paragraphs of a fit (``application.fit_methods``,
``presentation/single/methods_copy.py``). A value the curve does not determine begins with "not determined" and has
no bare number; held values are named with their value; the errors are said to be 1σ from the covariance scaled by
χ²ᵣ; no file name or folder is written; every template has its Chinese."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.application import fit_methods as fmt
from src.gimap.features.fitting.application.fit_methods import TEMPLATES, fit_methods_text
from src.gimap.features.fitting.application.single_fit import (Curve, FitData, FitModel, evaluate, fit,
                                                               new_component)
from src.gimap.features.fitting.domain.fit_profile import ONE_SIDED_95, Profile
from src.gimap.features.fitting.domain.substrates import Substrate
from src.gimap.shared.numbers import format_number

Q = np.geomspace(0.05, 2.0, 220)


def _zh(text):
    return translate(text, "zh") or text


def _result(model, errors, at_bounds=(), chi2=1.05, method="local", covariance=None):
    paths, matrix = (covariance or ((), ()))
    return SimpleNamespace(model=model, errors=errors, at_bounds=tuple(at_bounds), chi2_reduced=chi2, method=method,
                           free=len(errors), converged=True, stopped=False, start_kept=False, weighting="sigma",
                           systematic=0.3, systematic_relative=math.nan, point_relative=math.nan,
                           covariance_paths=paths, covariance=matrix)


def _data(model, q=Q):
    clean = evaluate(model, q)
    return FitData.prepare(q, clean, np.sqrt(np.maximum(clean, 1.0)))


def test_a_sphere_fit_says_how_it_was_fitted_and_what_it_gave_in_english_and_chinese():
    truth = FitModel((new_component("sphere", radius=6.0, distance=25.0),)).with_values(
        {(0, "Int"): 5000.0, (0, "sigma_R"): 0.12, (0, "sigma_nn"): 0.22, ("globals", "background"): 3.0})
    counts = np.random.default_rng(0).poisson(evaluate(truth, Q)).astype(float)
    data = FitData.prepare(Q, counts, np.sqrt(np.maximum(counts, 1.0)))
    result = fit(truth.with_values({(0, "R"): 5.6}), data)
    both = np.concatenate([-Q[::-1], Q]) / 10
    curve = Curve.from_arrays(both, np.concatenate([counts[::-1], counts]), None, name="secret_sample_cut.dat",
                              path="/data/secret/secret_sample_cut.dat")
    text = fit_methods_text(result.model, data, result, curve=curve, side="mean", excluded=(0.3, 0.4))
    methods, results = text.split("\n\n")
    assert methods.startswith("The curve (220 points, |q| = 0.05–2 nm⁻¹; the mean of the cut's two halves) was fitted "
                              "with GIMaP")
    assert "2 points were left out by hand." in methods
    assert ("spheres with a Gaussian number distribution of radii and a one-dimensional paracrystal structure factor "
            "in the local monodisperse approximation, plus a constant background") in methods
    assert "(effective-interface approximation)" in methods and "bounded least squares" in methods
    assert "1σ errors from the covariance matrix of the fit, scaled by χ²ᵣ" in methods and "Held fixed" not in methods
    assert "These errors do not include the choice of model" in methods  # (another model can move R by more)
    model, errors = result.model, result.errors
    assert results.startswith("The fit gave R = " + format_number(model.get((0, "R")).value, errors[(0, "R")]) + " nm")
    assert f"χ²ᵣ = {result.chi2_reduced:.3g}, 220 points, {result.free} free parameters" in results
    assert "Scale" not in results and "Background" not in results and "secret" not in text and "/data" not in text
    chinese = fit_methods_text(result.model, data, result, curve=curve, side="mean", translate=_zh)
    assert chinese.startswith("曲线（220 个点") and "拟合得到 R = " in chinese
    assert not any(word in chinese for word in ("The ", " was ", " with ", "fitted", "uncertaint"))


def test_a_poor_fit_is_stated_in_the_results_and_what_to_check_comes_after_the_paragraphs():
    """The paragraphs are written for a paper: a poor or systematically missing fit is stated there as a fact, and
    the instruction to check residuals and model before quoting stands apart after them, in either language."""
    from src.gimap.features.fitting.application.fit_quality import POOR_FIT, SYSTEMATIC_FIT

    model = FitModel((new_component("sphere", radius=6.0, distance=25.0),))
    data = _data(model)
    errors = {(0, "R"): 0.1, (0, "D"): 0.5}
    for chi2, systematic, stated, check in ((14.0, 0.3, fmt.POOR_STATED.format(limit="10"), POOR_FIT),
                                            (9.1, 2.0, fmt.SYSTEMATIC_STATED, SYSTEMATIC_FIT)):
        result = _result(model, errors, chi2=chi2)
        result.systematic, result.systematic_relative, result.point_relative = systematic, 0.05, 0.05
        methods, results, note = fit_methods_text(model, data, result).split("\n\n")
        assert results.endswith(stated) and "before quoting" not in methods + results
        assert note == fmt.CHECK_FIRST.format(caution=check)
        chinese = fit_methods_text(model, data, result, translate=_zh).split("\n\n")
        assert len(chinese) == 3 and chinese[2].startswith("引用这些数值之前") and "Before" not in chinese[2]
    plain = fit_methods_text(model, data, _result(model, errors))
    assert len(plain.split("\n\n")) == 2 and "quoting" not in plain


def test_a_diffuse_term_held_at_h_1_is_named_by_its_debye_bueche_form():
    """With the Hurst exponent held at 1 the diffuse term is the Debye–Anderson–Brumberger form of a two-phase
    structure (a polymer blend, a bulk heterojunction): the paragraph names that form, not a rough interface."""
    base = FitModel((new_component("sphere", radius=6.0),)).with_values({("globals", "diffuse_amplitude"): 50.0})
    debye = base.with_values({("globals", "diffuse_hurst"): 1.0})
    for model, words in ((base, "the diffuse scattering of a rough interface"),
                         (debye, "a diffuse term of the Debye–Bueche form (1 + q²ξ²)⁻²")):
        text = fit_methods_text(model, _data(model), _result(model, {(0, "R"): 0.1}))
        assert words in text
        assert _zh(words) in fit_methods_text(model, _data(model), _result(model, {(0, "R"): 0.1}), translate=_zh)


def test_every_template_has_its_chinese_and_the_neutral_ones_need_none():
    assert [template for template in TEMPLATES if not translate(template, "zh")] == []
    assert all(template not in TEMPLATES for template in fmt.NEUTRAL)


def _rods(length=400.0):
    component = new_component("lying_cylinder", radius=4.0, structure=False)
    return FitModel((component,)).with_values({(0, "L"): length, (0, "sigma_R"): 0.1, (0, "Int"): 100.0})


def test_long_rods_say_the_length_is_not_determined_the_spread_held_and_the_profile_limit():
    q = np.linspace(0.1, 2.0, 60)
    model = _rods()
    data = _data(model, q)
    result = _result(model, {(0, "R"): 0.02, (0, "sigma_R"): 0.01, (0, "L"): 260.0, (0, "Int"): 3.0})
    text = fit_methods_text(model, data, result)
    methods, results = text.split("\n\n")
    assert "cylinders lying flat on the substrate in random in-plane directions" in methods
    assert "(independent particles)" in methods and "Held fixed: σL/L = 0.2." in methods
    assert "R = 4.000 ± 0.020 nm, 2R = 8.000 ± 0.040 nm" in results
    assert "L not determined (the rods are longer than about 2π/q_min = 62.8 nm)" in results
    assert "400" not in results  # the best fit of a length the curve does not show is not given
    delta = (20.0, 3.0, 0.5, 0.0, 0.1, 0.2)
    profile = Profile((0, "L"), (100.0, 200.0, 300.0, 400.0, 600.0, 800.0), tuple(10.0 + d for d in delta), 400.0,
                      10.0, 1.0)
    low, strict = profile.interval()[0], profile.interval(ONE_SIDED_95)[0]
    text = fit_methods_text(model, data, result, profile=profile)
    assert "for L, a χ² profile (the other parameters fitted again at each value) gives the limit" in text
    assert (f"L not determined by the covariance; its χ² profile gives L > {low:.3g} nm (1σ, 84 % one-sided) and "
            f"> {strict:.3g} nm at 95 %") in text
    stopped = Profile((0, "L"), profile.values, profile.totals, 400.0, 10.0, 1.0, stopped=True)
    assert "χ² profile" not in fit_methods_text(model, data, result, profile=stopped)
    assert fit_methods_text(model, data, None) == ""


def test_islands_on_a_known_substrate_name_the_dwba_and_give_the_height_with_its_error():
    si = Substrate("Si")
    component = new_component("hemispheroid", radius=6.0, structure=True, distance=20.0)
    model = FitModel((component,), substrate=si).with_values({
        (0, "sigma_R"): 0.15, (0, "aspect"): 0.6, ("globals", "alpha_i"): 0.4, ("globals", "alpha_f"): 0.2,
        ("globals", "wavelength"): 0.1045, (0, "Int"): 50.0})
    data = _data(model, np.linspace(0.04, 2.0, 80))
    paths = ((0, "R"), (0, "aspect"))
    covariance = (paths, [[0.0004, -0.00001], [-0.00001, 0.0001]])
    errors = {(0, "R"): 0.02, (0, "sigma_R"): 0.004, (0, "aspect"): 0.01, (0, "D"): 0.1, (0, "sigma_nn"): 0.01,
              (0, "Int"): 1.0}
    text = fit_methods_text(model, data, _result(model, errors, covariance=covariance))
    assert "hemispheroidal islands on the substrate" in text and "four-term distorted-wave Born approximation (DWBA) " \
        "on Si (αi = 0.4°, αf = 0.2°, λ = 0.1045 nm)" in text
    height = 0.6 * 6.0
    sigma = math.sqrt(0.6 ** 2 * 0.0004 + 6.0 ** 2 * 0.0001 + 2 * 0.6 * 6.0 * -0.00001)
    assert f"H/R = 0.600 ± 0.010, H = (H/R)·R = {format_number(height, sigma)} nm" in text


def test_two_populations_a_value_at_its_end_and_a_loose_value_begin_with_not_determined():
    model = FitModel((new_component("sphere", radius=3.0, structure=False),
                      new_component("vertical_cylinder", radius=12.0, structure=False)))
    model = model.with_values({(0, "Int"): 10.0, (1, "Int"): 5.0, (1, "sigma_R"): 1.0})
    data = _data(model, np.linspace(0.1, 2.0, 50))
    errors = {(0, "R"): 0.05, (0, "sigma_R"): 5.0, (1, "R"): 0.3, (1, "sigma_R"): 0.0, (0, "Int"): 1.0,
              (1, "Int"): 1.0}
    results = fit_methods_text(model, data, _result(model, errors, at_bounds=[(1, "sigma_R")], chi2=2.4,
                                                    method="global")).split("\n\n")
    assert "Population 1 (spheres): R = 3.000 ± 0.050 nm and σR/R not determined by the curve." in results[1]
    assert ("Population 2 (cylinders standing upright on the substrate): R = 12.00 ± 0.30 nm, 2R = 24.00 ± 0.60 nm "
            "and σR/R not determined (at the upper end of its range, 1)") in results[1]
    assert results[1].endswith("χ²ᵣ = 2.4 (50 points, 6 free parameters).")
    assert "differential evolution" in results[0]


def test_a_distance_at_a_bound_is_said_at_the_end_the_fit_notes_name_on_a_log_scale() -> None:
    from src.gimap.features.fitting.domain.fit_edges import bound_side

    model = FitModel((new_component("sphere", radius=4.0),))
    model = model.with_parameter((0, "D"), lower=0.36, upper=21606.0).with_values({(0, "D"): 157.7})
    data = _data(model, np.linspace(0.05, 2.0, 50))
    errors = {(0, "R"): 0.2, (0, "Int"): 1.0, (0, "D"): 250.0, (0, "sigma_R"): 0.01, (0, "sigma_nn"): 0.01}
    text = fit_methods_text(model, data, _result(model, errors, at_bounds=[(0, "D")]))
    assert bound_side(model.get((0, "D"))) == "upper"  # (the note: "… is still at the upper edge of its range")
    assert "D not determined (at the upper end of its range, 158 nm)" in text


@pytest.fixture
def fitted(tmp_path):
    from tests.test_fit_page import _curve_file, _page, _wait

    page = _page()
    try:
        page.open_curve(_curve_file(tmp_path))
        page.set_model(page.session.model.with_values({(0, "R"): 5.5, (0, "D"): 42.0}))
        yield page, _wait
    finally:
        page.dispose()


def test_the_button_copies_after_a_fit_in_either_language_and_the_saved_table_gets_the_text(fitted, tmp_path,
                                                                                         monkeypatch):
    page, wait = fitted
    said = []
    monkeypatch.setattr(page, "_status", lambda text, level="", **_kw: said.append((text, level)))
    page.methods_button.click()
    assert said[-1] == (fmt.NO_RESULT, "warning")
    page.run_fit("local")
    wait(page)
    page.methods_english.trigger()
    english = QApplication.clipboard().text()
    assert english.startswith("The curve (") and "\n\nThe fit gave R = " in english
    page.methods_chinese.trigger()
    assert QApplication.clipboard().text().startswith("曲线（")
    window = page.show_methods_text(english)
    assert window.text.toPlainText() == english
    saved = tmp_path / "methods_copy.txt"  # Save As…, as in Analyze's window
    import PyQt5.QtWidgets as widgets
    offered = []
    def ask(_parent, _title, start, _filter):
        offered.append(start)
        return str(saved), ""
    monkeypatch.setattr(widgets.QFileDialog, "getSaveFileName", staticmethod(ask))
    window.save_button.click()
    assert offered[0].endswith("_fit_methods.txt") and saved.read_text(encoding="utf-8").strip() == english.strip()
    window.close()
    table = tmp_path / "out" / "fit.csv"
    table.parent.mkdir()
    assert page.export_data_dialog(str(table)) == str(table)
    both = page.methods_text("en") + "\n\n" + page.methods_text("zh")  # English for the paper first, as Analyze's
    assert (tmp_path / "out" / "fit_methods.txt").read_text(encoding="utf-8").strip() == both.strip()


def test_a_solution_of_predict_parameters_in_model_gets_its_own_paragraphs_until_it_is_edited(fitted):
    """Before any Refine, Copy Methods Text says the solution of Predict parameters in Model
    (``predict_methods``); an edit of Model leaves nothing to say until the next fit. An invented solution."""
    from src.gimap.features.fitting.application import predict_methods as pm
    from src.gimap.features.fitting.presentation.single.session import Solution

    page, _wait = fitted
    session = page.session
    count = session.data(predict=True).q.size
    values = (("R_1", (5.5, 5.5, 5.3, 5.7, 5.1, 5.9, 0.2)), ("D_1", (42.0, 42.0, 40.0, 44.0, 38.0, 46.0, 2.0)))
    session.solutions = [Solution(session.model, 1.2, "Predict parameters · sphere (S)", probability=1.0,
                                  intervals=values, points=(count, count, 0, 0), composition="sphere (S)")]
    session.solutions_selection = session.selection()
    session.use_solution(0)
    english = page.methods_text("en")
    assert english.startswith("The curve (") and pm.PROPOSED in english and pm.SAMPLED_ALONE in english
    assert "R = 5.50 nm (68 % interval 5.30–5.70 nm)" in english
    assert page.methods_text("zh").startswith("曲线（")
    page.set_model(session.model.with_values({(0, "R"): 6.0}))
    assert page.methods_text("en") == ""


def test_review_points_heights_at_a_bound_log_fits_global_profiles_held_populations_and_unused_values():
    si = Substrate("Si")
    component = new_component("hemispheroid", radius=6.0, structure=False)
    island = FitModel((component,), substrate=si).with_values({
        (0, "aspect"): 0.6, ("globals", "alpha_i"): 0.4, ("globals", "alpha_f"): 0.2, ("globals", "wavelength"): 0.1,
        (0, "Int"): 50.0})
    data = _data(island, np.linspace(0.04, 2.0, 60))
    covariance = (((0, "R"), (0, "aspect")), [[0.0004, 0.0], [0.0, 0.0001]])
    errors = {(0, "R"): 0.02, (0, "sigma_R"): 0.004, (0, "aspect"): 0.01, (0, "Int"): 1.0}
    text = fit_methods_text(island, data, _result(island, errors, at_bounds=[(0, "R")], covariance=covariance))
    assert "H not determined (R or H/R at an end of its range)" in text and "H = (H/R)" not in text
    flat = island.with_values({("globals", "alpha_i"): 0.0, ("globals", "alpha_f"): 0.0})  # q_z = 0: H/R not fitted
    unused = {key: value for key, value in errors.items() if key != (0, "aspect")}
    assert "H/R" not in fit_methods_text(flat, data, _result(flat, unused)).split("\n\n")[1]
    plain = FitData.prepare(data.q, data.intensity, None)  # no point errors: logarithmic residuals
    methods, results = fit_methods_text(island, plain, _result(island, errors, covariance=covariance)).split("\n\n")
    assert "scaled by the variance of the residuals ln I − ln M" in methods and "χ²ᵣ" not in methods + results
    assert "(log RMSE = " in results
    background = Profile(("globals", "background"), (1.0, 2.0, 3.0), (11.0, 10.0, 11.0), 2.0, 10.0, 1.0)
    assert "profile" not in fit_methods_text(island, data, _result(island, errors, covariance=covariance),
                                             profile=background)
    held = island.with_parameter((0, "R"), free=False).with_parameter((0, "sigma_R"), free=False) \
        .with_parameter((0, "aspect"), free=False)
    assert "Every value of the particles was held fixed or linked (χ²ᵣ = 1.05" in fit_methods_text(
        held, data, _result(held, {(0, "Int"): 1.0}))


def test_a_settled_length_beyond_the_curve_says_so_a_two_sided_profile_keeps_2r_and_two_paths_give_the_phase():
    q = np.linspace(0.1, 2.0, 60)
    model = _rods(length=300.0)
    data = _data(model, q)
    result = _result(model, {(0, "R"): 0.02, (0, "sigma_R"): 0.01, (0, "L"): 4.0, (0, "Int"): 3.0})
    text = fit_methods_text(model, data, result)
    assert ("L = 300.0 ± 4.0 nm, beyond 2π/q_min = 62.8 nm, where the curve shows the length only through its lowest "
            "points") in text
    assert "a Gaussian number distribution of radii and a Gaussian number distribution of lengths" in text
    radius = Profile((0, "R"), (3.9, 3.95, 4.0, 4.05, 4.1), (14.0, 11.0, 10.0, 11.0, 14.0), 4.0, 10.0, 1.0)
    low, high = radius.interval()
    text = fit_methods_text(model, data, result, profile=radius)
    assert (low, high) == (3.95, 4.05)
    assert "R = 4.000 ± 0.020 nm (χ² profile: 3.950–4.050 nm), 2R = 8.000 ± 0.040 nm" in text
    sphere = FitModel((new_component("sphere", radius=5.0, structure=False),)).with_values({
        ("globals", "alpha_i"): 0.4, ("globals", "alpha_f"): 0.3, ("globals", "wavelength"): 0.1,
        ("globals", "refl_amp"): 0.5, ("globals", "refl_phase"): 0.2, (0, "Int"): 10.0})
    text = fit_methods_text(sphere, _data(sphere, q), _result(sphere, {(0, "R"): 0.1, (0, "Int"): 1.0}))
    assert "reflection coefficient |r| = 0.5, arg r = 0.2 rad" in text


def test_a_distance_without_neighbour_order_is_not_determined_in_the_paragraph():
    """σnn/D at the upper end of its range: S(q) has no peak, so the Results paragraph says D is not determined, as the
    Results table does, and gives no number for it (Physics and Methods 9.5)."""
    model = FitModel((new_component("sphere", radius=6.0, distance=25.0),)).with_values(
        {(0, "Int"): 5000.0, (0, "sigma_R"): 0.12, (0, "sigma_nn"): 1.0, ("globals", "background"): 3.0})
    errors = {(0, "Int"): 50.0, (0, "R"): 0.1, (0, "sigma_R"): 0.01, (0, "D"): 1.5, (0, "sigma_nn"): math.nan,
              ("globals", "background"): 0.1}
    text = fit_methods_text(model, _data(model), _result(model, errors, at_bounds=[(0, "sigma_nn")]))
    results = text.split("\n\n")[1]
    assert "D not determined (σnn/D at the upper end of its range: no neighbour order)" in results
    assert "D = 25" not in results and "R = 6.00 ± 0.10 nm" in results
    assert _zh(fmt.NO_ORDER_SAID) != fmt.NO_ORDER_SAID


def test_constraints_and_a_fitted_resolution_read_as_words_in_the_methods():
    from src.gimap.features.fitting.application.fit_methods import SMEARED, SMEARED_FITTED, _prose_links, \
        _resolution_sentences
    from src.gimap.features.fitting.domain import fit_links
    from src.gimap.features.fitting.domain import fit_model as fm

    one = fit_links.with_inequalities(fm.FitModel((fm.new_component("sphere", radius=5.0),)),
                                      [fit_links.Inequality.parse("D_1 >= 2*R_1")])
    assert _prose_links(one) == ["D ≥ 2·R"]
    two = fm.FitModel((fm.new_component("sphere", radius=5.0), fm.new_component("sphere", radius=9.0)))
    two = fit_links.with_inequalities(two, [fit_links.Inequality.parse("D_2 >= 2*R_2")])
    assert _prose_links(two) == ["D (2) ≥ 2·R (2)"]
    smeared = one.with_parameter(("globals", "q_resolution"), value=0.004, free=False)
    assert _resolution_sentences(smeared)[0].template == SMEARED
    fitted = smeared.with_parameter(("globals", "q_resolution"), free=True)
    assert _resolution_sentences(fitted)[0].template == SMEARED_FITTED


def test_particles_on_a_coated_substrate_lie_on_its_top_surface_in_the_methods():
    from src.gimap.features.fitting.application.fit_methods import TOP_SURFACE, _geometry_sentences
    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.domain.cut_model.reflectivity import Layer
    from src.gimap.features.fitting.domain.substrates import Substrate

    def where(substrate):
        model = fm.FitModel((fm.new_component("sphere", radius=5.0),), substrate=substrate).with_values({
            ("globals", "alpha_i"): 0.2, ("globals", "alpha_f"): 0.25, ("globals", "wavelength"): 0.1})
        return _geometry_sentences(model)[0].values["substrate"]

    coated = where(Substrate("Si", layers=(Layer(50.0, 1.5e-6, 1e-9),)))
    assert coated.template == TOP_SURFACE and "Si" in coated.values["substrate"]
    assert where(Substrate("Si")) == "Si"


def test_a_profile_interval_keeps_the_digits_its_width_needs():
    from src.gimap.features.fitting.application.fit_methods import _limits

    assert _limits(3.9962, 3.9996) == ("3.9962", "3.9996")  # (not 4–4)
    assert _limits(1450.0, 1720.0) == ("1450", "1720")

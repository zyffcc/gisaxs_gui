"""A curve made with a background frame subtracted opens in Fitting without the beam tail.

The background frame was measured with the same beam, so it held the beam's tail and its subtraction took the tail
away too. A free Tail A then only sits at its zero bound and trades with the scale (r close to −1). Analyze writes
``background_subtracted`` into the fit input's ``# observation:`` record; Fitting opens such a curve with the starting
model's tail off (A = 0, fixed) and says so, and the next curve without a subtracted background gets the tail back;
a model the person edited stays as it is (Physics and Methods 9.6).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

from tests.test_fitting_cut_geometry import _with_record
from tests.test_handover import _fit_input


def test_analyze_records_a_subtracted_background_frame():
    from src.gimap.features.analyze.application import fit_input_observation
    from src.gimap.features.analyze.domain import Corrections

    def frame(**corrections):
        return SimpleNamespace(kind="transmission", corrections=Corrections(**corrections), path=Path("frame.tif"),
                               metadata={}, intensity_scale=None, frame_total=1, reduction=None)

    assert "background_subtracted" not in fit_input_observation(frame())
    recorded = fit_input_observation(frame(background_path="empty_capillary.tif"))
    assert recorded["background_subtracted"] is True and recorded["counting_model_valid"] is False


def test_fitting_opens_a_background_subtracted_curve_without_the_tail(tmp_path):
    from tests.test_fit_page import _page

    plain = _fit_input(tmp_path / "plain_fit_input.dat", giwaxs=True)
    subtracted = _with_record(_fit_input(tmp_path / "subtracted_fit_input.dat", giwaxs=True),
                              measurement="transmission", background_subtracted=True)
    page = _page()
    try:
        assert page.open_curve(plain)
        assert page.session.model.globals["res_amplitude"].free  # the default: the tail is fitted
        assert "Beam tail off" not in page.status_label.text()

        assert page.open_curve(subtracted)
        tail = page.session.model.globals["res_amplitude"]
        assert not tail.free and tail.value == 0.0
        assert not any(page.session.model.globals[key].free for key in ("res_width", "res_exponent"))  # as Diffuse
        assert not page.model_editor.row(("globals", "res_amplitude")).free.isChecked()  # Model shows it
        assert "Beam tail off" in page._status_text() and "Tail A" in page.log_view.toPlainText()
        # the constant left after the subtraction may lie below zero: a limit below every point, a number Model shows
        lower = page.session.model.globals["background"].lower
        top = float(max(abs(page._data().intensity)))
        assert -10 * top <= lower < -top and math.log10(-lower).is_integer()
        assert "Background may be negative" in page._status_text()
        page.set_model(page.session.model.with_values({("globals", "background"): -0.2 * top}))
        page._render_all()  # a model below zero at high q draws on the log axes

        assert page.open_curve(plain)  # the next curve without a background frame: the tail as before
        assert all(page.session.model.globals[key].free for key in ("res_amplitude", "res_width", "res_exponent"))
        assert page.model_editor.row(("globals", "res_amplitude")).free.isChecked()
        assert "Beam tail fitted again" in page._status_text()
        assert page.session.model.globals["background"].lower == 0.0 and "Background ≥ 0 again" in page._status_text()
        assert page.open_curve(plain) and "Beam tail" not in page._status_text()
        assert "Background" not in page._status_text()
    finally:
        page.dispose()
        page.deleteLater()


def test_a_tail_the_person_set_after_it_was_switched_off_stays(tmp_path):
    from tests.test_fit_page import _page

    plain = _fit_input(tmp_path / "plain_fit_input.dat", giwaxs=True)
    subtracted = _with_record(_fit_input(tmp_path / "subtracted_fit_input.dat", giwaxs=True),
                              measurement="transmission", background_subtracted=True)
    page = _page()
    try:
        assert page.open_curve(subtracted) and not page.session.model.globals["res_amplitude"].free
        assert page.open_curve(subtracted)  # a second subtracted curve: still off
        assert not page.session.model.globals["res_amplitude"].free and "Beam tail off" in page._status_text()
        page.set_model(page.session.model.with_parameter(("globals", "res_amplitude"), value=2.0))  # the person's
        page.set_model(page.session.model.with_parameter(("globals", "background"), lower=-5.0))  # and their limit
        assert page.open_curve(plain)
        tail = page.session.model.globals["res_amplitude"]
        assert not tail.free and tail.value == 2.0 and "Beam tail" not in page._status_text()
        assert page.session.model.globals["background"].lower == -5.0 and "Background" not in page._status_text()
    finally:
        page.dispose()
        page.deleteLater()


def test_a_model_the_person_edited_keeps_its_tail(tmp_path):
    from tests.test_fit_page import _page

    plain = _fit_input(tmp_path / "plain_fit_input.dat", giwaxs=True)
    subtracted = _with_record(_fit_input(tmp_path / "subtracted_fit_input.dat", giwaxs=True),
                              measurement="transmission", background_subtracted=True)
    page = _page()
    try:
        assert page.open_curve(plain)
        edited = page.session.model.with_parameter(("globals", "res_exponent"), value=4.0)
        page.set_model(edited)
        assert page.session.edited
        assert page.open_curve(subtracted)
        assert page.session.model.globals["res_amplitude"].free
        assert "Beam tail off" not in page.log_view.toPlainText()
    finally:
        page.dispose()
        page.deleteLater()


def test_a_term_held_off_adds_no_free_values():
    """With Tail A fixed at 0 the tail's width and exponent change nothing: a fit neither varies nor counts them."""
    import numpy as np

    from src.gimap.features.fitting.application.single_fit import evaluate, fit, fitted_parameters
    from src.gimap.features.fitting.domain.fit_engine import FitData
    from tests.test_fit_page import Q_NM, _truth

    model = _truth().with_parameter(("globals", "res_amplitude"), value=0.0, free=False)
    for key in ("res_width", "res_exponent"):
        assert model.globals[key].free  # left ticked in Model
    varied = {path for path, _p in fitted_parameters(model)}
    assert not varied & {("globals", "res_width"), ("globals", "res_exponent")}
    exact = evaluate(_truth(), Q_NM)
    result = fit(model, FitData.prepare(Q_NM, exact * 1.01, 0.01 * exact))
    assert result.free == len(varied) and ("globals", "res_width") not in result.errors


def test_predict_solutions_keep_the_settings_of_a_subtracted_curve(tmp_path):
    """Predict fits a tail of its own and a constant of at least 0: its solutions take Model's tail-off and
    Background limit for this curve (limits and fixed values only: their values and χ² stay theirs)."""
    from src.gimap.features.fitting.presentation.single.session import Solution
    from tests.test_fit_page import _page

    subtracted = _with_record(_fit_input(tmp_path / "subtracted_fit_input.dat", giwaxs=True),
                              measurement="transmission", background_subtracted=True)
    page = _page()
    try:
        assert page.open_curve(subtracted)
        lower = page.session.model.globals["background"].lower
        found = page.session.model
        for key in ("res_amplitude", "res_width", "res_exponent"):
            found = found.with_parameter(("globals", key), free=True)  # as Predict returns its models
        found = found.with_parameter(("globals", "background"), lower=0.0, value=1.5)
        tailed = found.with_parameter(("globals", "res_amplitude"), value=3.0)
        page._solutions_found([Solution(found, 1.2, "Predict parameters · sphere", 0.0),
                               Solution(tailed, 1.3, "Predict parameters · sphere", 0.0)])
        first, second = (s.model for s in page.session.solutions)
        assert page.session.model == first  # solution 1 is in Model, as before
        assert not any(first.globals[key].free for key in ("res_amplitude", "res_width", "res_exponent"))
        assert first.globals["background"].lower == lower and first.globals["background"].value == 1.5
        assert second.globals["res_amplitude"].free and second.globals["res_amplitude"].value == 3.0  # its tail stays
        edited = page.session.model.with_parameter(("globals", "res_amplitude"), free=True)
        page.session.set_model(edited.with_parameter(("globals", "background"), lower=0.0))  # the person's, before
        page._solutions_found([Solution(found, 1.2, "Predict parameters · sphere", 0.0)])
        kept = page.session.solutions[0].model
        assert kept.globals["res_amplitude"].free and kept.globals["background"].lower == 0.0
    finally:
        page.dispose()
        page.deleteLater()


def test_a_term_at_zero_says_what_to_do(tmp_path):
    from dataclasses import replace

    from tests.test_fit_page import _curve_file, _page, _wait

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        page.run_fit("local")
        _wait(page)
        model = page.session.model.with_values({("globals", "background"): 0.0,
                                                ("globals", "diffuse_amplitude"): 1e-12})  # near the limit, as fits stop
        model = model.with_parameter(("globals", "diffuse_amplitude"), free=True)
        page.session.set_model(model)
        page.session.result = replace(page.session.result, model=model,
                                      at_bounds=(("globals", "background"), ("globals", "diffuse_amplitude")))
        page._fit_notes = None
        page.session.set_model(model.with_parameter(("globals", "background"), lower=-5.0))  # Model edited since
        page._model_changed()
        text = page.warnings_label.text()
        assert "the curve shows no such term" in text and "lower Background's limit" in text  # of the fitted model
        assert "widen the range" not in text
    finally:
        page.dispose()
        page.deleteLater()


def test_a_smaller_curve_after_an_edit_keeps_background_inside_its_new_limit(tmp_path):
    """The limit follows each subtracted curve; a value the person fitted below the next curve's limit is moved up to
    it, so the next fit does not start outside its range."""
    from tests.test_fit_page import _page

    large = _with_record(_fit_input(tmp_path / "large_fit_input.dat", giwaxs=True),
                         measurement="transmission", background_subtracted=True)
    small = _with_record(_fit_input(tmp_path / "small_fit_input.dat", giwaxs=True, scale=0.01),
                         measurement="transmission", background_subtracted=True)
    page = _page()
    try:
        assert page.open_curve(large)
        first = page.session.model.globals["background"].lower
        page.set_model(page.session.model.with_values({("globals", "background"): 0.5 * first}))  # an edit
        assert page.open_curve(small)
        background = page.session.model.globals["background"]
        assert 0.5 * first < background.lower < 0 and background.value == background.lower  # moved up to it
    finally:
        page.dispose()
        page.deleteLater()

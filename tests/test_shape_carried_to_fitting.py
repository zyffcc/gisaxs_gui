"""A cut whose automatic analysis was given the particle shape (Particle shape (GISAXS)) keeps it when it is sent to
Fitting: a Model nobody edited becomes the population that analysis reported (that shape, with S(q) when its solution
has a D), Predict parameters fits the particles in Model, and the log says so. Particles taken so are the curve's: the
next curve replaces them, or one that brings no shape (sent or opened by hand) gives back the Model and the particle
choice held before. A Model someone edited (an edit, a fit, a loaded model or project) keeps its particles."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.application.single_predict import given_shape_model, model_signature
from src.gimap.features.fitting.domain.fit_model import FitModel, new_component
from src.gimap.features.fitting.presentation.single import predict as predict_texts
from tests.test_substrate_carried_to_fitting import _cut as cut_file

CYLINDERS = {"family": "vertical_cylinder", "structure": False}


def test_the_rule_for_a_given_shape() -> None:
    sphere = FitModel((new_component("sphere", structure=False),))
    assert given_shape_model(sphere, "sphere", False, free=False) == (sphere, "kept")
    model, outcome = given_shape_model(sphere, "sphere", True, free=True)  # the reported solution had S(q)
    assert outcome == "taken" and model_signature(model) == (("sphere", True),)
    model, outcome = given_shape_model(sphere, "vertical_cylinder", False, free=True)
    assert outcome == "taken" and model_signature(model) == (("vertical_cylinder", False),)
    assert given_shape_model(sphere, "vertical_cylinder", False, free=False) == (sphere, "other")
    mixed = FitModel((new_component("sphere", structure=False), new_component("hemispheroid")))
    assert given_shape_model(mixed, "sphere", False, free=False) == (mixed, "other")  # (not "kept")
    assert given_shape_model(sphere, "", False, free=True) == (sphere, "")
    assert given_shape_model(sphere, "hemispheroid", False, free=True) == (sphere, "")


def test_model_takes_the_given_shape_and_gives_it_back_with_the_next_curve(tmp_path) -> None:
    from tests.test_fit_page import _page

    page = _page()
    try:
        page.predict_particles.setCurrentIndex(page.predict_particles.findData("spheres_cylinders"))
        assert page.open_curve(cut_file(tmp_path, "first"), shape=CYLINDERS)
        assert model_signature(page.session.model) == (("vertical_cylinder", False),)
        assert model_signature(page.model_editor.model) == (("vertical_cylinder", False),)  # (the Model tab shows it)
        assert page.predict_settings()["particles"] == "model"
        assert "one population of upright cylinders without S(q)" in page.log_view.toPlainText()
        assert page.open_curve(cut_file(tmp_path, "second"), shape={"family": "sphere", "structure": True})
        assert model_signature(page.session.model) == (("sphere", True),)  # replaced: not cylinders left
        assert page.open_curve(cut_file(tmp_path, "third"))  # a curve that brings no shape
        assert model_signature(page.session.model) == (("sphere", False),)  # the Model held before
        assert page.predict_settings()["particles"] == "spheres_cylinders"
        assert "are removed" in page.log_view.toPlainText()
    finally:
        page.close()


def test_giving_back_the_particles_keeps_the_next_curves_own_substrate_and_angles(tmp_path) -> None:
    from tests.test_fit_page import _page
    from tests.test_substrate_carried_to_fitting import _cut

    page = _page()
    try:
        assert page.open_curve(_cut(tmp_path, "first"), substrate={"material": "Si"}, shape=CYLINDERS)
        assert model_signature(page.session.model) == (("vertical_cylinder", False),)
        assert page.open_curve(_cut(tmp_path, "second"), substrate={"material": "glass"})  # no shape, another sample
        assert model_signature(page.session.model) == (("sphere", False),)  # the populations held before
        assert page.session.model.substrate.material == "glass"  # (not Si of the curve before)
    finally:
        page.close()


def test_a_shape_model_holds_already_gives_back_the_particle_choice_with_the_next_curve(tmp_path) -> None:
    from tests.test_fit_page import _page

    page = _page()
    try:
        page.predict_particles.setCurrentIndex(page.predict_particles.findData("spheres_cylinders"))
        assert page.open_curve(cut_file(tmp_path, "first"), shape={"family": "sphere", "structure": False})
        assert page.predict_settings()["particles"] == "model" and "Model holds one population" in (
            page.log_view.toPlainText())
        assert page.open_curve(cut_file(tmp_path, "second"))  # no shape
        assert page.predict_settings()["particles"] == "spheres_cylinders"
        assert "particle choice is back" in page.log_view.toPlainText()
    finally:
        page.close()


def test_an_edited_model_keeps_its_particles(tmp_path) -> None:
    from tests.test_fit_page import _page

    page = _page()
    try:
        assert page.open_curve(cut_file(tmp_path, "first"), shape=CYLINDERS)
        page.session.set_model(dataclasses.replace(page.session.model, components=(new_component("hemispheroid"),)))
        assert page.open_curve(cut_file(tmp_path, "second"), shape={"family": "sphere", "structure": False})
        assert model_signature(page.session.model) == (("hemispheroid", True),)
        assert "was given a particle shape and fitted spheres without S(q)" in page.log_view.toPlainText()
        assert page.open_curve(cut_file(tmp_path, "third"))  # no shape: the edited Model stays
        assert model_signature(page.session.model) == (("hemispheroid", True),)
    finally:
        page.close()


def test_send_to_fitting_gives_model_the_shape_of_the_run_on_the_frame(tmp_path, monkeypatch) -> None:
    from tests.test_fitting_presentation import _fitting_window

    monkeypatch.setattr("src.gimap.features.fitting.presentation.single.predict.network_available", lambda: True)
    _app, window = _fitting_window()
    try:
        components = window.components
        components.guided = SimpleNamespace(fit_substrate=lambda: None, fit_shape=lambda: CYLINDERS)
        (tmp_path / "sample" / "gimap_analysis").mkdir(parents=True)
        components._send_curve_to_fitting(cut_file(tmp_path / "sample" / "gimap_analysis", "cut"), "mean")
        model = components.fitting_workspace.fit_page.session.model
        assert model_signature(model) == (("vertical_cylinder", False),)
    finally:
        window.close()


def test_the_guided_run_says_its_shape_and_s_of_q_only_for_its_own_frame() -> None:
    from src.gimap.features.assistant.presentation import GuidedAnalysis
    from tests.test_analyze_workspace import _app

    _app()
    guided = GuidedAnalysis(lambda: None)
    try:
        assert guided.fit_shape() is None
        solution = {"model": "sphere (S)", "components": [{"type": "sphere", "R": 5.0, "D": 30.0}]}
        guided.report = {"ok": True, "gisaxs": {"fit": {"shape": "sphere", "solutions": [solution]}}}
        assert guided.fit_shape() == {"family": "sphere", "structure": True}
        solution.update(model="sphere", components=[{"type": "sphere", "R": 5.0}])
        assert guided.fit_shape() == {"family": "sphere", "structure": False}
        guided.report = {"ok": True, "gisaxs": {"fit": {}}}
        assert guided.fit_shape() is None
    finally:
        guided.deleteLater()


def test_the_shape_texts_have_their_chinese() -> None:
    texts = [*predict_texts.SHAPE_WORDS.values(), predict_texts.TOOK_SHAPE, predict_texts.KEPT_SHAPE,
             predict_texts.OTHER_SHAPE, predict_texts.SHAPE_REMOVED, predict_texts.PARTICLES_BACK]
    assert all(translate(text, "zh") not in ("", text) for text in texts)

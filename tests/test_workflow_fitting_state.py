"""Curve changes and project restoration must keep Predict flags with the right measurement."""

import numpy as np
import pytest

from src.gimap.app.project import _close_curve
from tests.test_fit_page import _page, _predicting, _wait
from tests.test_handover import _fit_input


@pytest.fixture
def page():
    shown = _page()
    try:
        yield shown
    finally:
        shown.dispose()
        shown.close()


def _mark_cut(page):
    page.reflected_beam.setChecked(True)
    page.measured_qz.setValue(0.42)


@pytest.mark.parametrize("same_path", [False, True])
def test_predict_request_uses_only_the_new_cut(page, tmp_path, same_path):
    jobs = _predicting(page, [6.0])
    path = _fit_input(tmp_path / "first_fit_input.dat")
    assert page.open_curve(path)
    _mark_cut(page)
    # Analyze can write a different cut to the very same file.
    target = path if same_path else tmp_path / "second_fit_input.dat"
    assert page.open_curve(_fit_input(target, scale=2.0))
    page.run_fit("predict")
    _wait(page)
    assert len(jobs.payloads) == 1
    request = jobs.payloads[0]
    assert request.get("measured_qz") is None
    assert not request.get("reflected_beam")
    assert not page.reflected_beam.isChecked() and page.measured_qz.value() == 0
    # The signed cut's positive half runs from 0.01 to 0.2 Å⁻¹ in the file.
    np.testing.assert_allclose(np.abs(request["q"]).max(), 2.0, rtol=1e-8)


def test_same_curve_edits_and_failed_load_keep_the_measured_flags(page, tmp_path):
    jobs = _predicting(page, [6.0])
    assert page.open_curve(_fit_input(tmp_path / "first_fit_input.dat"))
    _mark_cut(page)
    page.set_range((0.2, 1.4))
    page.show_step("model")
    page.show_step("fit")
    assert not page.open_curve(tmp_path / "missing.dat")
    page.run_fit("predict")
    _wait(page)
    assert jobs.payloads[0]["reflected_beam"]
    assert jobs.payloads[0]["measured_qz"] == pytest.approx(0.42)


@pytest.mark.parametrize("empty", [False, True])
def test_project_does_not_inherit_the_previous_cuts_flags(page, tmp_path, empty):
    _predicting(page, [6.0])
    assert page.open_curve(_fit_input(tmp_path / "saved_fit_input.dat"))
    page.set_method("local")
    page.set_range((0.2, 1.4))
    saved = page.project_state()
    assert page.open_curve(_fit_input(tmp_path / "other_fit_input.dat"))
    _mark_cut(page)
    _close_curve(page)
    assert page.apply_project_state({} if empty else saved) == []
    assert not page.reflected_beam.isChecked() and page.measured_qz.value() == 0
    if empty:
        assert page.session.curve is None and not page.session.solutions
    else:
        assert page.method() == "local" and page.session.q_range == pytest.approx((0.2, 1.4))
        assert page.session.curve.path == saved["curve"]["path"]


def test_another_cut_does_not_inherit_level_one_flags(page, tmp_path, monkeypatch):
    from src.gimap.features.fitting.application.single_fit import FitModel, new_component
    from tests.test_fit_page_predict import _sphere_file

    monkeypatch.delenv("GIMAP_ML1D_NETWORK", raising=False)
    assert page.open_curve(_fit_input(tmp_path / "previous_fit_input.dat"))
    _mark_cut(page)
    assert page.open_curve(_sphere_file(tmp_path))
    page.set_model(FitModel((new_component("sphere", radius=3.0),)))
    page.run_fit("predict")
    _wait(page)
    assert page.session.solutions, page.status_label.text()
    best = page.session.solutions[0]
    assert best.diagnostics["measured_qz"] is None
    assert not best.diagnostics["reflected_beam"]
    assert "qzR_cov:R_1" not in best.flags
    assert best.model.components[0].value("R") == pytest.approx(4.0, rel=0.05)

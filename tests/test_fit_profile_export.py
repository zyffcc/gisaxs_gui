"""One reproducible delivery for the selected χ² profile, distinct from the ordinary fit."""
import hashlib
import json
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QFileDialog

from tests.test_fit_page import _curve_file, _page, _wait


@pytest.fixture
def profiled(tmp_path):
    page = _page()
    try:
        page.open_curve(_curve_file(tmp_path))
        page.set_model(page.session.model.with_values({(0, "R"): 5.5, (0, "D"): 42.0}))
        page.run_fit("local")
        _wait(page)
        page.show_uncertainty()
        page.uncertainty_tabs.setCurrentIndex(1)
        page.profile_parameter.setCurrentIndex(page.profile_parameter.findText("R_1", Qt.MatchStartsWith))
        page.profile_points.setValue(7)
        page.run_profile()
        assert page.tasks.wait(90)
        QApplication.processEvents()
        assert page.profile_save.isEnabled()
        yield page
    finally:
        page.dispose()


def test_save_selected_profile_and_read_back_all_points(profiled, tmp_path, monkeypatch):
    page = profiled
    target = tmp_path / "out"
    target.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(target))
    page.profile_save.click()
    folder, = target.iterdir()
    assert folder.is_dir() and len(list(folder.iterdir())) == 3
    assert page.profile_delivery.isVisibleTo(page.uncertainty_dialog)
    assert folder.name in page.profile_saved.text() and str(folder) in page.profile_saved.toolTip()
    assert page.profile_open_folder.isEnabled()
    png, = folder.glob("*.png")
    csv, = folder.glob("*.csv")
    record = json.loads(next(folder.glob("*.json")).read_bytes())
    profile = record["profile"]
    assert png.read_bytes().startswith(b"\x89PNG")
    assert record["curve"]["source"]["sha256"] == hashlib.sha256(Path(page.session.curve.path).read_bytes()).hexdigest()
    assert profile["parameter"] == "R_1" and profile["unit"] == "nm"
    assert profile["dof"] == record["points"]["count"] - page.session.result.free
    assert profile["scale"] == pytest.approx(profile["best_total"] / profile["dof"])
    # what χ² is: the total over the fitted points, with residuals divided by the file's σ
    assert profile["points"] == record["points"]["count"] and profile["free_parameters"] == page.session.result.free
    assert "total" in profile["chi2_definition"] and "not reduced" in profile["chi2_definition"]
    assert profile["residual_definition"] == "(I - model) / sigma" and profile["sigma_weighted"] is True
    header = csv.read_text(encoding="utf-8").splitlines()[2]
    assert "total, not reduced" in header and f"dof {profile['dof']}" in header and "(I - model) / sigma" in header
    rows = np.loadtxt(csv, delimiter=",", comments="#", usecols=(0, 1, 2))
    assert len(rows) == len(profile["grid"]) == 7
    np.testing.assert_array_equal(rows[:, 0], [item["value"] for item in profile["grid"]])
    np.testing.assert_array_equal(rows[:, 2], (rows[:, 1] - profile["best_total"]) / profile["scale"])
    assert all(r["parameters"]["R_1"] == r["value"] and r["status"] for r in profile["grid"])
    assert profile["interval"][0] < profile["best_value"] < profile["interval"][1]
    page.profile_save.click()
    assert len(list(target.iterdir())) == 2
    page.profile_points.setValue(11)
    assert not page.profile_save.isEnabled() and not page.save_profile_dialog(target)
    assert page.profile_delivery.isHidden()


def test_the_profile_states_its_residual_for_each_weighting():
    from types import SimpleNamespace

    from src.gimap.features.fitting.application.profile_record import residual_definition

    sigma = np.ones(3)
    assert residual_definition(SimpleNamespace(sigma=sigma, weight_mode="file")) == ("(I - model) / sigma", True)
    assert residual_definition(SimpleNamespace(sigma=sigma, weight_mode="relative")) == ("(I - model) / I", False)
    assert residual_definition(SimpleNamespace(sigma=sigma, weight_mode="poisson")) == ("(I - model) / sqrt(I)", False)
    assert residual_definition(SimpleNamespace(sigma=None, weight_mode="file")) == ("ln(I) - ln(model)", False)


def test_save_rechecks_the_selection_after_choosing_the_folder(profiled, tmp_path, monkeypatch):
    page = profiled
    def changed(*args):
        page.profile_parameter.setCurrentIndex((page.profile_parameter.currentIndex() + 1) % page.profile_parameter.count())
        return str(tmp_path)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", changed)
    page.profile_save.click()
    assert not page.profile_save.isEnabled() and not list(tmp_path.rglob("*.png"))


def test_stopped_profile_does_not_offer_an_interval_or_delivery(profiled):
    page = profiled
    partial = replace(page._profile_result, stopped=True)
    page._profile_done(partial, page._profile_context)
    assert not page.profile_save.isEnabled()
    assert "68 % interval" not in page.profile_result.text()


def test_profile_figure_failure_leaves_no_partial_set(profiled, tmp_path, monkeypatch):
    from src.gimap.features.fitting.presentation.single import profile_export
    def fail(*args, **kwargs):
        raise OSError("no space")
    monkeypatch.setattr(profile_export, "save_figure", fail)
    target = tmp_path / "out"
    target.mkdir()
    assert not profiled.save_profile_dialog(target)
    assert not list(target.iterdir())
    assert "no space" in profiled.profile_saved.text() and not profiled.profile_open_folder.isEnabled()

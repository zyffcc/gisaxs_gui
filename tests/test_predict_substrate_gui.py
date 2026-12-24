"""Substrate input follows both Predict entry points, their saved settings, and the fitted model report."""

import numpy as np
import pytest

from src.gimap.features.fitting.application.single_fit import FitData, FitModel, evaluate, fit_record, new_component
from src.gimap.features.fitting.application.single_predict import predict_request
from src.gimap.features.fitting.application.substrate_level import batch_geometry, prediction_model
from src.gimap.features.fitting.infrastructure.reproduce_fit import predict_options
from src.gimap.features.fitting.presentation.predict_substrate import PredictSubstrateDialog
from src.gimap.features.fitting.presentation.workflow_v5_dialog import WorkflowV5Dialog


def test_typed_film_in_predict_and_batch_uses_the_same_geometry():
    dialog = PredictSubstrateDialog({}, batch=True)
    try:
        assert dialog.cut() == {}
        dialog.support.setCurrentIndex(dialog.support.findData("custom"))
        dialog.beam_unit.setCurrentIndex(dialog.beam_unit.findData("energy"))
        dialog.beam.setText("12")
        dialog.incidence.setText("0.45")
        dialog.exit.setText("0.18")
        dialog.delta.setText("3.4e-6")
        dialog.beta.setText("2.2e-8")
        dialog.coated.setChecked(True)
        dialog.thickness.setText("90")
        dialog.layer_delta.setText("1.6e-6")
        dialog.layer_beta.setText("5e-10")
        assert dialog.ok.isEnabled()
        cut = dialog.cut()
        assert cut["grazing"]["wavelength"] == pytest.approx(1.239841984 / 12)
        assert cut["substrate"]["layers"] == [{"thickness_nm": 90., "delta": 1.6e-6, "beta": 5e-10}]
        dialog.thickness.clear()
        assert not dialog.ok.isEnabled()
    finally:
        dialog.deleteLater()
    batch = WorkflowV5Dialog(options={"predict_cut": cut, "cut_qz": 0.4}, settings_only=True)
    try:
        assert not batch.cut_qz.isEnabled()
        saved = batch.options()["predict_cut"]
        assert saved == cut
    finally:
        batch.deleteLater()
    model = prediction_model(FitModel((new_component("vertical_cylinder", radius=5., heights=True),)), cut)
    q = np.linspace(0.1, 1.2, 30)
    data = FitData(q, evaluate(model, q), np.ones_like(q))
    options = predict_options(predict_request(data, model, "model").payload)
    settings = batch_geometry(saved)
    assert settings["substrate"] == options["substrate"]
    assert settings["qz"] == options["qz"] and settings["qz_minus"] == options["qz_minus"]
    upright = model.components[0]
    assert options["upright_heights"]["1"] == dict(h=upright.value("h"), sigma_h=upright.value("sigma_h"),
                                                   law=upright.law, coupling=upright.coupling)
    record = fit_record(model, data, None, side="mean", q_range=None, result=None, include_recipe=False)
    assert record["sphere_model"].startswith("four-term DWBA on 90 nm")
    assert record["model"]["substrate"] == cut["substrate"]


def test_substrate_needs_two_angles_and_the_material_table_needs_an_in_range_energy():
    dialog = PredictSubstrateDialog({"substrate": {"material": "Si"},
                                    "grazing": {"alpha_i": 0.35, "wavelength": 0.1}})
    try:
        assert not dialog.ok.isEnabled() and "both cut angles" in dialog.note.text()
        dialog.exit.setText("0.14")
        assert dialog.ok.isEnabled()
        dialog.beam.setText("1.0")
        assert not dialog.ok.isEnabled() and "4.9–30 keV" in dialog.note.text()
        dialog.support.setCurrentIndex(dialog.support.findData(""))
        assert dialog.ok.isEnabled() and "substrate" not in dialog.cut()
    finally:
        dialog.deleteLater()


def test_curve_record_and_model_geometry_are_separate_and_do_not_leak(tmp_path, monkeypatch):
    from tests.test_handover import _fit_input
    from tests.test_project import _window
    from src.gimap.features.fitting.application.single_predict import cut_geometry

    path = _fit_input(tmp_path / "horizontal_fit_input.dat")
    body = path.read_text(encoding="utf-8").replace('# observation: {', '# geometry: distance 800 mm, wavelength 1.25 A, alpha_i 0.32 deg\n'
                                  '# observation: {"alpha_i_deg": 0.32, ')
    path.write_text(body, encoding="utf-8")
    window = _window()
    try:
        page = window.components.fitting_workspace.fit_page
        assert page.open_curve(path)
        initial = page.session.model
        assert cut_geometry(initial) == (0., {})

        def copy(dialog):
            assert "0.32°" in dialog.record_note.text() and "0.125 nm" in dialog.record_note.text()
            assert "counts/pixel" in dialog.record_note.text()
            assert "qz = 0" in dialog.level_note.text()
            dialog.beam_unit.setCurrentIndex(dialog.beam_unit.findData("energy"))
            dialog.copy_record.click()
            assert dialog.beam_unit.currentData() == "wavelength"
            assert float(dialog.beam.text()) == .125 and float(dialog.incidence.text()) == .32
            assert float(dialog.exit.text()) == 0 and not dialog.support.currentData()
            assert "Born" in dialog.level_note.text()
            return 0

        monkeypatch.setattr(PredictSubstrateDialog, "exec_", copy)
        page.edit_predict_cut()
        assert page.session.model == initial

        def accept(dialog):
            copy(dialog)
            return 1

        monkeypatch.setattr(PredictSubstrateDialog, "exec_", accept)
        page.edit_predict_cut()
        assert cut_geometry(page.session.model)[0] == pytest.approx(2 * np.pi / .125 * np.sin(np.deg2rad(.32)))
        saved = page.project_state()
        assert page.open_curve(_fit_input(tmp_path / "other_fit_input.dat"))
        def other(dialog):
            assert dialog.copy_record.isHidden() and "0.32" not in dialog.record_note.text()
            return 0
        monkeypatch.setattr(PredictSubstrateDialog, "exec_", other)
        page.edit_predict_cut()
        assert not page.apply_project_state(saved)
        assert page.session.model.globals["alpha_i"].value == .32
        def reopened(dialog):
            assert "0.32°" in dialog.record_note.text()
            assert float(dialog.incidence.text()) == .32 and float(dialog.beam.text()) == .125
            return 0
        monkeypatch.setattr(PredictSubstrateDialog, "exec_", reopened)
        page.edit_predict_cut()
    finally:
        window.close()


def test_a_top_layer_of_a_table_material_takes_its_constants_at_the_beam_energy():
    """A thermally oxidised wafer: Si below 300 nm of SiO₂. Choosing SiO₂ fills the layer's δ and β from the material
    table at the beam's λ (read only), the cut keeps the table's values, and a saved cut shows SiO₂ chosen again."""
    from src.gimap.features.fitting.application.substrate_level import Substrate

    dialog = PredictSubstrateDialog({})
    try:
        dialog.support.setCurrentIndex(dialog.support.findData("Si"))
        dialog.beam.setText("0.1")
        dialog.incidence.setText("0.4")
        dialog.exit.setText("0.2")
        dialog.coated.setChecked(True)
        dialog.thickness.setText("300")
        assert dialog.layer_material.currentData() == "custom" and not dialog.layer_delta.isReadOnly()
        dialog.layer_material.setCurrentIndex(dialog.layer_material.findData("SiO2"))
        delta, beta = Substrate("SiO2").optical(0.1)
        assert dialog.layer_delta.isReadOnly() and float(dialog.layer_delta.text()) == pytest.approx(delta, rel=1e-5)
        cut = dialog.cut()
        assert cut["substrate"]["layers"] == [{"thickness_nm": 300.0, "delta": delta, "beta": beta, "material": "SiO2"}]
        known = Substrate.from_dict(cut["substrate"])  # (named: its δ and β follow a later energy)
        assert known.layers_at(0.154)[0].delta == pytest.approx(Substrate("SiO2").optical(0.154)[0])
        assert known.label.startswith("300 nm SiO")
        dialog.beam_unit.setCurrentIndex(dialog.beam_unit.findData("energy"))  # 12.4 keV: the same λ
        assert float(dialog.layer_delta.text()) == pytest.approx(delta, rel=1e-5)
        dialog.beam.setText("40")  # beyond the table
        assert not dialog.ok.isEnabled() and "4.9–30 keV" in dialog.note.text()
    finally:
        dialog.deleteLater()
    again = PredictSubstrateDialog(cut)
    try:
        assert again.coated.isChecked() and again.layer_material.currentData() == "SiO2"
    finally:
        again.deleteLater()

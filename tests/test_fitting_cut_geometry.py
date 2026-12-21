"""A horizontal GISAXS cut sent from Analyze carries its geometry (αi, αf, λ) into Fitting.

Predict parameters takes the cut's level from Model's αi, αf and λ (Physics and Methods 9.13): without them it fits the
effective interface at q_z = 0, which can miss the curve's shape by far. Analyze therefore records the exit angle of the
horizontal cut with every fit input, and Fitting takes the three values when it opens such a cut, says so under the
method, and takes them away again for a curve that has none, unless the person entered them.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.fitting.application.substrate_level import (cut_geometry_of, recorded_cut_geometry,
                                                                     with_cut_geometry)

CUT = {"source": "native_detector_columns", "cut": "horizontal", "alpha_i_deg": 0.4, "alpha_f_deg": 0.21,
       "wavelength_nm": 0.1}


def _with_record(path: Path, **record) -> Path:
    text = path.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("# observation: "))
    observation = {**json.loads(line[len("# observation: "):]), **record}
    path.write_text(text.replace(line, "# observation: " + json.dumps(observation, sort_keys=True)), encoding="utf-8")
    return path


def test_a_record_gives_the_cut_geometry_only_with_all_three_values():
    assert recorded_cut_geometry(CUT) == {"alpha_i": 0.4, "alpha_f": 0.21, "wavelength": 0.1}
    assert recorded_cut_geometry({k: v for k, v in CUT.items() if k != "cut"}) is not None  # older horizontal records
    for missing in ("alpha_i_deg", "alpha_f_deg", "wavelength_nm"):
        assert recorded_cut_geometry({k: v for k, v in CUT.items() if k != missing}) is None
    assert recorded_cut_geometry({**CUT, "alpha_i_deg": 0.0}) is None  # a cut made without αi
    assert recorded_cut_geometry({**CUT, "alpha_f_deg": True}) is None
    assert recorded_cut_geometry({**CUT, "cut": "vertical"}) is None
    assert recorded_cut_geometry({**CUT, "source": "radial_bins"}) is None
    assert recorded_cut_geometry(None) is None


def test_model_takes_the_geometry_and_keeps_its_other_values():
    from src.gimap.features.fitting.application.single_fit import FitModel

    model = FitModel()
    taken = with_cut_geometry(model, recorded_cut_geometry(CUT))
    assert cut_geometry_of(taken) == {"alpha_i": 0.4, "alpha_f": 0.21, "wavelength": 0.1}
    assert taken.substrate is None and taken.components == model.components
    assert cut_geometry_of(with_cut_geometry(taken, cut_geometry_of(model))) == cut_geometry_of(model)


def test_the_exit_angle_of_the_horizontal_cut_is_the_one_both_cuts_records():
    from src.gimap.features.analyze.application import both_cuts
    from src.gimap.features.analyze.application.export_record import horizontal_exit_angle
    from src.gimap.features.analyze.domain.models import Curve as AnalyzeCurve
    from src.gimap.shared.geometry import DetectorGeometry

    geometry = DetectorGeometry(distance_m=2.0, pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, beam_center_x_px=500.0,
                                beam_center_y_px=900.0, wavelength_angstrom=1.045, incidence_deg=0.3)
    x = np.linspace(0.01, 0.1, 20)
    horizontal = AnalyzeCurve("horizontal", "Horizontal cut I(qy)", x, x * 0 + 5, x * 0 + 1, np.ones(20, int),
                              "qy (Å⁻¹)", region={"rows": (783, 793), "center_row": 788.0})
    vertical = AnalyzeCurve("vertical", "Vertical cut I(qz)", x, x * 0 + 5, x * 0 + 1, np.ones(20, int), "qz (Å⁻¹)",
                            region={"columns": (590, 600), "center_column": 595.0})
    reduction = SimpleNamespace(curve=lambda key: {"horizontal": horizontal, "vertical": vertical}.get(key))
    analysis = SimpleNamespace(reduction=reduction, geometry=geometry, kind="gisaxs")
    exit_angle = horizontal_exit_angle(analysis)
    assert exit_angle == both_cuts.cut_geometry(analysis)["horizontal_alpha_f_deg"]
    assert exit_angle == pytest.approx(math.degrees(math.atan(112 * 172e-6 / 2.0)) - 0.3)
    assert horizontal_exit_angle(SimpleNamespace(reduction=reduction, geometry=None, kind="gisaxs")) is None
    assert horizontal_exit_angle(SimpleNamespace(reduction=reduction, geometry=geometry, kind="giwaxs")) is None


def test_send_to_fitting_of_a_public_frame_records_the_exit_angle(tmp_path):
    from tests.test_analyze_workspace import GALAXI, _done, _public_page

    if not GALAXI.is_file():
        pytest.skip("public test frames (tests/data/external) are not available")
    from src.gimap.features.analyze.application import both_cuts
    from src.gimap.features.fitting.application import LoadCurveRequest
    from src.gimap.features.fitting.infrastructure.adapters.local_files import LocalCurveRepository

    page = _public_page()
    try:
        page.choose_mode("gisaxs")
        page.add_paths([str(GALAXI)])
        _done(page)
        model = page.view_model
        written = model.frame_tools().export.fit_input(model.state.analysis, tmp_path)
        observation = LocalCurveRepository().load(LoadCurveRequest(written, "angstrom")).observation
        geometry = recorded_cut_geometry(observation)
        assert geometry is not None and geometry["alpha_i"] == 0.463 and geometry["wavelength"] == 0.134
        assert geometry["alpha_f"] == both_cuts.cut_geometry(model.state.analysis)["horizontal_alpha_f_deg"] > 0
    finally:
        page.dispose()
        page.close()


def test_fitting_takes_the_cut_geometry_says_so_and_gives_it_back_for_a_plain_curve(tmp_path, monkeypatch):
    from src.gimap.features.fitting.presentation.predict_substrate import PredictSubstrateDialog
    from tests.test_fit_page import _page
    from tests.test_handover import _fit_input

    cut = _with_record(_fit_input(tmp_path / "cut_fit_input.dat"), **CUT)
    plain = _fit_input(tmp_path / "plain_fit_input.dat")  # a cut with no angles recorded (an older file)
    page = _page()
    try:
        before = cut_geometry_of(page.session.model)
        assert before["alpha_i"] == before["alpha_f"] == 0
        assert page.open_curve(cut)
        assert cut_geometry_of(page.session.model) == {"alpha_i": 0.4, "alpha_f": 0.21, "wavelength": 0.1}
        note = page.predict_substrate_note
        assert not note.isHidden() and "Cut from Analyze" in note.text() and "0.21°" in note.text()
        assert "two paths" in note.text() and page.reflected_beam.isHidden()
        assert "as Analyze recorded it" in page.log_view.toPlainText()

        assert page.open_curve(plain)
        assert cut_geometry_of(page.session.model) == before
        assert note.isHidden() and not page.reflected_beam.isHidden()
        assert "has no recorded cut geometry" in page.log_view.toPlainText()

        # Entered in Cut geometry and substrate…, the angles are the person's: a plain curve keeps them.
        assert page.open_curve(cut)

        def entered(dialog):
            dialog.exit.setText("0.25")
            return 1

        monkeypatch.setattr(PredictSubstrateDialog, "exec_", entered)
        page.edit_predict_cut()
        assert page.session.model.globals["alpha_f"].value == 0.25
        assert "not the Analyze record of this curve (αi 0.4°, αf 0.21°, λ 0.1 nm)" in note.text()  # said, in colour
        assert note.property("gimapRole") == "warning"
        assert page.open_curve(plain)
        assert page.session.model.globals["alpha_f"].value == 0.25
        assert note.text().startswith("Cut: αi 0.4°") and "Analyze record" not in note.text()  # no record to differ
    finally:
        page.dispose()
        page.deleteLater()


def test_the_dialog_copies_the_recorded_exit_angle_too(tmp_path, monkeypatch):
    from src.gimap.features.fitting.presentation.predict_substrate import PredictSubstrateDialog
    from tests.test_fit_page import _page
    from tests.test_handover import _fit_input

    page = _page()
    try:
        assert page.open_curve(_with_record(_fit_input(tmp_path / "cut_fit_input.dat"), **CUT))

        def copy(dialog):
            assert "αf 0.21°" in dialog.record_note.text()
            dialog.exit.setText("0")
            dialog.copy_record.click()
            assert float(dialog.exit.text()) == 0.21 and float(dialog.incidence.text()) == 0.4
            assert dialog.copy_record.text() == "Copy αi, αf and λ to model fields"
            return 0

        monkeypatch.setattr(PredictSubstrateDialog, "exec_", copy)
        page.edit_predict_cut()
    finally:
        page.dispose()
        page.deleteLater()


def test_a_prediction_that_left_points_below_its_window_is_drawn_over_the_points_it_fitted(tmp_path):
    from src.gimap.features.fitting.presentation.single.session import Solution
    from tests.test_fit_page import _page
    from tests.test_handover import _fit_input

    page = _page()
    try:
        assert page.open_curve(_with_record(_fit_input(tmp_path / "cut_fit_input.dat"), **CUT))
        data = page._data()
        start = float(np.sort(data.q)[2])  # Predict fitted from the third point on
        solution = Solution(page.session.model, 1.2, "Predict parameters · sphere (S)", 0.0, probability=1.0,
                            points=(data.q.size - 2, data.q.size, 2, 0), q_min=start)
        page.session.solutions, page.session.solutions_selection = [solution], page.session.selection()
        page._redraw()
        assert page.window_start() == start
        names = [name for name, _x, _y in page.plot._curves]
        grey = next(x for name, x, _y in page.plot._curves if name == "below the network's q window")
        assert grey.size == 2 and np.all(grey < start)
        model_q = next(x for name, x, _y in page.plot._curves if name == "model")
        assert model_q.min() >= start and "measured" in names
        residual_q = next(x for name, x, _y in page.residual_plot._curves if name == "residual")
        assert residual_q.size == data.q.size - 2 and residual_q.min() >= start

        # Another model in Model (Refine, an edit): every point again.
        page.session.model = page.session.model.with_parameter(("globals", "background"), value=3.0)
        page._redraw()
        assert page.window_start() is None
        assert "below the network's q window" not in [name for name, _x, _y in page.plot._curves]
    finally:
        page.dispose()
        page.deleteLater()

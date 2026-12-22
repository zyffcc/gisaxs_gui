"""A cut that Analyze's automatic analysis fitted on a substrate (given as an answer, in the notes or the file's
header) keeps that substrate when it is sent to Fitting: Model takes it with the cut's angles, so that Predict uses the
four-term DWBA there too instead of the two paths with a free reflection. A substrate taken so is the curve's: the next
curve replaces it with its own or removes it; a substrate the person set in Model stays."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

from tests.test_fitting_cut_geometry import CUT, _with_record

COATED = {"material": "Si", "layers": [{"thickness_nm": 2.0, "delta": 4.0e-6, "beta": 1.0e-8}]}


def _cut(tmp_path, name):
    from tests.test_handover import _fit_input

    return _with_record(_fit_input(tmp_path / f"{name}_fit_input.dat"), **CUT)


def test_model_takes_the_substrate_of_the_curve_and_gives_it_back_with_the_next(tmp_path) -> None:
    from tests.test_fit_page import _page

    page = _page()
    try:
        assert page.open_curve(_cut(tmp_path, "first"), substrate={"material": "Si"})
        assert page.session.model.substrate.material == "Si"
        assert "automatic analysis of this frame" in page.log_view.toPlainText()
        assert "on Si" in page.predict_substrate_note.text() and "two paths" not in page.predict_substrate_note.text()
        assert page.open_curve(_cut(tmp_path, "second"), substrate={"material": "glass"})  # another sample
        assert page.session.model.substrate.material == "glass"  # (not Si left from the curve before)
        assert page.open_curve(_cut(tmp_path, "third"))  # fitted on no substrate
        assert page.session.model.substrate is None and "is removed" in page.log_view.toPlainText()
        assert page.open_curve(_cut(tmp_path, "coated"), substrate=COATED)  # a top layer comes along
        assert page.session.model.substrate.layers and page.session.model.substrate.layers[0].thickness_nm == 2.0
    finally:
        page.close()


def test_a_substrate_the_person_set_stays(tmp_path) -> None:
    from src.gimap.features.fitting.domain.substrates import Substrate
    from tests.test_fit_page import _page

    page = _page()
    try:
        assert page.open_curve(_cut(tmp_path, "first"), substrate={"material": "Si"})
        page.session.model = dataclasses.replace(page.session.model, substrate=Substrate("Au"))  # (the person's)
        assert page.open_curve(_cut(tmp_path, "second"), substrate={"material": "glass"})
        assert page.session.model.substrate.material == "Au" and "Model keeps Au" in page.log_view.toPlainText()
        assert page.open_curve(_cut(tmp_path, "third"))
        assert page.session.model.substrate.material == "Au"
        plain = _cut(tmp_path, "unknown")
        assert page.open_curve(plain, substrate={"material": "no_such_material"})  # an unknown record: none taken
        assert page.session.model.substrate.material == "Au"
    finally:
        page.close()


def test_send_to_fitting_gives_model_the_substrate_of_the_run_on_the_frame(tmp_path, monkeypatch) -> None:
    from tests.test_fitting_presentation import _fitting_window

    monkeypatch.setattr("src.gimap.features.fitting.presentation.single.predict.network_available", lambda: True)
    _app, window = _fitting_window()
    try:
        components = window.components
        components.guided = SimpleNamespace(fit_substrate=lambda: {"material": "Si"})
        (tmp_path / "sample" / "gimap_analysis").mkdir(parents=True)
        cut = _cut(tmp_path / "sample" / "gimap_analysis", "cut")
        components._send_curve_to_fitting(cut, "mean")
        assert components.fitting_workspace.fit_page.session.model.substrate.material == "Si"
    finally:
        window.close()


def test_the_guided_run_says_its_substrate_only_for_its_own_frame() -> None:
    from src.gimap.features.assistant.presentation import GuidedAnalysis
    from tests.test_analyze_workspace import _app

    _app()
    guided = GuidedAnalysis(lambda: None)
    try:
        assert guided.fit_substrate() is None
        guided.report = {"ok": True, "gisaxs": {"fit": {"substrate": COATED}}}
        assert guided.fit_substrate() == COATED  # the whole record, its top layer too
        guided.report = {"ok": True, "gisaxs": {"fit": {}}}  # fitted without a substrate
        assert guided.fit_substrate() is None
    finally:
        guided.deleteLater()

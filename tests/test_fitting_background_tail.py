"""A curve made with a background frame subtracted opens in Fitting without the beam tail.

The background frame was measured with the same beam, so it held the beam's tail and its subtraction took the tail
away too. A free Tail A then only sits at its zero bound and trades with the scale (r close to −1). Analyze writes
``background_subtracted`` into the fit input's ``# observation:`` record; Fitting opens such a curve with the starting
model's tail off (A = 0, fixed) and says so, and the next curve without a subtracted background gets the tail back;
a model the person edited stays as it is (Physics and Methods 9.6).
"""

from __future__ import annotations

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
        assert not page.model_editor.row(("globals", "res_amplitude")).free.isChecked()  # Model shows it
        assert "Beam tail off" in page._status_text() and "Tail A" in page.log_view.toPlainText()

        assert page.open_curve(plain)  # the next curve without a background frame: the tail as before
        assert page.session.model.globals["res_amplitude"].free
        assert page.model_editor.row(("globals", "res_amplitude")).free.isChecked()
        assert "Beam tail fitted again" in page._status_text()
        assert page.open_curve(plain) and "Beam tail" not in page._status_text()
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
        assert page.open_curve(plain)
        tail = page.session.model.globals["res_amplitude"]
        assert not tail.free and tail.value == 2.0 and "Beam tail" not in page._status_text()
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

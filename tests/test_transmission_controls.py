"""In transmission there is no incidence angle and no film surface (``bindings/options._sync_grazing_controls``).

The αi field, Keep entered αi, the sample roll ψ and the film's refraction (αc) are greyed out on a transmission
frame, each saying why first in its tooltip, and come back with a grazing-incidence frame. They are greyed out, not
hidden: the technique can change from one frame to the next. The halves of Send to Fitting are a GISAXS choice only.
After a switch of language the reason and the control's own tooltip are both in the new language. The frames are
invented counts.
"""

from __future__ import annotations

from tests.test_background_scale import _page

GRAZING_ONLY = ("incidence_spin", "incidence_lock_check", "sample_roll_spin", "refraction_check",
                "critical_angle_composition_button")


def _settle(page) -> None:
    from PyQt5.QtWidgets import QApplication

    assert page.tasks.wait(20)
    QApplication.processEvents()


def test_the_grazing_incidence_controls_are_greyed_out_in_transmission_and_say_why(tmp_path, qt_application):
    from src.gimap.features.analyze.presentation.bindings.incidence import NOT_IN_TRANSMISSION

    page = _page(tmp_path)
    try:
        page.add_paths([tmp_path / "film.cbf"])
        _settle(page)
        assert page.view_model.state.analysis.kind == "giwaxs"
        for name in GRAZING_ONLY:
            widget = getattr(page, name)
            assert widget.isEnabled() and not widget.toolTip().startswith(NOT_IN_TRANSMISSION), name
        own = {name: getattr(page, name).toolTip() for name in GRAZING_ONLY}
        page.view_model.set_mode("transmission")
        page.add_paths([tmp_path / "substrate.cbf"])
        _settle(page)
        assert page.view_model.state.analysis.kind == "transmission"
        for name in GRAZING_ONLY:
            widget = getattr(page, name)
            assert not widget.isEnabled(), name
            assert widget.toolTip().startswith(NOT_IN_TRANSMISSION), name
        assert not page.critical_angle_spin.isEnabled()
        assert not any(action.isEnabled() for action in page.fit_side_actions.values())  # I(q) sent: no halves
        page.view_model.set_mode("giwaxs")
        page.add_paths([tmp_path / "film.cbf"])
        _settle(page)
        for name in GRAZING_ONLY:
            widget = getattr(page, name)
            assert widget.isEnabled() and widget.toolTip() == own[name], name
        assert not any(action.isEnabled() for action in page.fit_side_actions.values())  # GIWAXS: I(q) too
    finally:
        page.dispose()


def test_the_reason_follows_a_switch_of_language(tmp_path, qt_application):
    from src.gimap.app.presentation.i18n import apply_language, tr
    from src.gimap.features.analyze.presentation.bindings.incidence import NOT_IN_TRANSMISSION

    page = _page(tmp_path)
    try:
        page.add_paths([tmp_path / "film.cbf"])
        _settle(page)
        own = page.sample_roll_spin.toolTip()
        page.view_model.set_mode("transmission")
        page.add_paths([tmp_path / "substrate.cbf"])
        _settle(page)
        apply_language("zh", roots=[page])
        page.refresh_language()  # as the main window does after the switch
        chinese = page.sample_roll_spin.toolTip()
        assert chinese == tr(NOT_IN_TRANSMISSION) + "\n" + tr(own) and chinese.startswith("透射测量不用")
        apply_language("en", roots=[page])
        page.refresh_language()
        assert page.sample_roll_spin.toolTip() == NOT_IN_TRANSMISSION + "\n" + own
        apply_language("zh", roots=[page])
        page.view_model.set_mode("giwaxs")
        page.add_paths([tmp_path / "film.cbf"])
        _settle(page)
        assert page.sample_roll_spin.isEnabled() and page.sample_roll_spin.toolTip() == tr(own) != own
    finally:
        apply_language("en", roots=[page])
        page.dispose()

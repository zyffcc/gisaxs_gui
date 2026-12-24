"""Absorption in the film: thickness and attenuation length start as “required”, never as another film's values; the
correction waits for them and says what it waits for."""

from __future__ import annotations


def test_ticking_absorption_applies_nothing_until_both_lengths_are_entered(qt_application) -> None:
    from src.gimap.features.analyze.presentation.views.film_controls import (
        LENGTHS_HINT, THICKNESS_HINT, FilmControls,
    )

    widget = FilmControls()
    try:
        widget.check.setChecked(True)
        assert widget.thickness.text() == "required" and widget.attenuation.text() == "required"
        assert not any(widget.values().values())
        assert widget.hint.isVisibleTo(widget) and widget.hint.text() == LENGTHS_HINT
        widget.thickness.setValue(80.)
        assert not any(widget.values().values()) and widget.hint.text() == LENGTHS_HINT
        widget.attenuation.setValue(3.5)
        assert widget.values()["film_thickness_nm"] == 80. and widget.values()["attenuation_length_um"] == 3.5
        assert not widget.hint.isVisibleTo(widget)
        widget.forget_lengths()
        assert not any(widget.values().values())
        widget.model.setCurrentIndex(widget.model.findData("typed"))
        widget.delta.setText("3.1")
        widget.beta.setText("0.02")
        assert widget.values()["film_delta"] is not None  # (thick film limit: no thickness needed)
        widget.thick.setChecked(False)
        assert widget.values()["film_delta"] is None and widget.hint.text() == THICKNESS_HINT
        widget.thickness.setValue(250.)
        assert widget.values()["film_thickness_nm"] == 250. and widget.values()["film_delta"] is not None
    finally:
        widget.close()

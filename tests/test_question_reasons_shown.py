"""A question the results wait for says why under its field (the calibration of a frame whose standard's rings lie
off its lines, an energy …), not only in a tooltip; an optional offer keeps its reason in the tooltip."""
from __future__ import annotations

from PyQt5.QtWidgets import QLabel


def test_a_required_question_says_why_under_its_field(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_questions import AnswerForm

    form = AnswerForm(lambda: "")
    try:
        why = "The file name names Silver behenate (AgBH): the geometry was not made on this image"
        form.show_questions([{"item": "calibration file", "option": "calibration", "why": why,
                              "hint": "Calibrate on this image."}])
        reason = form.findChild(QLabel, "guidedReason_calibration")
        assert reason is not None and "the geometry was not made on this image" in reason.text()
        assert "Calibrate on this image." in form.fields["calibration"].toolTip()  # the hint stays in the tooltip
        form.show_questions([], substrate_level=3)  # an optional offer: its reason only in the tooltip
        assert form.findChild(QLabel, "guidedReason_substrate") is None
        assert "third level" in form.fields["substrate"].toolTip()
    finally:
        form.deleteLater()

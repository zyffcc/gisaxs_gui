"""After any GISAXS fit that was not given a particle shape, the shape is offered as an optional answer, so that a
run on a substrate can be given the shape too (the walkthrough could not give Si and spheres together: after the run
on Si the shape field was gone)."""

from __future__ import annotations


def test_the_shape_is_offered_beside_the_substrate_after_a_run_on_it(qt_application) -> None:
    from src.gimap.app.presentation.i18n import translate
    from src.gimap.features.assistant.presentation.guided_questions import SHAPE_FREE, AnswerForm
    from src.gimap.features.assistant.presentation.guided_text import required

    form = AnswerForm(lambda: "")
    try:
        form.show_questions([], substrate_level=3)
        assert set(form.fields) == {"particle_shape", "substrate"}
        assert "TEM, SEM" in form.fields["particle_shape"].toolTip() and not required(form._attention)
        form.fields["substrate"].setCurrentIndex(1)  # Si
        form.remember()
        form.show_questions([], substrate_level=4)  # the run on Si: both fields stay
        assert set(form.fields) == {"particle_shape", "substrate"}
        form.show_questions([], shape="sphere", substrate_level=4)  # spheres given too: kept, with its own reason
        assert "fitted with one population of this shape" in form.fields["particle_shape"].toolTip()
        form.show_questions([])  # no GISAXS fit (GIWAXS): no shape
        assert "particle_shape" not in form.fields
        assert translate(SHAPE_FREE, "zh") != SHAPE_FREE
    finally:
        form.deleteLater()

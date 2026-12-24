"""A fit given a substrate that misses the curve (χ²ᵣ above 10) names the likeliest cause first: a layer under the
particles the model leaves out, or another substrate; it says how to compare (Substrate set to Not known, χ²ᵣ of the
two runs) and where a known layer goes in Fitting. Without a substrate the general hint stays. The optional fields
say what an empty answer does. Invented fits."""

from __future__ import annotations

from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language, translate
from src.gimap.features.assistant.application.gisaxs_procedure import (
    POOR_FIT_HINT, POOR_SUBSTRATE_HINTS, SUBSTRATE_GIVEN, SUBSTRATE_IN_NOTES)


def _poor_run(**options):
    from src.gimap.features.assistant.application import (
        GOALS, PERMISSION_AUTO, AnalysisGoals, PipelineOptions, RunResults, StandardPipeline, ToolCatalog,
    )
    from tests.assistant_fakes import FakeWorkbench, q_curve
    from tests.test_gisaxs_particle_shape import _row

    class CutWorkbench(FakeWorkbench):
        def curve(self, key):
            return q_curve(key, 2)

        def status(self):
            return {**super().status(), "gisaxs": {"horizontal_source": "yoneda", "yoneda_alpha_f_deg": 0.15}}

    def fitter(q, intensity, sigma, **kwargs):
        scattering = ({"scattering": f"four-term DWBA on {kwargs['substrate']['material']}"}
                      if "substrate" in kwargs else {})
        return [{**_row(1, "sphere", 1.0), "best_chi2_weighted": 40.0, **scattering}]

    workbench = CutWorkbench(measurement="gisaxs")
    catalog = ToolCatalog(workbench, AnalysisGoals(tuple(GOALS), permission=PERMISSION_AUTO),
                          RunResults(status=workbench.status()), fitter=fitter)
    pipeline = StandardPipeline(catalog, PipelineOptions(**options))
    pipeline._fit()
    return pipeline._report()


def _fit_hints(report) -> list[str]:
    return [item.get("hint") for item in report["needs_attention"] if item.get("item") == "fit"]


def test_a_poor_fit_on_a_given_substrate_names_a_missing_layer_first() -> None:
    given = POOR_SUBSTRATE_HINTS[SUBSTRATE_GIVEN]
    assert _fit_hints(_poor_run(substrate="Si")) == [given]
    assert _fit_hints(_poor_run()) == [POOR_FIT_HINT]
    assert "Not known" in given and "Top layer" in given
    assert "不知道" in translate(given, "zh") and "表层薄膜" in translate(given, "zh")
    # a substrate from the notes has no field to set: the hint says to take it out of them
    noted = _fit_hints(_poor_run(notes="Ag particles\nsubstrate: Si"))
    assert noted == [POOR_SUBSTRATE_HINTS[SUBSTRATE_IN_NOTES]] and "out of them" in noted[0]
    assert all(translate(hint, "zh") != hint for hint in POOR_SUBSTRATE_HINTS.values())


def test_the_optional_fields_say_what_an_empty_answer_does(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_questions import NOT_KNOWN, OPTIONAL_TITLE, AnswerForm

    form = AnswerForm(lambda: "")
    try:
        form.show_questions([], substrate_level=3)
        assert form.title_label.text() == OPTIONAL_TITLE and "compare χ²ᵣ" in OPTIONAL_TITLE
        assert form.fields["substrate"].itemText(0) == NOT_KNOWN["substrate"]
        assert form.fields["particle_shape"].itemText(0) == NOT_KNOWN["particle_shape"]
        apply_language("zh")
        form.show_questions([], substrate_level=3)
        assert form.fields["substrate"].itemText(0) == "不知道（模型中不用基底）" and "χ²ᵣ" in form.title_label.text()
    finally:
        apply_language(DEFAULT_LANGUAGE)
        form.deleteLater()


def test_every_poor_fit_hint_names_a_shape_the_network_does_not_try() -> None:
    """Dome-shaped islands (hemispheroids) fitted as spheres miss the cut by far; with or without a substrate the
    point names that shape and where Fitting has it, in both languages."""
    for hint in (POOR_FIT_HINT, *POOR_SUBSTRATE_HINTS.values()):
        assert "other than the spheres and upright cylinders" in hint and "Hemispheroid in Fitting" in hint
        assert "半椭球" in translate(hint, "zh")

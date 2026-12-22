"""The substrate a person gives the automatic GISAXS fit in Results: offered when the fit did not know it (the third
level), kept while it was given, passed to the run, and withdrawn with Choose…."""
from __future__ import annotations

from PyQt5.QtWidgets import QComboBox

from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language


def test_a_fit_without_a_substrate_offers_one_and_a_given_one_keeps_its_field(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_questions import AnswerForm
    from src.gimap.features.assistant.presentation.guided_text import required, to_check

    form = AnswerForm(lambda: "")
    try:
        form.show_questions([], substrate_level=1)  # the angles not known: a substrate would not help
        assert "substrate" not in form.fields and set(form.fields) == {"particle_shape"}  # (the shape: at any level)
        form.show_questions([], substrate_level=3)
        field = form.fields["substrate"]
        assert isinstance(field, QComboBox) and not form.isHidden()
        assert [field.itemData(i) for i in range(field.count())] == ["", "Si", "SiO2", "glass", "Au", "kapton"]
        assert [field.itemText(i) for i in range(field.count())] == [
            "Not known (no substrate in the model)", "Si", "SiO₂", "Glass (plate)", "Au", "Kapton (polyimide)"]
        assert "third level" in field.toolTip() and form.title_label.text().startswith("Optional")
        assert not required(form._attention)  # optional: no question the results wait for
        field.setCurrentIndex(1)
        form.remember()
        assert form.answers["substrate"] == "Si"
        form.show_questions([], substrate_level=4)  # fitted on Si: the field stays, to change or withdraw
        field = form.fields["substrate"]
        assert field.currentData() == "Si" and "four-term DWBA" in field.toolTip()
        field.setCurrentIndex(0)
        form.remember()
        assert "substrate" not in form.answers
        form.show_questions([], substrate_level=4)  # a substrate of the notes or the file: no field to contradict it
        assert "substrate" not in form.fields
        assert to_check([]) == []  # the offer adds no point to check to the report
    finally:
        form.deleteLater()


def test_the_substrate_chosen_goes_to_the_run(qt_application, monkeypatch) -> None:
    from src.gimap.features.assistant.presentation import guided_analysis

    monkeypatch.setattr(guided_analysis, "detected_technique", lambda *_: None)
    stand_in = type("Guided", (), {})()
    stand_in.questions = type("Form", (), {"remember": lambda self: None})()
    stand_in.notes_edit = type("Notes", (), {"toPlainText": lambda self: ""})()
    stand_in._answers = {"substrate": "glass", "incidence_deg": "0.2"}
    stand_in._status = lambda: {}
    stand_in.peak_cap = None
    options = guided_analysis.GuidedAnalysis.options(stand_in)
    assert options.substrate == "glass" and options.incidence_deg == 0.2


def test_the_substrate_field_speaks_chinese(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_questions import AnswerForm

    apply_language("zh")
    form = AnswerForm(lambda: "")
    try:
        form.show_questions([], substrate_level=3)
        field = form.fields["substrate"]
        assert field.itemText(3) == "玻璃（平板玻璃）" and "第三级" in field.toolTip()
        assert form.form.labelForField(field).text() == "基底（GISAXS）"
    finally:
        form.deleteLater()
        apply_language(DEFAULT_LANGUAGE)


def _run(**options):
    """The GISAXS fit step of a run on a Yoneda cut with both angles known (invented values)."""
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

    asked = []

    def fitter(q, intensity, sigma, **kwargs):
        asked.append(kwargs.get("substrate"))
        scattering = {"scattering": f"four-term DWBA on {kwargs['substrate']['material']}"} if "substrate" in kwargs else {}
        return [{**_row(1, "sphere", 1.0), **scattering}]

    workbench = CutWorkbench(measurement="gisaxs")
    catalog = ToolCatalog(workbench, AnalysisGoals(tuple(GOALS), permission=PERMISSION_AUTO),
                          RunResults(status=workbench.status()), fitter=fitter)
    pipeline = StandardPipeline(catalog, PipelineOptions(**options))
    pipeline._fit()
    return pipeline._report(), asked


def test_the_substrate_chosen_fits_at_the_fourth_level_and_the_report_says_where_it_came_from() -> None:
    report, asked = _run(substrate="Si")
    assert asked == [{"material": "Si"}] and report["gisaxs"]["fit"]["substrate_level"] == 4
    decisions = {item["what"]: item["decision"] for item in report["decisions"]}
    assert decisions["substrate"] == "as given (Results: Substrate, or --substrate)"
    assert decisions["model fit"] == "at the fourth level"
    report, _ = _run(notes="substrate = SiO2")
    assert {item["what"]: item["decision"] for item in report["decisions"]}["substrate"] == "from the notes"
    report, asked = _run()  # no substrate: the third level, where Results offers the field
    assert asked == [None] and report["gisaxs"]["fit"]["substrate_level"] == 3
    assert "substrate" not in {item["what"] for item in report["decisions"]}

"""An αi entered from the frame's own estimate (Review αi ▸ Use frame αi) is named as such everywhere it is said —
the window, the run's Decisions and reasons, Results and the Methods text — with the nominal angle it replaced; it is
never “entered by hand” or “the user selected the nominal angle” (invented values)."""

from types import SimpleNamespace

import pytest

from src.gimap.app.presentation.i18n import apply_language, tr
from src.gimap.features.analyze.presentation.bindings import sample_roll
from src.gimap.features.assistant.application.giwaxs_summary import result_lines
from src.gimap.features.assistant.application.pipeline import PipelineOptions, StandardPipeline
from src.gimap.features.assistant.application.pipeline_roll import frame_entered_why, incidence_reason
from src.gimap.features.assistant.presentation.guided_angle import comparison_lines
from src.gimap.shared.geometry.sample_roll import RollMeasurement
from src.gimap.shared.methods_incidence import incidence_sentences
from src.gimap.shared.methods_text import methods_text, render
from tests.test_analyze_geometry_adjustment import page  # noqa: F401  (workspace with two memory-backed sources)
from tests.test_analyze_sample_roll import _incidence

ADOPTED = {"deg": 0.5013, "error_deg": 0.012, "method": "specular", "decision": "user_override", "applied_deg": None,
           "reference_deg": 0.075, "reference_source": "entered", "override_deg": 0.501,
           "override_source": "frame estimate", "replaced_deg": 0.075, "replaced_source": "entered",
           "used_estimators": ["specular"], "specular": {"deg": 0.5013, "error_deg": 0.012},
           "estimator_weights": {"specular": 1.0}}


def test_use_frame_alpha_names_the_frame_and_the_angle_it_replaced(page, monkeypatch):
    apply_language("en")
    model = page.view_model
    monkeypatch.setattr(sample_roll, "measure_frame_angles", lambda *_, **_options: (
        RollMeasurement(None, None, None, None, "unavailable"), _incidence("specular")))
    page._use_incidence(.075)
    assert page.tasks.wait(10)
    page.incidence_lock_check.setChecked(False)
    assert page.tasks.wait(10)
    page.measure_roll_button.click()
    assert page.tasks.wait(10)
    page.use_frame_incidence()
    assert page.tasks.wait(10)
    record = model.state.analysis.incidence_measurement
    assert record["override_source"] == "frame estimate"
    assert (record["replaced_deg"], record["replaced_source"]) == (pytest.approx(.075), "entered")
    assert page.automation().status()["incidence_replaced"] == {"deg": pytest.approx(.075), "source": "entered"}
    text = page.incidence_estimate_label.text()
    assert "Using the frame estimate, entered by request" in text and "It replaces the nominal 0.075°" in text
    lines = comparison_lines(record, model.state.analysis.geometry.incidence_deg)
    assert lines[0].startswith("Entered αi 0.5° · from the frame estimate")
    assert "It replaces αi 0.075° (Entered)" in lines
    assert "frame estimate, entered by request" in lines[-1] and "kept by request" not in lines[-1]
    # A value typed afterwards is the person's own: no frame source, nothing replaced.
    page._use_incidence(.3)
    assert page.tasks.wait(10)
    record = model.state.analysis.incidence_measurement
    assert record["override_source"] == "entered" and "replaced_deg" not in record
    assert page.automation().status()["incidence_replaced"] is None


def _values(status, notes=""):
    decided = []
    run = SimpleNamespace(options=PipelineOptions(notes=notes), _decide=lambda *item: decided.append(item))
    StandardPipeline._values(run, status)
    return run, {item[0]: item[1:] for item in decided}


def test_the_run_takes_the_frame_estimate_entered_over_the_notes_and_says_what_it_replaced():
    status = {"incidence_override": 0.501, "incidence_override_source": "frame estimate",
              "incidence_replaced": {"deg": 0.075, "source": "the notes"}}
    run, decided = _values(status, notes="perovskite film, alpha_i = 0.075 deg")
    assert run._incidence == pytest.approx(0.501) and run._incidence_source == "frame estimate"
    assert decided["incidence angle"] == ("αi = 0.501°", frame_entered_why(status["incidence_replaced"]))
    assert "replaces the noted 0.075°" in decided["incidence angle"][1]
    # Typed in the bar: the notes still win, as before.
    run, decided = _values({"incidence_override": 0.3, "incidence_override_source": "entered"},
                           notes="alpha_i = 0.075 deg")
    assert run._incidence == pytest.approx(0.075) and "from the notes" in decided["incidence angle"][1]


def test_the_report_reason_does_not_compare_the_frame_estimate_with_itself():
    reason = incidence_reason(ADOPTED)
    assert reason.startswith("Frame αi = 0.501 ± 0.012° (specular), entered in Analyze by request")
    assert "in place of the entered αi = 0.075°" in reason
    assert "selected the nominal angle" not in reason and "agree within" not in reason
    kept = dict(ADOPTED, override_source="entered", override_deg=0.075)
    kept.pop("replaced_deg")
    assert "The user selected the nominal angle." in incidence_reason(kept)


def test_results_say_the_nominal_angle_the_frame_estimate_replaced():
    lines = result_lines({"peaks": [], "peak_search": {"status": "ok"}, "incidence_measurement": ADOPTED,
                          "geometry": {"incidence_deg": 0.501}})
    assert "αi 0.501 ± 0.012° is the frame estimate, entered by request in place of the nominal 0.075°." in lines


@pytest.mark.parametrize(("change", "used", "said"), [
    ({}, 0.501, "measured on the frame from the specular reflection (0.501 ± 0.012°) and used in place of the "
                "nominal 0.075°."),
    ({"decision": "disagreement", "applied_deg": 0.5013, "override_source": "entered", "override_deg": 0.075,
      "used_estimators": ["specular", "horizon"], "horizon": {"deg": 0.49, "error_deg": 0.02}}, 0.5013,
     "from the specular reflection and the sample horizon (0.501 ± 0.012°) and used in place of the nominal 0.075°."),
    ({"decision": "measured", "applied_deg": 0.5013, "override_deg": None, "reference_deg": None}, 0.5013,
     "The incidence angle was measured on the frame from the specular reflection (0.501 ± 0.012°)."),
    ({"decision": "agreement", "override_source": "entered", "override_deg": 0.5}, 0.5,
     "The frame's own estimate from the specular reflection, 0.501 ± 0.012°, agrees with it."),
    ({"decision": "uncorroborated", "override_source": "entered", "override_deg": 0.075}, 0.075,
     "differs from it by more than three standard errors; q_z depends on which angle is right."),
])
def test_the_methods_text_says_where_the_incidence_angle_came_from(change, used, said):
    record = {**ADOPTED, **change}
    sentences = incidence_sentences(record, used)
    assert len(sentences) == 1 and said in render(sentences[0])
    full = {"measurement": "giwaxs", "incidence_measurement": record,
            "geometry": {"wavelength_angstrom": 0.6888, "distance_m": 0.25, "incidence_deg": used}}
    assert said in methods_text(full)
    assert said not in methods_text({**full, "incidence_measurement": None})
    apply_language("zh")
    try:
        chinese = methods_text(full, tr)
        assert "入射角" in chinese and "帧" in chinese and "{" not in chinese
    finally:
        apply_language("en")


def test_no_frame_estimate_or_no_feature_says_nothing():
    assert incidence_sentences({}, 0.2) == []
    assert incidence_sentences({"deg": None, "error_deg": None}, 0.2) == []
    assert incidence_sentences({**ADOPTED, "used_estimators": [], "estimator_weights": {}, "specular": None}, 0.5) == []


def test_an_estimate_from_the_yoneda_band_alone_names_the_material_it_rests_on():
    record = {"deg": 0.151, "error_deg": 0.022, "used_estimators": ["yoneda"], "estimator_weights": {"yoneda": 1.0},
              "yoneda": {"deg": 0.151, "error_deg": 0.022}, "yoneda_material": "PS", "critical_angle_deg": 0.1034,
              "decision": "agreement"}
    said = render(incidence_sentences(record, 0.2)[0])
    assert said == ("The frame's own estimate from the Yoneda band taken at the critical angle of PS (0.103°), "
                    "0.151 ± 0.022°, agrees with it.")

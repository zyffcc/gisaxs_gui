"""The particle shape a person gives the automatic GISAXS fit (Results: Particle shape; ``--shape``).

One cut of a broad size distribution often leaves the composition open: the network's one or two populations of
spheres and upright cylinders then place R in several places. A shape the person knows is fitted as one population of
it, the run asks for the shape when the model or the values are open, and a radius whose 68 % interval is not
calibrated at its q_z·R is then given with the error such radii have on simulated cuts (``gisaxs_choice.radius_error``).
Values of the background, beam tail and resolution at a bound are decisions, not points to check. All curves and
values here are invented.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QComboBox

from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language


def _row(rank, composition, probability, radius=5.3, flags=(), at_bounds=(), structure=False):
    """A solution row as Predict parameters gives it (invented values: one sphere population)."""
    params = {"R": radius, "sigma_R": 0.4, **({"D": 60.0, "sigma_D": 0.2} if structure else {})}
    return {
        "rank": rank, "composition": composition, "probability": probability, "best_chi2_weighted": 1.1,
        "diagnostics": {"composition_probability": probability, "composition_modes": 1, "composition_count": 2},
        "components": [{"type": "sphere", "weight": 1.0, "params": params}],
        "posterior": {"R_1": [radius, radius, radius - 0.2, radius + 0.2, radius - 0.4, radius + 0.4]},
        "flags": list(flags), "at_bounds": list(at_bounds),
    }


class ShapeFitter:
    """Records what the fit was asked; answers with the rows given."""

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def __call__(self, q, intensity, sigma, *, components=(), report=None, cancelled=None, cut_qz=None, grazing=None,
                 shape=None):
        self.calls.append({"components": components, "shape": shape})
        return [dict(row) for row in self.rows]


def _run(rows, shape=None, spacing=None):
    from src.gimap.features.assistant.application import (
        GOALS, PERMISSION_AUTO, AnalysisGoals, PipelineOptions, RunResults, StandardPipeline, ToolCatalog,
    )
    from tests.assistant_fakes import FakeWorkbench, q_curve

    class CutWorkbench(FakeWorkbench):
        def curve(self, key):
            return q_curve(key, 2)

    workbench = CutWorkbench(measurement="gisaxs")
    fitter = ShapeFitter(rows)
    catalog = ToolCatalog(workbench, AnalysisGoals(tuple(GOALS), permission=PERMISSION_AUTO),
                          RunResults(status=workbench.status()), fitter=fitter)
    if spacing is not None:  # (the length scale 2π/q* the run found before the fit)
        catalog.results.gisaxs["spacing"] = dict(spacing)
    pipeline = StandardPipeline(catalog, PipelineOptions(particle_shape=shape))
    pipeline._fit()
    return pipeline._report(), fitter


def test_the_fitter_fits_one_population_of_a_given_shape(monkeypatch) -> None:
    from src.gimap.features.fitting.bootstrap import create_curve_fit
    from src.gimap.features.fitting.domain.posterior import encoding, refine

    asked = {}

    def predict(*args, **kwargs):
        asked.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(refine, "predict", predict)
    q = np.linspace(0.002, 0.2, 200)
    intensity = 1e4 / (1 + (50 * q) ** 4) + 10
    fit = create_curve_fit()
    with pytest.raises(RuntimeError, match="stop here"):
        fit(q, intensity, np.sqrt(intensity), shape="sphere")
    assert sorted(asked["allowed"]) == sorted(encoding.select(("sphere",), 1)) and len(asked["allowed"]) == 2
    assert not asked.get("compositions")  # with or without a paracrystal: Predict chooses
    with pytest.raises(RuntimeError, match="stop here"):
        fit(q, intensity, np.sqrt(intensity))
    assert sorted(asked["allowed"]) == sorted(encoding.select(("sphere", "vertical_cylinder"), 2))
    with pytest.raises(ValueError, match="particle shape"):
        fit(q, intensity, np.sqrt(intensity), shape="cube")


def test_a_run_given_the_shape_fits_it_and_records_it() -> None:
    rows = [_row(1, "sphere", 0.7), _row(2, "sphere (S)", 0.3, radius=5.6, structure=True)]
    report, fitter = _run(rows, shape="sphere")
    assert fitter.calls[-1] == {"components": (), "shape": "sphere"}
    fit = report["gisaxs"]["fit"]
    assert fit["shape"] == "sphere"
    decision = next(item for item in report["decisions"] if item["what"] == "particle shape")
    assert decision["decision"] == "spheres, as given: one population, with or without a paracrystal"
    model, = [item for item in report["needs_attention"] if item["item"] == "model"]
    # With and without a paracrystal remain open; the shape is answered already, so no field asks for it.
    assert model["option"] is None and model["hint"].startswith("Both are one population of the shape you gave")
    apply_language("zh")
    try:
        from src.gimap.features.assistant.presentation.guided_words import words
        assert words(decision["decision"]) == "按给出的形状为球：一群颗粒，带或不带次晶"
        assert words(model["hint"]).startswith("两者都是你给出的形状的一群颗粒")
    finally:
        apply_language(DEFAULT_LANGUAGE)


def test_a_run_without_the_shape_asks_for_it_when_the_model_is_open() -> None:
    rows = [_row(1, "sphere", 0.6), _row(2, "sphere (S)", 0.4, radius=9.4, structure=True)]
    report, fitter = _run(rows)
    assert fitter.calls[-1]["shape"] is None and "shape" not in report["gisaxs"]["fit"]
    model, = [item for item in report["needs_attention"] if item["item"] == "model"]
    assert model["option"] == "particle_shape" and model["hint"].startswith("If you know the particle shape")
    from src.gimap.features.assistant.application.pipeline_report import OPTION_FLAGS
    assert OPTION_FLAGS["particle_shape"] == "--shape sphere|upright-cylinder"


def test_a_radius_the_cut_leaves_undetermined_asks_for_the_shape() -> None:
    """A row that reads "not determined" (an interval not calibrated at this q_z·R, the network's composition) is a
    point to check with the way forward under it: give the shape, which the answer field then offers."""
    report, _fitter = _run([_row(1, "sphere", 1.0, flags=["qzR_cov:R_1"])])
    point, = [item for item in report["needs_attention"] if item["item"] == "values"]
    assert point["why"].startswith("R: not determined by this cut alone.")
    assert point["option"] == "particle_shape" and point["hint"].startswith("If you know the particle shape")
    apply_language("zh")
    try:
        from src.gimap.features.assistant.presentation.guided_words import words
        assert words(point["why"]).startswith("R：仅凭这条切线无法确定。")
    finally:
        apply_language(DEFAULT_LANGUAGE)
    from src.gimap.features.assistant.application.gisaxs_choice import open_radii
    solution = report["gisaxs"]["fit"]["solutions"][0]
    assert open_radii(solution, {"shape": "sphere", "substrate_level": 3}) == []  # said with its error instead


def test_each_point_to_check_says_its_next_step_where_it_can_be_read(qt_application) -> None:
    """The way forward is under the point, not only in a tooltip that a person may never open."""
    from src.gimap.features.assistant.presentation.guided_glance import ToCheck
    rows = [_row(1, "sphere", 0.6), _row(2, "sphere (S)", 0.4, radius=9.4, structure=True)]
    report, _fitter = _run(rows)
    model = [item for item in report["needs_attention"] if item["item"] == "model"]
    card = ToCheck(model + [{"item": "beam centre", "why": "a point without a hint", "hint": ""}])
    try:
        assert len(card.lines) == 2 and len(card.hints) == 1
        assert card.hints[0].text().startswith("Next: If you know the particle shape, give it (Particle shape in Results")
    finally:
        card.deleteLater()


def test_values_of_the_curve_at_a_bound_are_decisions_and_those_of_particles_points_to_check() -> None:
    tail = {"parameter": "sigma_Res", "bound": "upper", "component": None}
    report, _fitter = _run([_row(1, "sphere", 1.0, at_bounds=[tail])])
    assert not [item for item in report["needs_attention"] if item["item"] == "fit"]
    assert any(item["what"] == "fit caveat" and "Tail w at its upper bound" in item["decision"]
               for item in report["decisions"])
    spread = {"parameter": "sigma_R", "bound": "upper", "component": 0}
    report, _fitter = _run([_row(1, "sphere", 1.0, at_bounds=[tail, spread])])
    point, = [item for item in report["needs_attention"] if item["item"] == "fit"]
    assert "σR/R at its upper bound" in point["why"] and "Tail w" not in point["why"]
    assert "Refine with Log-normal Sizes" in point["hint"]  # a broad distribution: the size law that reaches it
    apply_language("zh")
    try:
        from src.gimap.features.assistant.presentation.guided_words import words
        assert words(point["hint"]).startswith("σR/R 处于上界：这条切线要求的尺寸分布比这一按数目的高斯分布更宽")
    finally:
        apply_language(DEFAULT_LANGUAGE)


@pytest.mark.parametrize("shape", [None, "sphere"])
def test_a_radius_of_a_given_shape_is_given_with_its_error_at_high_q_z_r(shape) -> None:
    """Level 3, an interval not calibrated at this q_z·R: not determined when the network chose the composition; with
    the shape given, the radius and the error such radii have on simulated cuts (23 %)."""
    from src.gimap.features.assistant.application.gisaxs_tools import _solution
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows
    from src.gimap.features.assistant.presentation.guided_gisaxs import outcome_summary

    solution = _solution(_row(1, "sphere", 1.0, flags=["qzR_cov:R_1"]))
    solution["alone"] = True
    fit = {"solutions": [solution], "chosen": 0, "substrate_level": 3, **({"shape": shape} if shape else {})}
    report = {"gisaxs": {"fit": fit}}
    rows = {row.name: row for row in gisaxs_rows(report)}
    if shape:
        assert rows["R"].value == "5.3 nm · within about 23 % (9 in 10 fits of simulated cuts like this) · sphere"
        assert rows["R"].mark == "ok" and "9 of 10" in rows["R"].tip
        assert rows["Model"].mark == "ok"
        assert "within about 23 %" in outcome_summary(report)
        apply_language("zh")
        try:
            rows = {row.name: row for row in gisaxs_rows(report)}
            assert "误差约在 23 % 以内" in rows["R"].value
        finally:
            apply_language(DEFAULT_LANGUAGE)
    else:
        assert rows["R"].value.startswith("not determined") and rows["R"].mark == "check"
        assert "within about" not in outcome_summary(report)


def test_a_given_shapes_radius_with_a_wider_interval_is_said_with_that_interval() -> None:
    """The larger of the two errors is the honest one: a 68 % interval wider than 23 % is given instead."""
    from src.gimap.features.assistant.application.gisaxs_tools import _solution
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows
    from src.gimap.features.assistant.presentation.guided_gisaxs import outcome_summary

    solution = _solution(_row(1, "sphere", 1.0, flags=["qzR_cov:R_1"]))
    solution["alone"] = True
    solution["intervals"] = {"R_1": {"least_squares_value": 5.3, "low68": 2.95, "high68": 10.44}}
    report = {"gisaxs": {"fit": {"solutions": [solution], "chosen": 0, "substrate_level": 3, "shape": "sphere"}}}
    row = {row.name: row for row in gisaxs_rows(report)}["R"]
    assert row.value == "5.3 nm · 68 % interval 3.0–10.4 nm · sphere" and "is wider than that" in row.tip
    assert "68 % interval 3.0–10.4 nm" in outcome_summary(report) and "within about" not in outcome_summary(report)
    solution["intervals"]["R_1"].update(low68=5.0, high68=5.6)  # narrower than the error such radii have: that error
    assert "within about 23 %" in {row.name: row for row in gisaxs_rows(report)}["R"].value


def test_the_answer_field_offers_the_shapes_and_keeps_a_given_one(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_questions import AnswerForm

    form = AnswerForm(lambda: "")
    try:
        form.show_questions([{"item": "model", "option": "particle_shape", "why": "Open.", "hint": ""}])
        field = form.fields["particle_shape"]
        assert isinstance(field, QComboBox)
        assert [field.itemData(i) for i in range(field.count())] == ["", "sphere", "vertical_cylinder"]
        assert [field.itemText(i) for i in range(field.count())] == [
            "Not known (the network chooses)", "Spheres", "Upright cylinders"]
        field.setCurrentIndex(1)
        form.remember()
        assert form.answers["particle_shape"] == "sphere"
        form.show_questions([], shape="sphere")  # the next run asks nothing: the field stays, to change or withdraw
        field = form.fields["particle_shape"]
        assert field.currentData() == "sphere" and not form.isHidden()
        field.setCurrentIndex(0)
        form.remember()
        assert "particle_shape" not in form.answers
    finally:
        form.deleteLater()


def test_the_command_line_takes_the_shape() -> None:
    from tools import gimap_agent as agent

    arguments = agent.parser().parse_args(["auto", "frame.tif", "--shape", "upright-cylinder"])
    assert agent.SHAPE_ARGUMENTS[arguments.shape] == "vertical_cylinder"
    assert agent.SHAPE_ARGUMENTS["sphere"] == "sphere"


def test_given_upright_cylinders_settle_the_sphere_doubt_and_the_report_says_how_to_measure_the_height() -> None:
    """At high q_z·R an upright cylinder may stand for a sphere of its radius: a question without the shape, a decision
    with it (no Needs attention item left with nothing to do). Either way the horizontal cut does not measure the
    height, and the report says where it is measured."""
    from src.gimap.features.assistant.application.gisaxs_procedure import (
        HEIGHT_NOT_SEEN, SHAPE_HINT, SPHERE_SETTLED_WHY,
    )

    row = _row(1, "vertical_cylinder", 1.0, radius=6.0, flags=("cyl_sphere:R_1",))
    row["components"] = [{"type": "vertical_cylinder", "weight": 1.0, "params": {"R": 6.0, "sigma_R": 0.1}}]
    asked, _fitter = _run([row])
    doubt, = [item for item in asked["needs_attention"] if "may stand for a sphere" in item["why"]]
    assert doubt["option"] == "particle_shape" and doubt["hint"] == SHAPE_HINT
    given, _fitter = _run([row], shape="vertical_cylinder")
    assert not [item for item in given["needs_attention"] if "may stand for a sphere" in item["why"]]
    caveats = [item for item in given["decisions"] if "may stand for a sphere" in item["decision"]]
    assert len(caveats) == 1 and caveats[0]["why"] == SPHERE_SETTLED_WHY  # said once, with what settled it
    for report in (asked, given):
        height, = [item for item in report["decisions"] if item["what"] == "height"]
        assert height["decision"] == HEIGHT_NOT_SEEN and "Send Both Cuts to Fitting" in height["decision"]
    with_height = _row(1, "vertical_cylinder", 1.0, radius=6.0)
    with_height["components"] = [{"type": "vertical_cylinder", "weight": 1.0, "params": {"R": 6.0, "h": 14.0}}]
    report, _fitter = _run([with_height], shape="vertical_cylinder")
    assert not [item for item in report["decisions"] if item["what"] == "height"]  # a fitted height needs no pointer
    apply_language("zh")
    try:
        from src.gimap.features.assistant.presentation.guided_words import words
        assert words(HEIGHT_NOT_SEEN).startswith("竖直圆柱：水平切线测不出它们的高度") and words(SPHERE_SETTLED_WHY) != SPHERE_SETTLED_WHY
    finally:
        apply_language(DEFAULT_LANGUAGE)


def test_a_peak_the_fit_describes_without_interference_is_a_maximum_of_the_form_factor() -> None:
    """2π/q* of a broad peak is "a length scale, not necessarily the particle spacing; check it with a model fit": when
    the fit describes it without a paracrystal and no paracrystal model competes, the report says what it is."""
    from src.gimap.features.assistant.application.gisaxs_procedure import FORM_FACTOR_PEAK, FORM_FACTOR
    from src.gimap.features.assistant.application.gisaxs_report import FORM_FACTOR_LINE

    peak = {"kind": "broad_maximum", "distance_nm": 7.62, "q": 0.0824}
    report, _fitter = _run([_row(1, "sphere", 1.0)], spacing=peak)
    reading, = [item for item in report["decisions"] if item["decision"].startswith("2π/q* = 7.62 nm: a maximum")]
    assert reading["decision"] == FORM_FACTOR_PEAK.format(d="7.62") and "χ²ᵣ = 1.1" in reading["why"]
    assert report["gisaxs"]["spacing"]["reading"] == FORM_FACTOR
    from src.gimap.features.assistant.application.gisaxs_report import gisaxs_sections
    assert f"- {FORM_FACTOR_LINE}" in gisaxs_sections(report)  # under "Length scale 2π/q*" of report.md
    for rows in ([_row(1, "sphere (S)", 1.0, structure=True)],  # a paracrystal: the peak can be the spacing
                 [_row(1, "sphere", 0.6), _row(2, "sphere (S)", 0.4, radius=5.6, structure=True)]):  # one competes
        report, _fitter = _run(rows, spacing=peak)
        assert "reading" not in report["gisaxs"]["spacing"]
        assert not [item for item in report["decisions"] if "form factor" in item["decision"]]
    shoulder, _fitter = _run([_row(1, "sphere", 1.0)], spacing={**peak, "kind": "shoulder"})
    assert "reading" not in shoulder["gisaxs"]["spacing"]  # a change of slope is no peak to read

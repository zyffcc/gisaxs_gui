"""Run Automatic Analysis on SAXS in transmission: no αi to ask for, the beam stop masked when the user mask is empty,
and the numbers without a model (R_g, Porod exponent, characteristic length) as its results — in the report, the batch
summary and the window, in the window's language. Synthetic frames only."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from src.gimap.features.assistant.application import PipelineOptions
from src.gimap.features.assistant.application.pipeline_report import batch_markdown, pipeline_markdown, technique_run
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.poni import format_poni

SHAPE, CENTRE, RADIUS_A = (400, 360), (180.3, 200.7), 60.0
"""A 400 × 360 detector of 172 µm pixels 2 m from spheres of radius 6 nm, λ = 1.54 Å (q up to about 0.07 Å⁻¹)."""


def _geometry() -> DetectorGeometry:
    return DetectorGeometry(172e-6, 172e-6, 2.0, CENTRE[0], CENTRE[1], 1.54)


def _spheres(tmp_path, shadow=False):
    """Spheres in transmission: their form factor over a flat background, a beam stop of radius 15 px and its holder to
    the left edge at almost no counts; the frame as TIFF beside its .poni. ``shadow``: the corner beyond
    x + y = 620 px (7 % of the detector) shaded too, as by a flight tube."""
    rows, columns = np.indices(SHAPE)
    dx, dy = columns + 0.5 - CENTRE[0], rows + 0.5 - CENTRE[1]
    two_theta = np.arctan(np.hypot(dx, dy) * 172e-6 / 2.0)
    q = 4 * math.pi * np.sin(two_theta / 2) / 1.54
    x = np.maximum(q * RADIUS_A, 1e-6)
    form = (3 * (np.sin(x) - x * np.cos(x)) / x ** 3) ** 2
    expected = 4e4 * form + 2.0
    stop = (np.hypot(dx, dy) <= 15.0) | ((dx <= 0) & (np.abs(dy) <= 3.0))
    expected[stop] = 0.1
    if shadow:
        expected[(columns + rows) > 620] = 0.05
    data = np.random.default_rng(5).poisson(expected).astype(np.int32)
    path = tmp_path / "spheres_0001.tif"
    Image.fromarray(data).save(path)
    poni = tmp_path / "setup.poni"
    poni.write_text(format_poni(_geometry(), shape=SHAPE), encoding="utf-8")
    return path, poni


def test_a_sample_in_transmission_gets_its_numbers_without_a_model_and_no_incidence_question(tmp_path, monkeypatch):
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.app.headless_record import analysis_record

    monkeypatch.setenv("GIMAP_HOME", str(tmp_path / "home"))
    frame, poni = _spheres(tmp_path)
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        report = session.run_pipeline(PipelineOptions(calibration=str(poni)))
        report["analysis_record"] = analysis_record(session)  # as the command line adds it
        again = session.run_pipeline(PipelineOptions(calibration=str(poni)))
    finally:
        session.close()
    decisions = {item["what"]: item["decision"] for item in report["decisions"]}
    assert report["ok"] and report["procedure"] == "transmission" and technique_run(report) == "transmission"
    assert decisions["technique"] == "SAXS (transmission)" and decisions["incidence angle"] == "not used in transmission"
    assert not any(item["item"] in ("incidence angle αi", "shadow at the detector's edge")
                   for item in report["needs_attention"])
    assert decisions["beam stop"].startswith("masked: ") and decisions["fit"] == "not run"
    rows = {row["key"]: row for row in report["transmission"]["rows"]}
    assert rows["rg"]["mark"] == "ok"
    rg = float(rows["rg"]["short"].split(" ± ")[0])
    assert rg == pytest.approx(math.sqrt(3 / 5) * RADIUS_A / 10, rel=0.03)  # spheres: R_g = √(3/5) R
    text = pipeline_markdown(report)
    assert text.startswith("# SAXS — spheres_0001.tif") and "## Without a model: full-ring I(q)" in text
    assert "- ✓ **Radius of gyration R_g**: " in text and "Ring orientation" not in text
    assert "Transmission X-ray scattering" in text  # the Methods paragraph from the record
    assert "the shadow of the beam stop, traced in the frame" in text and "user-defined mask" not in text
    again_decisions = {item["what"]: item["decision"] for item in again["decisions"]}
    assert again_decisions["beam stop"] == "not traced"  # the first run's mask stays: a mask is there already


def _report(name: str, rows: list[dict], **extra) -> dict:
    return {"ok": True, "procedure": "transmission", "frame": f"/data/{name}", "decisions": [
        {"what": "technique", "decision": "SAXS (transmission)", "why": "detected"}], "needs_attention": [],
        "transmission": {"rows": rows}, **extra}


ROWS = [
    {"key": "rg", "name": "Radius of gyration R_g", "mark": "ok", "text": "4.651 ± 0.012 nm", "short": "4.651 ± 0.012 nm",
     "tip": "Guinier fit", "next": ""},
    {"key": "porod", "name": "Porod exponent p", "mark": "none", "short": "not determined", "tip": "", "next": "",
     "text": "not determined: the curve ends before the Porod region",
     "parts": {"template": "not determined: {reason}", "values": {"reason": "the curve ends before the Porod region"},
               "reason_values": {}, "notes": []}},
    {"key": "spacing", "name": "Characteristic length 2π/q*", "mark": "check", "short": "8.76 ± 0.03 nm", "next": "",
     "tip": "", "text": "8.76 ± 0.03 nm at q* = 0.0717 Å⁻¹, where q·R_g = 4.6: a peak of the shape of particles of "
                       "similar size, not a spacing",
     "parts": {"template": "{d} nm at q* = {q} Å⁻¹, where q·R_g = {qrg}: a peak of the shape of particles of similar "
                           "size, not a spacing", "values": {"d": "8.76 ± 0.03", "q": "0.0717", "qrg": "4.6"},
               "reason_values": {}, "notes": []}},
]


def test_the_batch_summary_of_saxs_frames_is_a_table_of_their_numbers() -> None:
    text = batch_markdown([_report("a_0001.tif", ROWS), _report("b_0001.tif", ROWS[:1])])
    assert text.startswith("# SAXS — batch")
    assert "| frame | status | frames | R_g | Porod p | 2π/q* | open questions |" in text
    assert "| a_0001.tif | OK | 1 | ✓ 4.651 ± 0.012 nm | — not determined | ! 8.76 ± 0.03 nm |" in text
    assert "| b_0001.tif | OK | 1 | ✓ 4.651 ± 0.012 nm | — | — |" in text


def test_the_window_says_a_saxs_run_in_its_language(qt_application) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_outcome import point_text, technique_line

    point = {"item": "Characteristic length 2π/q*", "why": ROWS[2]["text"], "option": None, "hint": "",
             "parts": ROWS[2]["parts"]}
    report = _report("a_0001.tif", ROWS, needs_attention=[point])
    assert technique_line(report) == "SAXS — R_g = 4.651 ± 0.012 nm · 2π/q* = 8.76 ± 0.03 nm !"
    apply_language("zh")
    try:
        said, line = point_text(point), technique_line(report)
    finally:
        apply_language("en")
    assert "8.76 ± 0.03" in said and "a peak of the shape" not in said and "q·R_g = 4.6" in said
    assert line == "SAXS — R_g = 4.651 ± 0.012 nm · 2π/q* = 8.76 ± 0.03 nm !"


def test_the_results_tab_marks_a_saxs_run_with_points_to_check(qt_application) -> None:
    """The outcome badge of a SAXS run with a point is orange, as for GISAXS. The numbers' own points are in the panel
    above (Analyze's numbers without a model, with their marks), so “To check” lists only the others."""
    from PyQt5.QtWidgets import QLabel

    from src.gimap.features.assistant.application.transmission_procedure import BEAM_STOP_LARGE, BEAM_STOP_LARGE_HINT
    from src.gimap.features.assistant.presentation.guided_glance import ToCheck
    from src.gimap.features.assistant.presentation.guided_results import GuidedResultsPanel
    from src.gimap.features.assistant.presentation.guided_text import GOOD, WARN

    number = {"item": ROWS[2]["name"], "why": ROWS[2]["text"], "option": None, "hint": "", "parts": ROWS[2]["parts"]}
    stop = {"item": "beam stop", "why": BEAM_STOP_LARGE.format(share="21"), "option": None, "hint": BEAM_STOP_LARGE_HINT}
    for points, role, listed in (([], GOOD, False), ([number], WARN, False), ([number, stop], WARN, True)):
        panel = GuidedResultsPanel(lambda: None)
        try:
            panel.show_report(_report("a_0001.tif", ROWS, needs_attention=points))
            badge = next(label for label in panel.findChildren(QLabel) if label.text().startswith("SAXS — "))
            assert badge.property("gimapRole") == role, points
            shown = panel.findChildren(ToCheck)
            said = " ".join(label.text() for widget in shown for label in widget.findChildren(QLabel))
            assert bool(shown) == listed and ("21 %" in said) == listed and "q·R_g" not in said
        finally:
            panel._dispose()


@pytest.mark.parametrize("technique, mode, measurement, follow, saxs", [
    ("transmission", "auto", "gisaxs", False, True),  # given
    (None, "transmission", "transmission", False, True),  # SAXS chosen in Analyze
    (None, "auto", "transmission", True, True),  # Auto's reading, followed
    (None, "auto", "transmission", False, False),  # not followed: the GIWAXS default asks for αi
    ("gisaxs", "transmission", "transmission", False, False),  # a grazing technique given
    (None, "gisaxs", "gisaxs", True, False),
])
def test_no_incidence_angle_is_asked_for_a_frame_the_run_takes_for_saxs(technique, mode, measurement, follow, saxs):
    """The αi question is raised with the geometry, before the technique is chosen: a run that ends early (a frame
    step that fails) must not leave a SAXS frame asking for it."""
    from types import SimpleNamespace

    from src.gimap.features.assistant.application.pipeline_geometry import GeometryStepsMixin

    run = SimpleNamespace(catalog=SimpleNamespace(results=SimpleNamespace(status={"mode": mode, "measurement": measurement})),
                          options=SimpleNamespace(technique=technique, follow_detection=follow, stop_after_geometry=False))
    assert GeometryStepsMixin._saxs_expected(run) is saxs


def test_a_shadow_at_the_detector_edge_is_a_point_to_check_and_is_not_masked_by_the_run(tmp_path, monkeypatch):
    """A shaded corner pulled I(q) down at high q while the report said “Status: OK”; now the run names it as a point
    to check with where it begins in q, and leaves masking it to the person (Mask step ▸ Preview shadow)."""
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.features.assistant.application.transmission_procedure import SHADOW_HINT, SHADOW_ITEM

    monkeypatch.setenv("GIMAP_HOME", str(tmp_path / "home"))
    frame, poni = _spheres(tmp_path, shadow=True)
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        report = session.run_pipeline(PipelineOptions(calibration=str(poni)))
    finally:
        session.close()
    (point,) = [item for item in report["needs_attention"] if item["item"] == SHADOW_ITEM]
    assert "A dark region at the edge of the detector (" in point["why"] and "beginning at q = " in point["why"]
    assert point["hint"] == SHADOW_HINT
    shapes = report["analysis_record"]["corrections"]["mask_shapes"] if report.get("analysis_record") else None
    assert not shapes or all(shape.get("origin") != "edge_shadow" for shape in shapes)  # only the beam stop masked


def test_the_run_record_names_a_traced_beam_stop_as_such():
    """The report's mask line said “1 drawn shape(s)” for the beam stop the run traced itself."""
    from src.gimap.features.assistant.application.run_record import (
        BEAM_STOP_TRACED, MASK_SHAPES, SHADOW_TRACED, SHAPES_AND_STOP, mask_record,
    )

    def kind(*origins):
        shapes = [{"kind": "polygon", "mode": "exclude", "points": [[0, 0], [5, 0], [5, 5]], "origin": origin}
                  for origin in origins]
        return mask_record({"corrections": {"mask_shapes": shapes}})["kind"]

    assert kind("beam_stop") == BEAM_STOP_TRACED
    assert kind("beam_stop", "") == SHAPES_AND_STOP.format(count=1)
    assert kind("", "") == MASK_SHAPES.format(count=2)
    assert kind("edge_shadow") == SHADOW_TRACED  # a shadow at the detector's edge the person applied (Preview shadow)
    assert kind("beam_stop", "edge_shadow") == f"{BEAM_STOP_TRACED}; {SHADOW_TRACED}"

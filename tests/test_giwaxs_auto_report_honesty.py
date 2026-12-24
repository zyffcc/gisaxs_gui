"""What the GIWAXS automatic analysis says about its own numbers, on the public P08 frame (tests/data/external).

The run is the one Run Automatic Analysis and ``tools/gimap_agent.py auto`` start: an offscreen Analyze page with
the standard pipeline on it. A nominal angle from Analyze is checked against the frame before reduction.
The report states the peak cap, the q convention and the statistical error model used
for this floating-point frame. For the ring orientation it gives the exit-angle cut and a systematic range for f.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from src.gimap.features.assistant.application import PipelineOptions, batch_markdown, pipeline_markdown
from src.gimap.features.assistant.application.pipeline import FROM_COMMAND_BAR
from src.gimap.features.assistant.application.pipeline_geometry import INCIDENCE_ITEM
from src.gimap.features.assistant.application.pipeline_roll import FRAME_INCIDENCE_ITEM

P08 = Path(__file__).parent / "data" / "external" / "giwaxs_p08_mapi"
FRAME, PONI = "S121_MAI_A2_00841.tif", "LaB6_2021_12_DESY_P08.poni"

pytestmark = pytest.mark.skipif(not (P08 / FRAME).is_file(), reason="the public P08 frame is not in this checkout")


@pytest.fixture
def p08(tmp_path: Path):
    """An offscreen Analyze page on a copy of the P08 frame (nothing is written next to the public data)."""
    from src.gimap.app.headless_assistant import open_headless_session

    data = tmp_path / "data"
    data.mkdir()
    for name in (FRAME, PONI):
        shutil.copy2(P08 / name, data / name)
    session = open_headless_session(data / FRAME, saved_profiles=False, out_dir=tmp_path / "out")
    yield session, data / PONI
    session.close()


def _decision(report: dict, what: str) -> dict:
    return next(item for item in report["decisions"] if item["what"] == what)


def _alpha_asked(report: dict) -> bool:
    return any(item["item"] == INCIDENCE_ITEM for item in report["needs_attention"])


@pytest.mark.parametrize("how", ["command bar", "set_incidence_angle"])
def test_the_frame_angle_is_checked_against_the_command_bar(p08, how: str) -> None:
    session, poni = p08
    if how == "command bar":  # typed into the αi field of Analyze's command bar before Run Automatic Analysis
        session.page.incidence_spin.setValue(0.075)
        session.page.tasks.wait(60)
    else:  # an agent's earlier step (MCP, gimap_agent.py call)
        assert not session.call("set_incidence_angle", {"degrees": 0.075}).is_error
    assert session.page.view_model.state.incidence_deg == pytest.approx(0.075)

    report = session.run_pipeline(PipelineOptions(calibration=str(poni), follow_detection=True))

    assert report["ok"] and report["procedure"] == "giwaxs"
    measured = report["incidence_measurement"]
    # The frame value differs by more than 3σ, but only the specular-like spot excludes 0.075°: the shadow edge
    # resolves nothing. The entered angle stays, and the run asks.
    assert measured["reference_deg"] == 0.075 and measured["decision"] == "uncorroborated"
    assert measured["deg"] == pytest.approx(.50, abs=.02) and measured["error_deg"] > 0.
    assert measured["applied_deg"] is None and report["geometry"]["incidence_deg"] == pytest.approx(0.075)
    assert measured["horizon"] and measured["specular"]
    spot = measured["specular"]["details"]
    assert spot["axial_profile"] and len(spot["direct_beam_px"]) == 2
    assert len(measured["horizon"]["details"]["strip_edges_px"]) >= 8
    assert measured["dominant_estimator"] == "specular" and measured["estimator_weights"]["specular"] > .99
    frame_item, = [item for item in report["needs_attention"] if item["item"] == FRAME_INCIDENCE_ITEM]
    assert "rests on the specular-like spot alone" in frame_item["why"] and "--incidence-deg 0.501" in frame_item["hint"]
    assert report["geometry"]["sample_roll_deg"] == 0.
    assert report["sample_roll_measurement"]["method"] == "unsupported fibre tilt"
    assert session.page.automation().analysis_record()["incidence_measurement"] == measured
    assert not _alpha_asked(report)
    alpha = _decision(report, "incidence angle")
    assert alpha["decision"] == "αi = 0.075°" and alpha["why"] == FROM_COMMAND_BAR
    markdown = pipeline_markdown(report)
    assert "differ by more than 3σ" in markdown and "0.075°" in markdown
    assert "Fewer than two features exclude the nominal angle on their own" in markdown
    assert "a single specular-like spot" in markdown and "the trace near the beam alone would give" in markdown
    assert ", not used)" in markdown  # (an intercept that is no measured αi says so)
    assert "relative to the calibrated direct beam at" in markdown
    assert "0° is used" not in markdown


def test_an_alpha_i_given_replaces_the_one_in_the_command_bar_and_is_the_one_used(p08) -> None:
    session, poni = p08
    session.page.incidence_spin.setValue(0.075)
    session.page.tasks.wait(60)

    report = session.run_pipeline(PipelineOptions(calibration=str(poni), incidence_deg=0.1, keep_incidence=True,
                                                  follow_detection=True))

    assert report["geometry"]["incidence_deg"] == pytest.approx(0.1)  # before, Analyze kept using 0.075°
    assert _decision(report, "incidence angle")["why"] == "from given; it replaces the 0.075° set in Analyze's command bar"
    assert not _alpha_asked(report)
    assert report["incidence_measurement"]["decision"] == "user_override"
    assert "differ by more than 3σ" in pipeline_markdown(report)


def test_the_report_says_what_its_numbers_are_and_where_the_list_was_cut(p08, tmp_path) -> None:
    from src.gimap.app.headless_record import write_outputs

    session, poni = p08
    report = session.run_pipeline(PipelineOptions(calibration=str(poni), incidence_deg=0.075, keep_incidence=True,
                                                  follow_detection=True, rings=1, assume_fibre_normal=True))

    q = _decision(report, "q")
    assert q["decision"] == "kinematic (no refraction correction)"
    assert "k·sin αi = 0.0119 Å⁻¹ here (αi = 0.075°, λ = 0.6888 Å)" in q["why"]  # 2π/λ · sin αi
    assert report["error_model"] == "pixel_scatter"  # a floating-point frame
    errors = _decision(report, "uncertainties")
    assert errors["decision"] == "statistical ± and systematic range for f"
    assert "scatter of the corrected pixels" in errors["why"]
    assert "pixel-scatter uncertainty, not counting noise" in errors["why"]
    assert "pooled variance for points containing fewer than ten pixels" in errors["why"]

    search = report["peak_search"]
    assert search["max_peaks"] == 12 and search["truncated"] and search["candidates"] > 12
    # The I(q) points searched (it said "bins"), and the radial bins of the reduction as <stem>_analysis.json says.
    assert "bins" not in search and search["radial_bins"] >= search["points"] > 1000
    cap = _decision(report, "peak search")
    assert re.fullmatch(r"\d+ candidate peaks found; the 12 most prominent were fitted, \d+ of them gave a peak",
                        cap["decision"])
    assert str(search["candidates"]) in cap["decision"] and "--max-peaks N" in cap["why"]
    from src.gimap.features.assistant.application.pipeline_report import _hints_title

    # This film's orders (h00 from 1 Å⁻¹) are lattice reflections, not a series (hints start below 0.5 Å⁻¹); the
    # title any series hint would carry says the list was cut.
    text = pipeline_markdown(report)
    assert "Series hints" not in text
    assert _hints_title(report) == (f"Series hints (reliable peaks among the 12 most prominent of "
                                    f"{search['candidates']} candidates only)")
    summary = batch_markdown([report])  # summary.md of the command line
    assert "Peak lists cut at the cap" in summary and f"{FRAME} (12 of {search['candidates']})" in summary

    rule = _decision(report, "texture rule")  # the margin names "along the normal" or "in the plane", not "tilted"
    assert rule["decision"].endswith("|f − f_iso| ≥ max(0.1, 3σ_f)") and "without this margin" in rule["why"]
    horizon = _decision(report, "ring orientation")
    assert "αf < 0.15° (2 × αi)" in horizon["decision"] and "factor 0.99" in horizon["decision"]
    ring = min(report["rings"], key=lambda r: abs(r["q"] - 0.997))
    assert report["sample_roll_measurement"]["significant"]
    assert report["sample_roll_measurement"]["assume_fibre_normal"]
    assert report["geometry"]["sample_roll_deg"] == pytest.approx(-1.30, abs=.02)
    assert ring["orientation_settings"]["error_model"] == "pixel_scatter"
    pole = ring["pole_figure"]
    low, high = ring["herman_systematic_range"]
    assert ring["herman"] == pytest.approx(.1284, abs=.001)  # .133 with b constant in χ
    assert ring["herman_err"] == pytest.approx(.00269, abs=.0001)
    assert ring["herman_isotropic"] == pytest.approx(.0460, abs=.0005)
    assert [low, high] == pytest.approx([.069, .144], abs=.002)
    assert ring["herman"] == pytest.approx(pole["herman_measured"])
    assert ring["herman_isotropic"] == pytest.approx(pole["herman_isotropic"])
    assert ring["orientation_settings"]["horizon_excluded_deg"] == [85, 88]
    assert "Excluded |χ| 85–88°" in text
    assert "uses measured ±χ partners only" not in text
    scenarios = pole["systematics"]["scenarios"]
    assert {s["horizon_fraction"] for s in scenarios} == {0., .05, .10}
    assert all(s["model_fill"] is None for s in scenarios)
    moments = [f for s in scenarios for f in s["coverage_factors"].values()]
    assert [low, high] == pytest.approx([min(moments), max(moments)])
    assert {s["threshold_multiplier"] for s in pole["systematics"]["scenarios"]} == {0.5, 1.0, 2.0}
    assert pole["systematics"]["background_rule"] == "fitted sigma"
    assert "reduced χ² exceeds 5" in pole["quality_reasons"]
    # f is given as its range (two decimals) and the failed pole fit is a decision: neither is a point to check.
    assert not any(item["item"] in ("orientation factor", "pole figure") for item in report["needs_attention"])
    warning = "f lies between 0.07 and 0.14 (systematic range): the measured χ range does not fix it more closely."
    assert any(warning in line for line in text.splitlines() if "q ≈ 0.997" in line)
    decided = {item["what"]: item for item in report["decisions"] if item["decision"].startswith("q = 0.99")}
    assert decided["orientation factor"]["decision"].endswith("f between 0.07 and 0.14")
    assert decided["pole figure"]["decision"].endswith("its width and oriented share are not given")
    # [0.0678, 0.144]: the background is measured in sectors of χ ([0.0732, 0.148] with b constant in χ)
    assert f"Measured f = {ring['herman']:.4f} ± 0.0027 (stat) [0.0678, 0.144], f_iso = 0.0460" in text
    assert "Lower limit from attenuated bins and horizon gap continued" in text
    assert "Upper limit from attenuated bins removed, horizon gap empty" in text
    assert "1 − φ is conditional on the background b" in text and "(stat) [" in text

    folder = tmp_path / "exported"
    write_outputs(session, report, folder)
    header = next(line for line in (folder / "azimuthal_last_ring.csv").read_text(encoding="utf-8").splitlines()
                  if line.startswith("# ring orientation: "))
    exported = json.loads(header.removeprefix("# ring orientation: "))
    for key in ("herman", "herman_err", "herman_isotropic", "herman_systematic_range"):
        assert exported[key] == ring[key]
    assert exported["range_sources"] == pole["systematics"]["range_sources"]


def test_more_peaks_are_fitted_when_asked_and_a_clean_one_left_out_by_the_cap_is_listed(p08) -> None:
    session, poni = p08
    report = session.run_pipeline(
        PipelineOptions(calibration=str(poni), incidence_deg=0.075, follow_detection=True, max_peaks=40, orientation_min_exit_deg=0.35),
    )
    assert report["rings"][0]["orientation_settings"]["min_exit_deg"] == 0.35
    found = [peak["q"] for peak in report["peaks"]]
    assert len(found) > 12 and any(abs(q - 3.585) < 0.01 for q in found)  # SNR 33, dropped by the default cap
    assert report["peak_search"]["max_peaks"] == 40
    assert any(step["tool"] == "find_peaks" and step["arguments"].get("max_peaks") == 40 for step in report["steps"])

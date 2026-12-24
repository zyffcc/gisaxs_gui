"""GISAXS in the automatic analysis: Yoneda cut, symmetry, halves, length scale 2π/q*, fit, report and results panel.

The real frame is BornAgain's GALAXI example (tests/data/external): silver spheres in a film, a
radial paracrystal with a peak distance of 53.6 nm in BornAgain's model of it. Its cut has no side maximum,
and its log-log slope only steepens through the bend the peak search calls a shoulder (near 2π/53.6 nm by
chance: BornAgain's model of it shows no change of slope with or without interference), so the run reports no
length scale; ``shoulder_run`` opens the change-of-slope test to see what the run says with one, which is a length
scale of the cut, never the particle spacing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QLabel, QPushButton

from src.gimap.features.assistant.application import PipelineOptions, compact_report, pipeline_markdown
from src.gimap.features.assistant.domain import choose_halves, spacing_from_peaks
from src.gimap.features.assistant.presentation.guided_gisaxs import outcome_summary
from src.gimap.features.assistant.presentation.guided_glance import GlanceCard
from tests.test_assistant_gui import _app

DATA = Path(__file__).parent / "data" / "external"
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
GALAXI = MANIFEST["gisaxs_galaxi"]
SHOULDER_Q = 0.0113
"""|qy| (Å⁻¹) of the bend of the GALAXI cut that the peak search calls a shoulder (a regression value of the public
frame, not a spacing): its slope does not flatten there, so the run reports no length scale."""


def _geometry() -> dict:
    return {
        "distance_mm": GALAXI["distance_m"] * 1e3, "beam_center_px": GALAXI["beam_center_px"],
        "wavelength_angstrom": GALAXI["wavelength_angstrom"], "energy_kev": 12.398419843 / GALAXI["wavelength_angstrom"],
        "pixel_size_um": [GALAXI["pixel_size_m"] * 1e6] * 2, "source_image": "galaxi_geometry.json",
        "shape": [1043, 981], "from_file": True,
    }


class FakeFitter:
    """Two solutions of Predict parameters, both probable (p 0.62 and 0.38); records what it was asked."""

    def __init__(self):
        self.calls = []

    def __call__(self, q, intensity, sigma, *, components=(), report=None, cancelled=None, cut_qz=None, grazing=None):
        self.calls.append({"points": len(q), "components": components, "q_min": float(np.min(q)), "cut_qz": cut_qz,
                           "grazing": grazing})
        return [_row(q, intensity, sigma, 1, "random_cylinder", 6.1, 398.0, 1.22, probability=0.62),
                _row(q, intensity, sigma, 2, "sphere", 9.4, 53.4, 1.31, probability=0.38)]


UNCONSTRAINED = "the curve says little about σh/h (its 68 % interval spans most of its allowed range)"
"""A note of Predict parameters as the report says it: the flag ``unconstrained:sigma_h_1`` of Fitting's row in the
words and with the name of ``shared/fit_names`` (one population: no number)."""


class BoundFitter(FakeFitter):
    """Solutions of Predict parameters with values at a bound of their range (invented values of the kind GALAXI
    gives): the most probable has D at its upper bound, the second (p 0.25) σh/h at its lower bound, the third (a
    sphere, D = 48.3484 nm) none."""

    def __call__(self, q, intensity, sigma, *, components=(), report=None, cancelled=None, cut_qz=None, grazing=None):
        self.calls.append({"points": len(q), "components": components, "q_min": float(np.min(q))})
        upper_d = [{"parameter": "D", "bound": "upper", "component": 0},
                   {"parameter": "sigma_h", "bound": "upper", "component": 0}]
        rows = [
            _row(q, intensity, sigma, 1, "random_cylinder", 8.5961, 500.0, 1.26, upper_d, probability=0.55,
                 flags=["at_bound:D_1", "unconstrained:sigma_h_1"]),
            _row(q, intensity, sigma, 2, "random_cylinder", 6.0117, 30.862, 1.279,
                 [{"parameter": "sigma_h", "bound": "lower", "component": 0}], probability=0.25),
            _row(q, intensity, sigma, 3, "sphere", 9.4416, 48.3484, 1.358, probability=0.15),
            _row(q, intensity, sigma, 4, "vertical_cylinder", 7.7732, 30.8046, 1.45,
                 [{"parameter": "nu_Res", "bound": "upper", "component": None}], probability=0.05),
        ]
        for row in rows[:2]:
            row["diagnostics"] = {"composition_probability": 0.80, "composition_modes": 2}
        return rows


def _row(q, intensity, sigma, rank, model, radius, distance, chi2, at_bounds=(), *, probability=1.0, warnings=None,
         flags=None):
    """One solution as Fitting's Predict parameters gives it (q in nm⁻¹; ``at_bounds``: the values that ended on a
    bound of their range; ``posterior``: best, median, 68 % and 95 % limits, error of each value)."""
    grid = np.linspace(0.05, 2.5, 50)
    native = 10.0 * np.asarray(q, dtype=float)
    return {
        "rank": rank, "combination": model, "composition": model, "probability": probability,
        "best_chi2_weighted": chi2, "best_log_rmse": 0.15, "converged": True,
        "warnings": list(warnings or ()), "at_bounds": list(at_bounds),
        **({} if flags is None else {"flags": list(flags)}),  # as Fitting's rows carry them (a value at a bound too)
        "posterior": {"R_1": [radius, radius, 0.97 * radius, 1.03 * radius, 0.94 * radius, 1.06 * radius, 0.02],
                      "D_1": [distance, distance, 0.9 * distance, 1.1 * distance, 0.8 * distance, 1.2 * distance, 1.0]},
        "display_q": grid.tolist(), "display_fit": (1e3 / (1 + (grid * radius) ** 4)).tolist(),
        "components": [{"type": model, "weight": 1.0, "amplitude": 2.5e4,
                        "params": {"R": radius, "sigma_R": 0.3, "D": distance, "sigma_D": 0.4}}],
        "global_params": {"background": 0.8, "resolution_amplitude": 0.0, "sigma_Res": 0.01, "nu_Res": 1.0},
        "nfev": None, "seconds": 13.2, "conditions_source": "network_choice",
        "algorithm": "Predict parameters: the proposal network's importance-weighted samples, each mode refined by "
                     "bounded least squares, the posterior sampled around the best solutions",
        "native_q": native.tolist(), "native_fit": (1e3 / (1 + (native * radius) ** 4)).tolist(),
        "observed": list(map(float, intensity)), "sigma": list(map(float, sigma)),
    }


@pytest.fixture(scope="module")
def galaxi_run():
    from src.gimap.app.headless_assistant import open_headless_session

    session = open_headless_session(DATA / GALAXI["frame"], saved_profiles=False)
    session.catalog.fitter = FakeFitter()
    report = session.run_pipeline(PipelineOptions(technique="gisaxs", geometry=_geometry(), incidence_deg=GALAXI["incidence_deg"]))
    yield session, report
    session.close()


@pytest.fixture(scope="module")
def shoulder_run():
    """``galaxi_run`` on a cut whose shoulder passes the change-of-slope test (the test opened for GALAXI's cut, whose
    log-log slope only steepens, PM 8.4): what the run says and asks when the cut gives a length scale 2π/q*."""
    import src.gimap.shared.cut_spacing as cut_spacing_module
    from src.gimap.app.headless_assistant import open_headless_session

    session = open_headless_session(DATA / GALAXI["frame"], saved_profiles=False)
    session.catalog.fitter = FakeFitter()
    with pytest.MonkeyPatch.context() as patch:  # only while the run reads the cut
        patch.setattr(cut_spacing_module, "slope_flattening", lambda *args, **kwargs: 10.0)
        report = session.run_pipeline(PipelineOptions(technique="gisaxs", geometry=_geometry(),
                                                      incidence_deg=GALAXI["incidence_deg"]))
    yield session, report
    session.close()


def _decision(report: dict, what: str) -> dict:
    return next(item for item in report["decisions"] if item["what"] == what)


def test_the_gisaxs_procedure_cuts_at_yoneda_centres_and_averages_the_halves(galaxi_run) -> None:
    session, report = galaxi_run
    assert report["ok"] and report["procedure"] == "gisaxs" and report["measurement"] == "gisaxs"
    gisaxs = report["gisaxs"]
    assert gisaxs["cuts"]["horizontal_source"] == "yoneda"
    low, high = gisaxs["cuts"]["horizontal_rows"]
    assert low - 4 <= GALAXI["yoneda_row"] <= high + 4
    assert gisaxs["symmetry"]["x_px"] == pytest.approx(GALAXI["beam_center_px"][0], abs=1.0)
    assert report["geometry"]["beam_center_px"][0] == pytest.approx(gisaxs["symmetry"]["x_px"], abs=0.01)  # applied
    assert gisaxs["halves"]["side"] == "mean" and "averaged" in gisaxs["halves"]["reason"]
    assert _decision(report, "geometry")["decision"].startswith("from ")


def test_the_beam_centre_decision_states_the_centre_applied(galaxi_run) -> None:
    """The tool's answer is rounded to four significant digits (597.263 → 597.3); the decision and report.md
    say the centre that was applied, to 0.01 px, as the Results tab does."""
    _session, report = galaxi_run
    calibrated = report["gisaxs"]["symmetry"]["initial_x_px"]
    applied = report["geometry"]["beam_center_px"][0]
    assert _decision(report, "beam centre")["decision"] == (
        f"x {calibrated:.2f} → {applied:.2f} px ({applied - calibrated:+.2f} px)")
    assert f"symmetry axis x = {applied:.2f} px (calibrated {calibrated:.2f} px;" in pipeline_markdown(report)


def test_the_galaxi_cut_gives_no_length_scale_where_its_slope_only_steepens(galaxi_run) -> None:
    """The peak search finds a "shoulder" on the bend of GALAXI's central peak (0.0113 Å⁻¹); the log-log slope of the
    cut steepens through it without flattening, so the cut gives no model-free length scale (PM 8.4)."""
    _session, report = galaxi_run
    assert report["gisaxs"]["spacing"] is None
    step = next(step for step in report["steps"] if step["tool"] == "in_plane_spacing")
    assert step["summary"].startswith("no side maximum or change of slope away from qy = 0")
    decision = _decision(report, "length scale")
    assert decision["decision"] == "no side maximum" and "change of slope" in decision["why"]
    assert decision["why"].endswith("the cut gives no model-free length scale 2π/q* in the q range (see the model fit)")
    section = pipeline_markdown(report).split("## Length scale 2π/q*")[1].split("##")[0]
    assert "No side maximum or change of slope away from qy = 0: the cut gives no model-free length scale" in section


def test_the_shoulder_gives_a_length_scale_that_is_never_called_the_spacing(shoulder_run) -> None:
    _session, report = shoulder_run
    spacing = report["gisaxs"]["spacing"]  # the record keeps its keys
    assert spacing["kind"] == "shoulder"  # a change of slope, not a resolved peak
    assert spacing["q"] == pytest.approx(SHOULDER_Q, rel=0.02)
    assert spacing["distance_nm"] == pytest.approx(2 * math.pi / spacing["q"] / 10)
    decision = _decision(report, "length scale")
    assert decision["decision"].startswith(f"2π/q* = {spacing['distance_nm']:.3g} nm at a shoulder of the cut")
    assert "not necessarily the particle spacing; check it with a model fit" in decision["why"]
    text = pipeline_markdown(report)
    section = text.split("## Length scale 2π/q*")[1].split("##")[0]
    assert "not necessarily the particle spacing; check it with a model fit" in section and "D ≈" not in text
    assert "In-plane spacing" not in text and "observed spacing" not in text
    steps = [step["summary"] for step in report["steps"] if step["tool"] == "in_plane_spacing"]
    assert steps and "2π/q* = " in steps[0] and "not necessarily the particle spacing" in steps[0]


def test_the_fit_reports_the_most_probable_and_asks_for_the_model_when_another_is_probable(shoulder_run) -> None:
    """Predict parameters needs no start (no D from 2π/q*); the run reports the most probable solution with its
    intervals, and asks for the model when another composition has a probability of at least 0.2."""
    session, report = shoulder_run
    call = session.catalog.fitter.calls[-1]
    assert call["components"] == () and 500 <= call["points"] <= 1000 and call["q_min"] >= 0  # the network chooses
    fit = report["gisaxs"]["fit"]
    assert [row["model"] for row in fit["solutions"]] == ["random_cylinder", "sphere"] and fit["chosen"] == 0
    assert [row["probability"] for row in fit["solutions"]] == [0.62, 0.38] and "distance_start_nm" not in fit
    assert fit["solutions"][1]["intervals"]["R_1"]["low68"] == pytest.approx(0.97 * 9.4)
    assert len(fit["curves"]) == 2 and len(fit["data"]["q_inv_angstrom"]) == call["points"]
    decision = _decision(report, "fit")
    assert decision["decision"] == "random_cylinder: R = 6.10 nm, D = 398 nm, χ²ᵣ = 1.22, probability 0.62"
    assert decision["why"].startswith("the most probable solution of Predict parameters on ")
    assert _decision(report, "fit intervals")["decision"] == (
        "R 6.10 [5.92, 6.28] nm, D 398 [358, 438] nm (refined value [68 % posterior interval])")
    assert any(item["what"] == "fit caveat" and "no interparticle correlation" in item["decision"] for item in report["decisions"])
    model = next(item for item in report["needs_attention"] if item["item"] == "model")
    assert model["why"] == (  # (and how far R moves between the two)
        "The curve alone does not decide the model. Model probabilities: random_cylinder (0.62), sphere (0.38). Over "
        "the probable models, R of the population that accounts for most of the curve lies between 6.1 and 9.4 nm "
        "(2 models, 100 % of the weight).")
    assert "sphere" in model["hint"] and "53.4" in model["hint"]  # the solution that agrees with the spacing
    compact = compact_report(report)
    assert "data" not in compact["gisaxs"]["fit"] and "curves" not in compact["gisaxs"]["fit"]
    text = pipeline_markdown(report)
    assert text.startswith("# GISAXS") and "## Fit of I(qy)" in text and "Peaks (radial" not in text
    assert "| 1 (chosen) | random_cylinder | 0.62 | R 6.10 nm, σR/R 0.3, D 398 nm, σD/D 0.4 | 1.22 |  |" in text
    assert "Predict parameters: GIMaP's network proposes compositions" in text and "Huber" not in text


def test_a_close_second_solution_below_the_limit_is_not_a_question() -> None:
    from src.gimap.features.assistant.application.gisaxs_choice import ASK_PROBABILITY, probability, rivals

    assert ASK_PROBABILITY == 0.2
    solutions = [{"model": f"model {i}", "probability": p} for i, p in enumerate([0.7, 0.2, 0.19, None])]
    assert rivals(solutions) == [solutions[1]] and rivals(solutions[:1]) == []
    assert rivals([{"chi2": 1.2}, {"chi2": 1.21}]) == []  # a record without probabilities: nothing to ask
    assert probability({"probability": "x"}) != probability({"probability": "x"})  # NaN


def test_the_command_line_writes_the_cuts_and_the_fit(galaxi_run, tmp_path: Path) -> None:
    from src.gimap.app.headless_assistant import write_outputs

    session, report = galaxi_run
    names = {path.name for path in write_outputs(session, report, tmp_path)}
    assert {"horizontal.csv", "vertical.csv", "fit_curve.csv", "fit_solutions.csv", "report.md"} <= names
    lines = (tmp_path / "fit_curve.csv").read_text(encoding="utf-8").splitlines()
    header = [line for line in lines if line.startswith("#")]
    assert header[0].startswith("# GIMaP v")  # where the curve comes from, then its columns
    assert header[-1].startswith("# q (A^-1), I, sigma, I_fit, fit_sigma")
    columns = np.loadtxt(tmp_path / "fit_curve.csv", delimiter=",")
    fitted = report["gisaxs"]["fit"]
    np.testing.assert_array_equal(columns[:, 4], fitted["native"][0]["sigma"])
    assert np.any(columns[:, 4] > columns[:, 2])  # reused interpolation endpoints
    table = (tmp_path / "fit_solutions.csv").read_text(encoding="utf-8").splitlines()
    comments = [line for line in table if line.startswith("#")]
    assert comments[:-2] == header[:-1]  # the same lines as the curve tables: release, input with SHA-256, geometry
    assert comments[-2].startswith("# GISAXS fit solutions") and "in nm" in comments[-1]  # what it is, then the units
    assert table[len(comments)].startswith("rank,model,chi2") and len(table) == len(comments) + 3
    assert any(line.startswith("# input: ") and " sha256 " in line for line in comments)


def test_sizes_at_their_widest_offer_a_log_normal_refined_in_fitting(galaxi_run) -> None:
    """σR/R of the solution the run reports ended on its upper bound: Refine with Log-normal Sizes sends that solution to
    Fitting marked to start from a log-normal by number; without the bound there is no such button."""
    import copy

    from src.gimap.features.assistant.application import chosen_solution
    from src.gimap.features.assistant.presentation import GuidedResultsPanel

    _app()
    _session, report = galaxi_run
    panel = GuidedResultsPanel(_session.page.automation)
    panel.show_report(report)
    index, best = chosen_solution(report["gisaxs"]["fit"])
    bounded = any(item.get("parameter") == "sigma_R" and item.get("bound") == "upper"
                  for item in best.get("at_bounds") or ())
    assert (panel.gisaxs.findChild(QPushButton, "guidedRefineLognormal") is not None) == bounded
    broad = copy.deepcopy(report)
    solution = broad["gisaxs"]["fit"]["solutions"][index]
    solution["at_bounds"] = [*(solution.get("at_bounds") or ()), {"parameter": "sigma_R", "bound": "upper"}]
    panel.show_report(broad)
    button = panel.gisaxs.findChild(QPushButton, "guidedRefineLognormal")
    assert button is not None and "log-normal by number" in button.toolTip()
    shown = []
    panel.solutionRequested.connect(shown.append)
    button.click()
    assert len(shown) == 1 and shown[0]["sizes"] == "lognormal_median" and shown[0]["workflow"] == "native_v5"
    panel.set_actions_enabled(False)  # results of another frame: no hand-over
    assert not button.isEnabled()


def test_the_results_panel_shows_the_fit_and_saves_it(galaxi_run, tmp_path: Path) -> None:
    from src.gimap.features.assistant.presentation import GuidedResultsPanel, automatic_outcome

    _app()
    session, report = galaxi_run
    panel = GuidedResultsPanel(session.page.automation)
    refined = []
    panel.refineRequested.connect(lambda: refined.append(True))
    panel.show_report(report)
    section = panel.gisaxs
    assert section is not None and panel.peak_table is None
    assert section.fit_table.rowCount() == 2 and section.fit_plot.curve_count() == 2
    section.fit_table.selectRow(1)
    assert section.fit_plot.figure_state()["curves"][1][0] == "fit 2: sphere"
    # (no h column: no solution has a height, which the horizontal cut does not fix)
    assert section.fit_table.columnCount() == 5 and section.fit_table.item(0, 0).text() == "random cylinder"
    assert section.fit_table.horizontalHeaderItem(1).text() == "p" and section.fit_table.item(0, 1).text() == "0.62"
    assert "sum of the probabilities of its solutions" in section.fit_table.horizontalHeaderItem(1).toolTip()
    assert section.fit_table.horizontalHeaderItem(4).text() == "χ²ᵣ"  # the reduced χ² Fitting shows for the solution
    assert section.fit_plot.log_x_check.isChecked()
    curve = Path(section.save_curve(str(tmp_path / "curve.csv")))
    table = Path(section.save_table(str(tmp_path / "table.csv")))
    assert curve.read_text(encoding="utf-8").startswith("# q (A^-1)") and "sphere" in table.read_text(encoding="utf-8")
    figure = Path(section.save_plot(str(tmp_path / "fit.png")))
    assert figure.stat().st_size > 5000
    section.findChild(QPushButton, "guidedRefineFit").click()
    assert refined == [True]
    # Fit details: closed until opened; every number of the selected solution, and Show in Fitting.
    assert section.fit_details is not None and not section.fit_details.is_expanded()
    section.fit_details.set_expanded(True)
    details = section.solution_details
    texts = [item.text() for item in details.values.findChildren(QLabel)]
    for expected in ("sphere: R", "9.40 nm (68 %: 9.12–9.68)", "σR/R", "Background", "Tail w", "0.01 nm⁻¹",
                     "probability", "0.38", "13.2 s"):
        assert expected in texts, (expected, texts)
    assert "evaluations" not in texts and "D started" not in details.settings.text()
    assert "the composition the network chose" in details.settings.text()
    assert "Predict parameters: the proposal network's" in details.settings.text()
    assert details.warnings.text() == "No warnings for this solution."
    shown = []
    panel.solutionRequested.connect(shown.append)
    details.show_button.click()
    row = shown[0]
    assert row["workflow"] == "native_v5" and row["combination"] == "sphere" and row["side"] == "mean"
    assert row["components"] == [{"type": "sphere", "weight": 1.0, "params": {"R": 9.4, "sigma_R": 0.3, "D": 53.4, "sigma_D": 0.4}}]
    assert len(row["native_q"]) == len(row["observed"]) == len(row["sigma"]) > 500
    section.fit_details.set_expanded(False)
    GuidedResultsPanel.details_open = False
    # The model choice is advice to look at (no field to fill in): a point to check, never a "question".
    state, line = automatic_outcome(report)
    assert state == "warn" and line == "Done · Several models fit · Compare solutions"
    assert "question" not in line
    texts = [item.text() for item in panel.findChildren(QLabel)]
    # The answer at a glance: the outcome line, then a mark and a value per row (Results tab, 2026-12 review).
    assert texts[0] == "GISAXS — done · 1 to check." and not any("question" in text for text in texts)
    rows = {row.name: row for row in panel.findChild(GlanceCard).rows}
    assert rows["Model"].value == "random cylinder — Two models fit comparably well: treat R as tentative"
    assert rows["Model"].mark == "check" and "sphere (0.38)" in rows["Model"].tip
    assert rows["Model"].tip.endswith("another computer, or a slightly different angle or cut, may put a different "
                                      "one first.")
    # Its own 68 % interval, then how far the other probable models move it.
    assert rows["R"].value.startswith("6.10 nm · 68 % interval 5.9–6.3 nm · random cylinder")
    assert rows["Length scale 2π/q*"].mark == "none"
    assert rows["R"].value.endswith(" · 6.1–9.4 nm over the probable models")  # (the sphere's R is 9.4 nm)
    assert rows["Length scale 2π/q*"].value == "No side maximum or change of slope away from qy = 0"
    assert rows["Fit quality χ²ᵣ"].value == "1.22 — other models or values fit as well"  # good, but not unique
    assert rows["Fit quality χ²ᵣ"].mark == "ok"
    assert "To check (1)" in texts and any(text.startswith("Model choice: ") for text in texts)
    assert outcome_summary(report).startswith("halves: mean of both halves, most probable fit")  # no length scale
    assert ("most probable fit R 6.10 nm (random cylinder) (probability 0.62, χ²ᵣ 1.22); Two models fit comparably "
            "well: treat R as tentative") in outcome_summary(report)
    assert ("Competing models and their probabilities: random cylinder (0.62), sphere (0.38). "
            "Select a row to compare their fits.") in texts
    # The decision on the line, its reason in the tooltip (2026-11 small-text review).
    halves = panel.findChild(QLabel, "guidedHalves")
    assert halves.text() == "Halves: Mean of both halves" and halves.toolTip() and " — " not in halves.text()
    model = next(label for label in panel.findChildren(QLabel) if label.text().startswith("Model choice: "))
    hint = model.toolTip()  # the hint: its details are said in the sections below
    assert hint.endswith("If you know the particle shape, give it (Particle shape in Results) and run again: the cut "
                         "is then fitted with one population of that shape. Or refine a model in Fitting.")
    assert report["needs_attention"][0]["option"] == "particle_shape"  # answered in a field of the Results step
    assert hint not in texts  # … not as a paragraph of its own
    assert not any(text.startswith("The cut is drawn on the image") for text in texts)  # (Sources' tooltip says it)
    panel.gisaxs.dispose()
    panel.deleteLater()


def _guided(session):
    from src.gimap.features.assistant.presentation import GuidedAnalysis

    written = []

    def save_text(path, text):
        written.append(path)
        Path(path).write_text(text, encoding="utf-8")
        return str(path)

    guided = GuidedAnalysis(session.page.automation, save_text=save_text)
    return guided, written


def test_results_follow_the_frame_shown_in_analyze(galaxi_run) -> None:
    import threading

    from src.gimap.features.assistant.presentation import GuidedResultsPanel

    _app()
    session, report = galaxi_run
    GuidedResultsPanel.details_open = False
    guided, _written = _guided(session)
    frame_a = report["frame"]
    frame_b = str(Path(frame_a).with_name("another_frame.tif"))
    sent = []
    guided.refineRequested.connect(lambda: sent.append("refine"))

    def buttons():
        results = guided.results
        return (results.findChild(QPushButton, "guidedRefineFit"), results.findChild(QPushButton, "guidedSaveReport"),
                results.gisaxs.solution_details.show_button)

    guided.frame_shown(frame_a)
    guided._finished(report)
    assert not guided.results.isHidden() and all(button.isEnabled() for button in buttons())
    guided.frame_shown(frame_a)  # the run's own re-reduction of the same file: nothing changes
    assert guided.report is report and all(button.isEnabled() for button in buttons())
    # Another file: the results of the first are put away, and nothing can send them on with the new frame.
    guided.frame_shown(frame_b)
    assert guided.results.isHidden() and guided.questions.isHidden() and guided.report is None
    assert not any(button.isEnabled() for button in buttons())
    assert guided.status_label.text() == "Results are for galaxi_data.tif; run again for this frame"
    assert guided.save_report() is None
    guided.results.refineRequested.emit()
    assert sent == []
    # A run on the second file; going back and forth brings each file's own results back.
    report_b = dict(report, frame=frame_b)
    guided._finished(report_b)
    guided.frame_shown(frame_a)
    assert guided.report is report and not guided.results.isHidden() and all(button.isEnabled() for button in buttons())
    assert guided.results.report is report and guided.status_label.text().startswith("Done — see the Results tab.")
    guided.frame_shown(frame_b)
    assert guided.report is report_b and guided.results.report is report_b
    guided.frame_shown(frame_a)
    # While a run lasts nothing changes; the file shown meanwhile is looked at when it ends.
    release = threading.Event()
    guided._thread = threading.Thread(target=release.wait, daemon=True)
    guided._thread.start()
    guided.frame_shown(frame_b)
    assert guided.report is report and all(button.isEnabled() for button in buttons())
    release.set()
    guided._thread.join()
    guided._done()
    guided._after_run()
    assert guided.report is report_b
    guided.results.gisaxs.dispose()
    guided.results.deleteLater()


def test_saves_are_proposed_next_to_the_data_and_say_where_they_went(galaxi_run, tmp_path: Path, monkeypatch) -> None:
    from PyQt5.QtWidgets import QFileDialog

    from src.gimap.app.presentation.components import visible_toasts
    from src.gimap.features.assistant.presentation import guided_text

    _app()
    session, report = galaxi_run
    monkeypatch.setattr(guided_text, "_SAVE_FOLDERS", {})
    proposed, answers = [], []

    def save_dialog(_parent, _title, start, _filters):
        proposed.append(start)
        return answers.pop(0), "CSV (*.csv)"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(save_dialog))
    guided, written = _guided(session)
    guided._finished(report)
    section = guided.results.gisaxs
    frame = Path(report["frame"])
    answers.append(str(tmp_path / "curve.csv"))
    assert section.save_curve() == str(tmp_path / "curve.csv")
    # Next to the data: its gimap_analysis folder when it exists (Analyze's exports), else the data folder.
    assert Path(proposed[-1]).parent in (frame.parent, frame.parent / "gimap_analysis")
    assert Path(proposed[-1]).name == "galaxi_data_gisaxs_fit_curve.csv"
    toast = visible_toasts(section.window())[-1]
    assert toast.property("level") == "ok" and toast.action_button.text() == "Open Folder"
    # The next save starts where the last one went (this session).
    answers.append(str(tmp_path / "table.csv"))
    section.save_table()
    assert Path(proposed[-1]) == tmp_path / "galaxi_data_gisaxs_fit_solutions.csv"
    answers.append(str(tmp_path / "fit.png"))
    assert section.save_plot() == str(tmp_path / "fit.png") and (tmp_path / "fit.png").stat().st_size > 5000
    assert Path(proposed[-1]).name == "galaxi_data_gisaxs_fit.png"
    # A file that cannot be written: an error toast, no exception (no error dialog).
    blocked = tmp_path / "blocked.csv"
    blocked.mkdir()
    answers.append(str(blocked))
    assert section.save_table() is None
    assert visible_toasts(section.window())[-1].property("level") == "error"
    answers.append(str(tmp_path / "galaxi_data_report.html"))
    assert guided.save_report() == str(tmp_path / "galaxi_data_report.html") and written
    assert Path(proposed[-1]).name == "galaxi_data_report.html"
    assert visible_toasts(guided.controls.window())[-1].action_button.text() == "Open Folder"

    def refuse(_path, _text):
        raise PermissionError(13, "Permission denied")

    guided._save_text = refuse
    answers.append(str(tmp_path / "again.html"))
    assert guided.save_report() is None
    toast = visible_toasts(guided.controls.window())[-1]
    assert toast.property("level") == "error" and "Permission denied" in toast.text()
    section.dispose()
    guided.results.deleteLater()


def test_the_saved_gisaxs_report_has_its_title_and_pictures(galaxi_run) -> None:
    import re

    from src.gimap.features.assistant.presentation.guided_report import report_page

    _app()
    session, report = galaxi_run
    page = report_page(report, None, session.page.automation)
    assert "without averaging the two sides" in page
    assert report["gisaxs"]["horizontal_export"]["averaged_halves"] is False
    assert "<h1>GISAXS report</h1>" in page and "GIWAXS" not in page.split("<h1>")[1].split("</p>")[0]
    assert "Automatic analysis, no AI" in page and page.count("data:image/png;base64,") >= 2
    captions = re.findall(r"<figcaption>(.*?)</figcaption>", page)
    assert len(captions) == 2 and not any("ring" in caption.lower() for caption in captions), captions
    assert "most probable solution of Predict parameters" in captions[1]


def test_the_results_built_in_chinese_are_in_chinese(galaxi_run) -> None:
    # The results are built after the window was translated: they are translated themselves.
    from PyQt5.QtWidgets import QToolButton

    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.presentation import GuidedResultsPanel

    _app()
    session, report = galaxi_run
    apply_language("zh")
    try:
        panel = GuidedResultsPanel(session.page.automation)
        panel.show_report(report)
        assert panel.findChild(QToolButton, "guidedSaveFitPlot").text() == "保存图…"
        assert "拟合" in panel.findChild(QPushButton, "guidedRefineFit").text()
        panel.gisaxs.dispose()
        panel.deleteLater()
    finally:
        apply_language(DEFAULT_LANGUAGE)


def test_halves_and_spacing_rules_on_synthetic_curves() -> None:
    q = np.linspace(-0.2, 0.2, 401)
    intensity = 100 * np.exp(-np.abs(q) / 0.05) + 5
    pixels = np.full(q.shape, 10.0)
    assert choose_halves(q, intensity, pixels).side == "mean"
    gappy = pixels.copy()
    gappy[q < -0.01] = 0  # the qy < 0 half behind a module gap
    shadowed = intensity.copy()
    shadowed[q < -0.01] = np.nan
    choice = choose_halves(q, shadowed, gappy)
    assert choice.side == "positive" and choice.fit_side == "positive"

    class Peak:
        def __init__(self, q, snr, flags=()):
            self.q, self.snr, self.flags = q, snr, tuple(flags)

    assert spacing_from_peaks([Peak(0.02, 30, ("broad",)), Peak(0.05, 8)], q_min=0.005).kind == "maximum"
    shoulder = spacing_from_peaks([Peak(0.0117, 120, ("broad", "fit_failed")), Peak(0.001, 50)], q_min=0.005)
    assert shoulder.kind == "shoulder" and shoulder.distance_nm == pytest.approx(2 * math.pi / 0.0117 / 10)
    assert spacing_from_peaks([Peak(0.02, 3, ("broad",))], q_min=0.005) is None
    # The tail of the central peak where the search starts (at_edge) is strong in counts; a broad correlation peak
    # inside the range is the shoulder, not that tail.
    tail = Peak(0.0035, 198, ("broad", "fit_failed", "at_edge"))
    assert spacing_from_peaks([tail, Peak(0.0303, 14, ("broad",))], q_min=0.0025).q == pytest.approx(0.0303)
    assert spacing_from_peaks([tail], q_min=0.0025).q == pytest.approx(0.0035)  # nothing else: still said


def test_ask_ai_offers_the_gisaxs_results_for_a_gisaxs_frame() -> None:
    from src.gimap.features.assistant.application import GISAXS_GOALS, SYSTEM_PROMPT, task_message
    from src.gimap.features.assistant.presentation.start_dialog import AssistantStartDialog
    from src.gimap.integrations.state import InMemorySettingsRepository

    _app()
    status = {"file": "galaxi_data.tif", "measurement": "gisaxs", "geometry": {"distance_mm": 1730.0}}
    dialog = AssistantStartDialog(InMemorySettingsRepository({}), status=status)
    assert tuple(dialog.goal_checks) == GISAXS_GOALS and dialog.ring_spin.isHidden()
    goals = dialog.goals()
    assert goals.goals == GISAXS_GOALS and goals.ring_q is None
    assert task_message(goals, status).startswith("Analyse the GISAXS frame")
    assert "refine_beam_center_symmetry" in SYSTEM_PROMPT and "shoulder" in SYSTEM_PROMPT
    dialog.deleteLater()


def test_a_solution_opens_in_fitting_with_its_parameters(galaxi_run) -> None:
    """Show in Fitting hands Fitting a ``native_v5`` candidate it converts into its own parameters."""
    from src.gimap.features.assistant.presentation.guided_details import candidate_row
    from src.gimap.features.fitting.domain.native_solution import native_solution_mapping

    _session, report = galaxi_run
    fit = report["gisaxs"]["fit"]
    converted = native_solution_mapping(candidate_row(fit, 1)).mapping  # the sphere solution of the fake fitter
    sphere = converted.components[0]
    assert sphere.shape == "Sphere" and sphere.parameters["radius"] == 9.4
    assert sphere.parameters["sigma_radius"] == pytest.approx(9.4 * 0.3)  # σR/R 0.3 → nm
    assert sphere.parameters["sigma_diameter"] == pytest.approx(53.4 * 0.4)
    assert set(converted.global_parameters) == {"background", "sigma_res", "nu_res", "int_res", "k_value"}
    assert candidate_row({"solutions": fit["solutions"]}, 0) is None  # an older report without the points


def test_the_halves_the_analysis_chooses_are_for_its_frame_not_the_stored_choice(galaxi_run) -> None:
    """The automatic analysis sets the halves through ``AnalyzeAutomation.set_halves``. What it chooses for one
    sample (a half in the shadow) used to be written to the settings, and was the hand-over of the next sample
    and the next session."""
    _app()
    session, _report = galaxi_run
    page = session.page
    model = page.view_model
    stored = model._read_setting("analyze", "fit_side", "both_abs")
    shown = model.fit_side
    other = "negative" if shown != "negative" else "positive"
    done = []
    try:
        page.automation().set_halves(other, lambda ok, text: done.append((ok, text)))
        assert done == [(True, f"halves: {other}")] and model.fit_side == other
        assert page.halves_combo.currentData() == other  # the Cuts step shows the halves of this frame
        assert model._read_setting("analyze", "fit_side", "both_abs") == stored  # … and the stored choice is as it was
        model.forget_frame_halves()  # another file, or Clear
        assert model.fit_side == (stored if stored in ("both_abs", "mean", "negative", "positive") else "both_abs")
    finally:
        model.set_fit_side(shown, remember=False)
        page._sync_fit_side()
        page._sync_halves()


# -- solutions at a bound of their range (the referees of the JAC draft: a solution on GALAXI had D at its bound) ----


@pytest.fixture(scope="module")
def bounded_runs():
    from src.gimap.app.headless_assistant import open_headless_session

    session = open_headless_session(DATA / GALAXI["frame"], saved_profiles=False)
    options = PipelineOptions(technique="gisaxs", geometry=_geometry(), incidence_deg=GALAXI["incidence_deg"])
    session.catalog.fitter = BoundFitter()
    report = session.run_pipeline(options)
    yield session, report
    session.close()


def test_the_most_probable_solution_is_reported_and_its_values_at_a_bound_are_a_point_to_check(bounded_runs) -> None:
    """The run reports the most probable solution even with a value at a bound of its range; that value is a point
    to check, and the tables name every value at a bound. Every number is formatted once, from the fit record at
    full precision: 48.3484 is 48.3 in the table (it was 48.4 from the tool's answer rounded to four digits first)."""
    from src.gimap.features.assistant.application import fit_solutions_csv
    from src.gimap.features.assistant.application.gisaxs_report import gisaxs_batch_row

    _session, report = bounded_runs
    fit = report["gisaxs"]["fit"]
    assert fit["chosen"] == 0 and fit["solutions"][0]["model"] == "random_cylinder"
    # the fit's own warning for D at its bound is said once, by at_bounds (which bound); the others pass on
    assert fit["solutions"][0]["warnings"] == [UNCONSTRAINED]
    decision = _decision(report, "fit")
    # R: the other mode of this model puts it at 6.0 nm; D at its bound: neither determined, as the card says
    assert decision["decision"] == ("random_cylinder: R = not determined (8.6) nm, D = not determined (500) nm, "
                                    "χ²ᵣ = 1.26, model probability 0.80 (this solution 0.55)")
    assert any(item["what"] == "fit caveat" and item["decision"] == "D at its upper bound, σh/h at its upper bound"
               for item in report["decisions"])
    assert any(item["what"] == "fit caveat" and item["decision"] == UNCONSTRAINED for item in report["decisions"])
    point = next(item for item in report["needs_attention"] if item["item"] == "fit")
    assert point["why"] == ("The reported solution (random_cylinder) has D at its upper bound, σh/h at its upper "
                            "bound: those values are not determined by the curve.")
    assert all(item["item"] != "model" for item in report["needs_attention"])
    values = next(item for item in report["needs_attention"] if item["item"] == "values")
    assert "give D values of 500 [450, 550] nm and 30.9 [27.8, 33.9] nm" in values["why"]
    text = pipeline_markdown(report)
    assert f"- [1] D at its upper bound, σh/h at its upper bound; {UNCONSTRAINED}" in text
    assert all(len(line) < 100 for line in text.splitlines() if line.startswith("|"))
    # The interval sets the displayed precision for R and D. Relative dispersities here have no interval.
    assert "| 3 | sphere | 0.15 | R 9.44 nm, σR/R 0.3, D 48.3 nm, σD/D 0.4 | 1.358 |  |" in text
    assert "| model probability (this solution) |" in text
    assert "| 1 (chosen) | random_cylinder | 0.80 (0.55) |" in text
    assert "R not determined (8.6 nm)" in text and "D not determined (500 nm)" in text  # (the chosen solution's)
    assert gisaxs_batch_row(report)[2] == (
        "random_cylinder R not determined (8.6) nm, D not determined (500) nm, χ²ᵣ 1.26, model probability 0.80 "
        "(this solution 0.55) "
        "⚠ D at its upper bound, σh/h at its upper bound")
    table = fit_solutions_csv(fit).splitlines()
    assert table[2].startswith("rank,model,chi2,probability,") and table[2].endswith(",fit_quality,not_determined")
    assert "R_low68,R_high68,h_low68,h_high68,D_low68,D_high68" in table[2]
    assert table[3].startswith("1,random_cylinder,1.26,0.55,") and table[3].endswith(" sigma_h:upper,True,,D R sigma_h")
    assert table[5].startswith("3,sphere,") and ",,False," in table[5]


def test_the_results_tab_selects_the_reported_solution_and_names_the_bounds(bounded_runs) -> None:
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.presentation import GuidedResultsPanel, automatic_outcome
    from src.gimap.features.assistant.presentation.guided_words import words

    _app()
    session, report = bounded_runs
    panel = GuidedResultsPanel(session.page.automation)
    panel.show_report(report)
    section = panel.gisaxs
    assert section.fit_table.currentRow() == 0  # the solution the run reports, drawn on the plot
    assert section.fit_table.item(0, 0).text() == "random cylinder ⚠" and section.fit_table.item(0, 3).text() == "500 ⚠"
    assert section.fit_table.item(2, 0).text() == "sphere" and section.fit_table.item(2, 3).text() == "48.3"
    assert [section.fit_table.item(row, 1).text() for row in range(4)] == ["0.55", "0.25", "0.15", "0.05"]
    bounds = section.findChild(QLabel, "guidedFitBounds")  # values the curve does not determine: a warning
    assert bounds.text() == "⚠ Not determined by the curve (at a search bound) — 1: D, σh/h; 2: σh/h"
    curve = section.findChild(QLabel, "guidedFitCurveBounds")  # the beam tail's: a plain line, not a warning
    assert curve.text().startswith("Background, beam tail or resolution at a search bound — 4: Tail ν: ")
    assert curve.property("gimapRole") == "muted" and section.fit_table.item(3, 0).text().endswith("⚠") is False
    assert bounds.property("gimapRole") == "warning"
    assert bounds.toolTip() == ("Values at a search bound, not determined by the curve — 1: D at its upper bound, σh/h at "
                                "its upper bound; 2: σh/h at its lower bound; 4: Tail ν at its upper bound.")
    texts = [item.text() for item in panel.findChildren(QLabel)]
    assert not any(text.startswith("Reported: rank") for text in texts), texts
    assert not any(text.startswith("Competing models") for text in texts)
    assert ("No side maximum or change of slope away from qy = 0 in the measured range: the model fit gives the "
            "distance between particles.") in texts
    fitted = next(text for text in texts if text.startswith("Input curve: "))
    assert fitted.splitlines()[-1] == "Number of fitted points unavailable."
    assert fitted.splitlines()[0].endswith(" · R, h and D in nm.")  # (what the fits are: the tooltip of “Fit of I(qy)”)
    heading = next(label for label in panel.findChildren(QLabel) if label.text() == "Fit of I(qy)")
    assert heading.toolTip().startswith("Predict parameters: GIMaP's network proposes the particles")
    assert "⚠ D at its upper bound" in section.solution_details.warnings.text()
    # Each value at a search bound beside its population, with its number (``guided_populations``).
    # R differs from that of the second solution of the model (p 0.25): said beside it with the other value.
    assert ("most probable fit R not determined (this fit 8.60 nm; random cylinder, other fits of this model give "
            "6.01 nm; D 500 nm at its upper bound; σh/h at its upper bound) "
            "(model probability 0.80 (this solution 0.55), χ²ᵣ 1.26)") in automatic_outcome(report)[1]
    panel.gisaxs.dispose()
    panel.deleteLater()
    point = next(item for item in report["needs_attention"] if item["item"] == "fit")
    values = next(item for item in report["needs_attention"] if item["item"] == "values")
    apply_language("zh")
    try:  # by its form; the values at a bound as a list, the warnings of Predict parameters too
        assert words(point["why"]) == "报告的解（random_cylinder）：D 处于搜索上界、σh/h 处于搜索上界；这些数值不由曲线确定。"
        assert "同一模型的两个解给出的 D" in words(values["why"])
        assert words(values["hint"]).startswith("如果你知道颗粒的形状，请给出它（结果中的“颗粒形状”")
        assert words(UNCONSTRAINED) == "曲线对 σh/h 约束很少（其 68 % 区间覆盖了允许范围的大部分）"
    finally:
        apply_language(DEFAULT_LANGUAGE)


def test_the_gisaxs_report_says_what_its_numbers_are(galaxi_run) -> None:
    """As the GIWAXS report does: q is kinematic — for GISAXS refraction moves q_z, the Yoneda band's most, by about
    k·sin αc there and up to k·sin αi more — and the σ are statistical only, in the frame's error model."""
    _session, report = galaxi_run
    q = _decision(report, "q")
    shift = 2 * math.pi / GALAXI["wavelength_angstrom"] * math.sin(math.radians(GALAXI["incidence_deg"]))
    assert q["decision"] == "kinematic (no refraction correction)"
    assert "that of the Yoneda band (αf ≈ αc) most" in q["why"]
    assert f"k·sin αi = {shift:.3g} Å⁻¹ here (αi = {GALAXI['incidence_deg']:g}°" in q["why"]
    assert q["why"].endswith("q_y and the length scale 2π/q* of the horizontal cut barely change")
    errors = _decision(report, "uncertainties")
    assert errors["decision"] == "statistical only" and report["error_model"] == "poisson"
    assert "Poisson counting statistics of each bin" in errors["why"]
    assert "the intervals of R, h and D are the posterior of Predict parameters" in errors["why"]
    whats = [item["what"] for item in report["decisions"]]
    assert whats.index("q") < whats.index("uncertainties") < whats.index("horizontal cut")


def test_the_length_scale_decision_says_what_it_is_once(shoulder_run) -> None:
    _session, report = shoulder_run
    decision = _decision(report, "length scale")
    assert decision["why"] == ("a length scale, not necessarily the particle spacing; check it with a model fit; a form "
                               "factor or the beam tail makes a shoulder too")
    line = next(text for text in pipeline_markdown(report).splitlines() if text.startswith("- **length scale**"))
    assert line.count("a length scale") == 1 and line.count("shoulder of the cut") == 1 and line.count("2π/q*") == 1


def test_a_linear_term_at_zero_is_said_and_not_counted_as_a_search_bound(galaxi_run) -> None:
    """The amplitudes, BG and the beam-tail amplitude A are solved non-negative: one at 0 is a caveat of the reported
    solution, not a value at a search bound (the GALAXI sphere the run reports has BG = 0)."""
    from src.gimap.features.assistant.application.gisaxs_choice import zero_terms

    _session, report = galaxi_run
    fit = report["gisaxs"]["fit"]
    assert fit["chosen"] == 0 and fit["solutions"][0]["globals"]["resolution_amplitude"] == 0.0
    caveat = next(item for item in report["decisions"] if item["what"] == "fit caveat" and "non-negativity" in item["decision"])
    assert caveat["decision"] == "Tail A at 0, the non-negativity limit"
    assert "not counted among the values at a bound of their range" in caveat["why"]
    assert caveat["why"].endswith("Tail w and Tail ν do not change the curve")
    assert "A non-linear value at a bound of its range (the note column)" in pipeline_markdown(report)
    sphere = {"chi2": 1.36, "converged": True, "at_bounds": [], "globals": {"background": 0.0, "resolution_amplitude": 252.5}}
    assert zero_terms(sphere) == ["Background"]
    # the fit's own warning for a linear term at its limit is not said twice (the caveat above says it)
    from src.gimap.features.assistant.application.gisaxs_tools import _solution

    row = _row([0.01, 0.02], [1.0, 2.0], [0.1, 0.1], 1, "sphere", 5.0, 40.0, 1.1,
               warnings=["res_amplitude stopped at a bound of its range", "R_1 stopped at a bound of its range"])
    assert _solution(row)["warnings"] == ["R_1 stopped at a bound of its range"]  # at_bounds empty: kept


class PoorFitter(FakeFitter):
    """One converged solution far from its curve: χ²ᵣ of hundreds, as a fit of the public AgBh SAXS frame gives
    (the Bragg rings of a calibrant, no particles)."""

    def __call__(self, q, intensity, sigma, *, components=(), report=None, cancelled=None, cut_qz=None, grazing=None):
        self.calls.append({"points": len(q), "components": components, "q_min": float(np.min(q))})
        return [_row(q, intensity, sigma, 1, "sphere", 7.18, 16.9, 472.0)]


def test_a_reported_fit_far_from_its_curve_is_a_point_to_check() -> None:
    """Fitting calls a σ-weighted fit with χ²ᵣ above 10 a poor fit; the report uses the same limit for χ²ᵣ."""
    import tools.gimap_agent as agent
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.application.gisaxs_choice import POOR_CHI2, poor_fit
    from src.gimap.features.assistant.presentation.guided_words import words
    from src.gimap.features.fitting.application.series_fit import POOR_CHI2 as FITTING_POOR_CHI2

    assert POOR_CHI2 == FITTING_POOR_CHI2
    assert not poor_fit({"chi2": 472.0, "converged": False}) and not poor_fit({"chi2": 9.9, "converged": True})
    session = open_headless_session(DATA / GALAXI["frame"], saved_profiles=False)
    try:
        session.catalog.fitter = PoorFitter()
        report = session.run_pipeline(PipelineOptions(technique="gisaxs", geometry=_geometry(),
                                                      incidence_deg=GALAXI["incidence_deg"]))
    finally:
        session.close()
    point = next(item for item in report["needs_attention"] if item["item"] == "fit")
    assert point["why"].startswith("The reported solution (sphere) has χ²ᵣ = 472, above 10: it misses the curve")
    assert "its R and D are not measurements" in point["why"] and point["option"] is None
    assert agent.exit_code([report]) == 2
    apply_language("zh")
    try:
        assert "χ²ᵣ = 472，大于 10" in words(point["why"]) and words(point["hint"]).startswith("请对照曲线查看拟合")
    finally:
        apply_language(DEFAULT_LANGUAGE)


def _weighted_row(rank, model, weight, model_weight, modes, weight_key, *, composition_count):
    # Invented values for two populations. Only the sphere has D and only the cylinder has h.
    return {
        "rank": rank, "composition": model, weight_key: weight, "best_chi2_weighted": 1.1,
        "diagnostics": {"composition_" + weight_key: model_weight, "composition_modes": modes,
                        "composition_count": composition_count},
        "components": [{"type": "sphere", "params": {"R": 3.0, "D": 50.0}},
                       {"type": "vertical_cylinder", "params": {"R": 6.0, "h": 8.0}}],
        "posterior": {
            "R_1": [3, 3, 2, 4, 1, 5], "D_1": [50, 50, 40, 60, 30, 70],
            "R_2": [6, 6, 5, 7, 4, 8], "h_2": [8, 8, 7, 9, 6, 10],
        },
    }


def _fit_report(rows):
    """Run the automatic procedure's fit step and report on an in-memory horizontal cut."""
    from src.gimap.features.assistant.application import (
        GOALS, PERMISSION_AUTO, AnalysisGoals, RunResults, StandardPipeline, ToolCatalog,
    )
    from tests.assistant_fakes import FakeWorkbench, q_curve

    class CutWorkbench(FakeWorkbench):
        def curve(self, key):
            assert key == "horizontal"
            return q_curve(key, 2)

    workbench = CutWorkbench(measurement="gisaxs")
    catalog = ToolCatalog(workbench, AnalysisGoals(tuple(GOALS), permission=PERMISSION_AUTO),
                          RunResults(status=workbench.status()), fitter=lambda *args, **kwargs: rows)
    pipeline = StandardPipeline(catalog)
    pipeline._fit()
    report = pipeline._report()
    assert report["steps"][-1]["tool"] == "fit_horizontal_cut" and not report["steps"][-1]["error"], report["steps"]
    assert report["gisaxs"]["fit"]["chosen"] == 0
    return report


@pytest.mark.parametrize("weight_key,label", [("probability", "probability"), ("bic_weight", "BIC weight")])
def test_same_model_reports_mutual_overlap_and_both_weights(weight_key, label):
    model = "sphere (S) + upright cylinder"
    rows = [_weighted_row(i, model, weight, 1.0, 2, weight_key, composition_count=2)
            for i, weight in enumerate((0.55, 0.45), 1)]
    rows[1]["least_squares_values"] = {"R_1": 3.1, "D_1": 51.0, "R_2": 6.1, "h_2": 8.1}
    report = _fit_report(rows)
    assert report["needs_attention"] == []
    decision = _decision(report, "fit")["decision"]
    assert f"model {label} 1.00 (this solution 0.55)" in decision
    assert "2 solutions of this model with overlapping 68 % intervals" in decision
    assert [row[weight_key] for row in report["gisaxs"]["fit"]["solutions"]] == [0.55, 0.45]


def test_same_model_with_overlapping_intervals_is_one_mode():
    """As on the GALAXI frame (R (1) 3.278 [3.267, 3.441] and 3.310 [3.294, 3.471] nm): one value lies outside the other
    solution's interval, but the intervals overlap, so that the two starts found one mode and nothing is asked."""
    model = "sphere (S) + upright cylinder"
    rows = [_weighted_row(i, model, weight, 1.0, 2, "probability", composition_count=2)
            for i, weight in enumerate((0.51, 0.49), 1)]
    rows[1]["least_squares_values"] = {"D_1": 58.0}
    rows[1]["posterior"]["D_1"] = [58, 58, 52, 70, 45, 80]  # 50 of the first lies below 52, 58 inside [40, 60]
    report = _fit_report(rows)
    assert report["needs_attention"] == []
    assert "2 solutions of this model with overlapping 68 % intervals" in _decision(report, "fit")["decision"]


@pytest.mark.parametrize("missing_interval", [False, True], ids=["separate-intervals", "missing-interval"])
def test_same_model_flags_only_the_unresolved_parameter(missing_interval):
    model = "sphere (S) + upright cylinder"
    rows = [_weighted_row(i, model, weight, 1.0, 2, "probability", composition_count=2)
            for i, weight in enumerate((0.8, 0.2), 1)]
    if missing_interval:
        del rows[1]["posterior"]["h_2"]
    else:
        # The 68 % intervals of D (1) do not overlap: 50 [40, 60] and 90 [75, 105].
        rows[1]["least_squares_values"] = {"D_1": 90.0}
        rows[1]["posterior"]["D_1"] = [90, 90, 75, 105, 60, 120]
    report = _fit_report(rows)
    point, = report["needs_attention"]
    assert point["item"] == "values"
    if missing_interval:
        assert "h (2)" in point["why"] and "68 % interval unavailable" in point["why"]
    else:
        for text in ("D (1)", "50 [40, 60] nm", "90 [75, 105] nm"):
            assert text in point["why"]
    # The shape settles what the curve leaves open: asked in the field of the Results step (--shape).
    assert point["option"] == "particle_shape" and point["hint"].startswith("If you know the particle shape")
    assert "Fitting" in point["hint"]
    assert "overlapping" not in _decision(report, "fit")["decision"]


@pytest.mark.parametrize("shares, checked", [((0.005, 0.004), False), ((0.3, 0.3), True), ((0.005, 0.38), True)])
def test_values_of_a_population_of_negligible_intensity_are_no_point_to_check(shares, checked):
    """Two solutions of one model placing D (1) apart: no point to check while population 1 has less than 1 % of the
    intensity in both (its values are not results); one when it scatters a fair share in either, the other solution
    then describing the curve with a population the reported one leaves aside."""
    model = "sphere (S) + upright cylinder"
    rows = [_weighted_row(i, model, weight, 1.0, 2, "probability", composition_count=2)
            for i, weight in enumerate((0.8, 0.2), 1)]
    for row, share in zip(rows, shares):
        for component, part in zip(row["components"], (share, 1 - share)):
            component["weight"] = part
    rows[1]["least_squares_values"] = {"D_1": 90.0}
    rows[1]["posterior"]["D_1"] = [90, 90, 75, 105, 60, 120]
    report = _fit_report(rows)
    assert [item["item"] for item in report["needs_attention"]] == (["values"] if checked else [])


@pytest.mark.parametrize("weight_key,label", [("probability", "probability"), ("bic_weight", "BIC weight")])
def test_competing_models_are_listed_by_composition_weight_once(weight_key, label):
    from src.gimap.features.assistant.application.gisaxs_choice import rivals

    first_model = "sphere (S) + upright cylinder"
    second_model = "upright cylinder (S) + upright cylinder"
    rows = [_weighted_row(1, first_model, 0.60, 0.60, 1, weight_key, composition_count=2)]
    for rank, weight in enumerate((0.18, 0.14, 0.08), 2):
        row = _weighted_row(rank, second_model, weight, 0.40, 3, weight_key, composition_count=2)
        row["components"][0]["type"] = "vertical_cylinder"
        rows.append(row)
    report = _fit_report(rows)
    point, = report["needs_attention"]
    assert point["item"] == "model" and point["why"].count(second_model) == 1
    assert f"{first_model} (0.60)" in point["why"] and f"{second_model} (0.40)" in point["why"]
    if weight_key == "bic_weight":
        assert "BIC weights" in point["why"] and "probabilit" not in point["why"]
    assert "If you know the particle shape" in point["hint"] and point["option"] == "particle_shape"
    assert _decision(report, "fit")["decision"].endswith(f"{label} 0.60")
    solutions = report["gisaxs"]["fit"]["solutions"]
    assert [row[weight_key] for row in solutions] == [0.60, 0.18, 0.14, 0.08]
    assert rivals([solutions[0], *reversed(solutions[1:])]) == [solutions[1]]


# -- a wrong nominal αi: replaced only when two features of the frame each exclude it ------------------------


@pytest.fixture(scope="module")
def wrong_angle_runs():
    """GALAXI with the novice's αi of 0.2° (published 0.463°): the specular spot alone, then with the Si Yoneda band."""
    from src.gimap.app.headless_assistant import open_headless_session

    session = open_headless_session(DATA / GALAXI["frame"], saved_profiles=False)
    try:
        options = dict(technique="gisaxs", geometry=_geometry(), incidence_deg=0.2, fit=False)
        alone = session.run_pipeline(PipelineOptions(**options))
        guided, _written = _guided(session)
        guided.frame_shown(alone["frame"])
        guided._finished(alone)
        guided.edit_angle.setChecked(True)  # Review αi
        review = (guided.angle_review.text.text(), guided.angle_review.use_frame.isVisibleTo(guided.inputs),
                  guided.angle_review.use_frame.text())
        guided.results.deleteLater()
        with_band = session.run_pipeline(PipelineOptions(yoneda_material="Si", **options))
        yield alone, with_band, review
    finally:
        session.close()


def test_one_feature_against_a_nominal_angle_keeps_it_and_asks(wrong_angle_runs) -> None:
    from src.gimap.features.assistant.application.pipeline_roll import FRAME_INCIDENCE_ITEM
    from src.gimap.features.assistant.presentation.guided_results import automatic_outcome

    report, _with_band, (text, use_frame, label) = wrong_angle_runs
    record = report["incidence_measurement"]
    assert record["decision"] == "uncorroborated" and tuple(record["used_estimators"]) == ("specular",)
    assert record["applied_deg"] is None and abs(record["deg"] - GALAXI["incidence_deg"]) < 3 * record["error_deg"]
    assert report["geometry"]["incidence_deg"] == pytest.approx(0.2)
    (point,) = [item for item in report["needs_attention"] if item["item"] == FRAME_INCIDENCE_ITEM]
    assert point["option"] is None
    assert point["why"].startswith("The frame estimate αi = 0.4615 ± 0.0042° rests on the specular-like spot alone")
    assert "--incidence-deg 0.462" in point["hint"] and "--keep-incidence" in point["hint"]
    assert automatic_outcome(report) == ("warn", "Done · Review αi")
    assert "Fewer than two features exclude the nominal angle" in pipeline_markdown(report)
    # Review αi: the nominal angle, the frame estimate with its feature, the angle in use, and one click for it.
    assert "Nominal αi 0.2° · Your answer" in text and "Frame estimate 0.4615 ± 0.0042° · specular-like spot only" in text
    assert "In use: αi 0.2° · nominal αi: the frame estimate rests on one feature" in text
    assert use_frame and label == "Use frame αi 0.462°"


def test_two_features_against_a_nominal_angle_replace_it(wrong_angle_runs) -> None:
    from src.gimap.features.assistant.application.pipeline_roll import FRAME_INCIDENCE_ITEM

    _alone, report, _review = wrong_angle_runs
    record = report["incidence_measurement"]
    assert record["decision"] == "disagreement" and tuple(record["used_estimators"]) == ("specular", "yoneda")
    assert record["dominant_estimator"] == "specular"  # most of the weight, yet the band excludes 0.2° on its own
    assert abs(report["geometry"]["incidence_deg"] - GALAXI["incidence_deg"]) < 3 * record["error_deg"]
    assert not [item for item in report["needs_attention"] if item["item"] == FRAME_INCIDENCE_ITEM]
    assert ("Features that each exclude the nominal angle on their own: the specular-like spot, the Yoneda band."
            in pipeline_markdown(report))


def test_the_answer_card_leads_an_undetermined_value_with_that_and_marks_a_kept_angle(shoulder_run) -> None:
    """A value the curve does not fix starts with "not determined", the number of the fit shown after it; a good χ²ᵣ
    of an ambiguous answer says that other values fit as well; an αi kept against the frame is not a ✓."""
    import copy

    from src.gimap.features.assistant.application import chosen_solution
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    _session, report = shoulder_run
    report = copy.deepcopy(report)
    fit = report["gisaxs"]["fit"]
    index, best = chosen_solution(fit)
    fit["solutions"] = [best]  # one model: the ambiguity comes from the bounds alone
    best["at_bounds"] = [{"parameter": "R", "component": 0, "bound": "upper"},
                         {"parameter": "D", "component": 0, "bound": "upper"}]
    best["components"][0]["D"] = 120.0
    rows = {row.name: row for row in gisaxs_rows(report)}
    assert rows["R"].value.startswith("not determined (this fit ") and rows["R"].mark == "check"
    # (the number fitted, for the radius it assumed, is in the tooltip)
    assert rows["D"].value == ("not determined: it needs R, which is not determined; see the length scale "
                               "2π/q* = 55.8 nm above: not necessarily the spacing")
    assert rows["D"].tip.startswith("This fit gives D = 120 nm")
    assert rows["D"].mark == "check"
    assert rows["Fit quality χ²ᵣ"].value.endswith(" — other models or values fit as well")
    best["at_bounds"] = []
    rows = {row.name: row for row in gisaxs_rows(report)}
    assert not rows["R"].value.startswith("not determined") and rows["R"].mark == "ok"
    assert " — " not in rows["Fit quality χ²ᵣ"].value
    assert rows["Incidence angle αi"].mark == "ok"
    report["incidence_measurement"] = {"decision": "user_override", "override_deg": 0.075, "deg": 0.5,
                                       "error_deg": 0.01}  # kept on request, the frame 40 σ away
    assert {row.name: row for row in gisaxs_rows(report)}["Incidence angle αi"].mark == "check"


def test_a_distance_follows_the_order_the_curve_shows(galaxi_run) -> None:
    """σnn/D at its upper bound leaves no neighbour peak to place D: D is not determined; at its lower bound D is
    still read from the peak, and only σnn/D is named."""
    import copy

    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.application import chosen_solution
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    _session, report = galaxi_run
    report = copy.deepcopy(report)
    fit = report["gisaxs"]["fit"]
    _index, best = chosen_solution(fit)
    fit["solutions"] = [best]
    best["flags"], best["components"][0]["D"] = [], 120.0
    best["at_bounds"] = [{"parameter": "sigma_nn", "component": 0, "bound": "upper"}]
    rows = {row.name: row for row in gisaxs_rows(report)}
    assert rows["D"].value == ("not determined (this fit 120 nm) — σnn/D at its upper bound: the curve shows no "
                               "neighbour order") and rows["D"].mark == "check"
    assert rows["Model"].mark == "ok"  # the size is determined: the composition stands
    apply_language("zh")
    try:
        assert {row.name: row for row in gisaxs_rows(report)}["D"].value.endswith("σnn/D 停在上限：曲线上看不出近邻有序")
    finally:
        apply_language(DEFAULT_LANGUAGE)
    best["at_bounds"][0]["bound"] = "lower"
    best["intervals"]["D_1"] = {"low68": 112.0, "high68": 131.0}
    rows = {row.name: row for row in gisaxs_rows(report)}
    assert rows["D"].value == "120 nm · 68 % interval 112–131 nm — σnn/D not determined" and rows["D"].mark == "check"
    best["at_bounds"] = []
    assert {row.name: row for row in gisaxs_rows(report)}["D"].mark == "ok"
    # A distance without its interval is no ✓: a number must say its uncertainty (walkthrough: D (1) ✓ 5.36 nm alone).
    del best["intervals"]["D_1"]
    rows = {row.name: row for row in gisaxs_rows(report)}
    assert rows["D"].value == "120 nm — 68 % interval unavailable" and rows["D"].mark == "check"


def test_an_upright_cylinder_that_may_stand_for_spheres_leaves_the_shape_open(galaxi_run) -> None:
    """On 200 cuts simulated with the reflected waves on Si (tools/benchmarks/auto_shape.py), an upright cylinder
    reported at q_z·R above 2 (flag ``cyl_sphere``) was mostly spheres: the Model row is tentative and the R row says
    so, its value kept."""
    import copy

    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.application import chosen_solution
    from src.gimap.features.assistant.presentation.guided_glance import SHAPE_OPEN, SPHERES_TOO, gisaxs_rows

    _session, report = galaxi_run
    report = copy.deepcopy(report)
    fit = report["gisaxs"]["fit"]
    _index, best = chosen_solution(fit)
    fit["solutions"] = [best]
    best["model"], best["at_bounds"], best["flags"] = "upright cylinder (S)", [], []
    rows = {row.name: row for row in gisaxs_rows(report)}
    assert rows["Model"].mark == "ok" and rows["R"].mark == "ok"
    assert rows["R"].value == "6.10 nm · 68 % interval 5.9–6.3 nm · upright cylinder (S)" and rows["R"].tip == ""
    # A radius with no interval and no other model to move it says so, without ✓ (as the D row).
    intervals = best.pop("intervals")
    rows = {row.name: row for row in gisaxs_rows(report)}
    assert rows["R"].value == "6.1 nm · upright cylinder (S) — 68 % interval unavailable" and rows["R"].mark == "check"
    best["intervals"] = intervals
    best["flags"] = ["cyl_sphere:R_1"]
    rows = {row.name: row for row in gisaxs_rows(report)}
    # (the letter in words once: the table and the files keep "(S)")
    assert rows["Model"].value == f"upright cylinder (S, with a distance D between neighbours) — {SHAPE_OPEN}"
    assert rows["Model"].mark == "check"
    assert rows["R"].value.startswith("6.10 nm · 68 % interval 5.9–6.3 nm · upright cylinder (S) — " + SPHERES_TOO)
    assert rows["R"].mark == "check"
    assert rows["D"].mark == "ok"  # the distance does not depend on the shape
    apply_language("zh")
    try:
        assert {row.name: row for row in gisaxs_rows(report)}["模型"].value.endswith("暂定：半径相近的球也可能同样描述这条切线")
    finally:
        apply_language(DEFAULT_LANGUAGE)


def test_the_distance_of_particles_of_undetermined_size_is_not_determined_and_the_model_is_tentative():
    """As in a sweep of the GALAXI frame over αi and network seeds: the dominant population's R took several values
    while its D stayed near one value far from the reference, and was shown as a result. A D belongs to particles of
    a size: while R is not determined, neither is D, and the composition is a description of the curve."""
    from src.gimap.features.assistant.application.gisaxs_report import fit_rows
    from src.gimap.features.assistant.presentation.guided_glance import SIZE_UNSETTLED, gisaxs_rows

    model = "sphere (S) + upright cylinder"
    rows = [_weighted_row(i, model, weight, 1.0, 2, "probability", composition_count=2)
            for i, weight in enumerate((0.6, 0.4), 1)]
    for row in rows:
        for component, share in zip(row["components"], (0.9, 0.1)):
            component["weight"] = share
    rows[1]["least_squares_values"] = {"R_1": 9.0}  # 3 [2, 4] and 9 [8, 10] nm: two modes, D (1) alike
    rows[1]["posterior"]["R_1"] = [9, 9, 8, 10, 7, 11]
    report = _fit_report(rows)
    assert "R (1) not determined: other fits of this model give 9 nm; D (1) of these particles is not determined either" \
        in "\n".join(fit_rows(report["gisaxs"]["fit"]))
    shown = {row.name: row for row in gisaxs_rows(report)}
    assert shown["R (1)"].value.startswith("not determined (this fit 3") and shown["R (1)"].mark == "check"
    assert shown["D (1)"].value.startswith("not determined: it needs R (1), which is not determined")
    named = model.replace("(S)", "(S, with a distance D between neighbours)")
    assert shown["Model"].value == f"{named} — {SIZE_UNSETTLED}" and shown["Model"].mark == "check"
    assert shown["R (2)"].mark == "ok"


def test_a_population_of_negligible_intensity_shows_no_distance():
    """The paracrystal of a population with a negligible share of the intensity (here 0.1 %) is not a result: its
    R row says the population is negligible, and no D row is shown for it."""
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    row = _weighted_row(1, "sphere (S) + upright cylinder", 1.0, 1.0, 1, "probability", composition_count=1)
    for component, share in zip(row["components"], (0.001, 0.999)):
        component["weight"] = share
    shown = {item.name: item for item in gisaxs_rows(_fit_report([row]))}
    assert shown["R (1)"].mark == "none" and "negligible" in shown["R (1)"].value
    assert "D (1)" not in shown and shown["R (2)"].mark == "ok"


def test_a_broad_peak_is_named_so_wherever_the_length_scale_is_shown(shoulder_run) -> None:
    """A maximum of the cut that the peak search does not resolve (``broad_maximum``, PM 8.4) is a broad peak in the
    decision, the report, the batch table, the outcome line and the answer card — not a shoulder."""
    import copy

    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.application.gisaxs_procedure import GisaxsProcedureMixin
    from src.gimap.features.assistant.application.gisaxs_report import gisaxs_batch_row, gisaxs_sections
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    _session, report = shoulder_run
    report = copy.deepcopy(report)
    spacing = report["gisaxs"]["spacing"] = {**report["gisaxs"]["spacing"], "kind": "broad_maximum"}
    d = f"{spacing['distance_nm']:.3g}"
    decided = []
    run = SimpleNamespace(_call=lambda _tool: {"spacing": spacing, "structure": None},
                          _decide=lambda what, decision, why: decided.append((what, decision, why)))
    GisaxsProcedureMixin._spacing(run)
    assert decided[0][1] == f"2π/q* = {d} nm at a broad peak of the cut (|qy| = {spacing['q']:.4g} Å⁻¹)"
    section = "\n".join(gisaxs_sections(report))
    assert "at a broad peak of the cut" in section and "a change of slope" not in section
    assert gisaxs_batch_row(report)[1] == f"{d} (broad peak)"
    assert f"2π/q* = {d} nm (broad peak)" in outcome_summary(report)
    assert gisaxs_rows(report)[0].value == f"{d} nm (broad peak)"
    apply_language("zh")
    try:
        assert gisaxs_rows(report)[0].value == f"{d} nm（宽峰）"
        assert f"2π/q* = {d} nm（宽峰）" in outcome_summary(report)
    finally:
        apply_language(DEFAULT_LANGUAGE)


def test_a_poor_fit_is_a_check_of_the_result_not_a_question() -> None:
    """A finished GISAXS run whose only points are checks of its fit (a poor fit, a value at a bound) completed with
    checks: nothing to answer and run again. A point that asks the particle shape still asks for input."""
    from src.gimap.features.assistant.application.pipeline_report import pipeline_markdown

    check = {"item": "fit", "why": "The reported solution (sphere) misses the curve.", "option": None, "hint": ""}
    report = {"ok": True, "procedure": "gisaxs", "frame": "synthetic.tif", "needs_attention": [check]}
    text = pipeline_markdown(report)
    assert "Status: **COMPLETED WITH CHECKS**" in text and "## Checks of the results" in text
    assert "answer, then run again" not in text
    asking = dict(check, option="shape")
    text = pipeline_markdown(dict(report, needs_attention=[check, asking]))
    assert "Status: **COMPLETED, NEEDS INPUT**" in text and "answer, then run again" in text


def test_the_length_scale_of_a_resolved_peak_carries_its_error_and_a_shoulder_none():
    """2π/q* of a resolved side maximum is said with the standard error of its fitted position; a shoulder or a broad
    peak, whose position the form factor and the background move by more, with three digits and its kind."""
    from src.gimap.features.assistant.application.report_numbers import spacing_number
    from src.gimap.shared.cut_spacing import cut_spacing
    from src.gimap.shared.numbers import format_number
    from tests.test_gisaxs_model_free import _peak_cut

    cut = _peak_cut()
    spacing = cut_spacing(cut.x, cut.intensity, cut.sigma, cut.pixels).spacing
    assert spacing.kind == "maximum" and math.isfinite(spacing.distance_err_nm)
    record = {"kind": "maximum", "distance_nm": spacing.distance_nm, "distance_err_nm": spacing.distance_err_nm}
    assert spacing_number(record) == format_number(spacing.distance_nm, spacing.distance_err_nm)
    assert " ± " in spacing_number(record)
    assert spacing_number({"kind": "shoulder", "distance_nm": 55.62, "distance_err_nm": None}) == "55.6"
    assert spacing_number({"kind": "broad_maximum", "distance_nm": 7.624}) == "7.62"


def test_the_angle_review_names_the_entered_angle_before_a_frame_estimate():
    """Before any frame estimate (a new frame, or one made by Combine Detector Positions), Review αi names the αi of
    the bar with its source, not “No αi given” beside “In use: αi …”."""
    from src.gimap.features.assistant.presentation.guided_angle import comparison_lines

    lines = comparison_lines(None, 0.35, (0.35, "Entered"))
    assert lines[0] == "Nominal αi 0.35° · Entered" and lines[-1].startswith("In use: αi 0.35°")
    assert comparison_lines(None, None)[0] == "No αi given"
    assert comparison_lines({}, None, ("not a number", "Notes"))[0] == "No αi given"


def test_the_angle_review_marks_a_spot_on_the_yoneda_band_s_row() -> None:
    """With no αc a spot on the band's row stays the specular-like spot; Review αi says what else it can be."""
    from src.gimap.features.assistant.presentation.guided_angle import comparison_lines

    record = {"specular": {"deg": .467, "error_deg": .027}, "deg": .467, "error_deg": .027,
              "used_estimators": ["specular"], "reference_deg": .4, "reference_source": "profile",
              "decision": "agreement", "specular_on_band": {"deg": .467, "error_deg": .027, "used": True}}
    shown = "\n".join(comparison_lines(record, .4))
    assert ("specular-like spot 0.467 ± 0.027° (on the Yoneda band's row: the band's crest unless αi equals its αc)"
            in shown)


def test_an_open_angle_review_follows_the_frame_shown_again(tmp_path) -> None:
    """Measure αi, or Use frame αi, analyses the frame again: an open Review αi says the new comparison, not the old
    one (it was refreshed only when opened)."""
    from types import SimpleNamespace

    from src.gimap.features.assistant.presentation.guided_frames import GuidedFramesMixin

    frame = tmp_path / "frame.tif"
    frame.write_bytes(b"")
    refreshed = []
    fake = SimpleNamespace(results=SimpleNamespace(), _busy=lambda: True, _frames_given=None, _pending_path=None,
                           angle_review=SimpleNamespace(isVisible=lambda: True),
                           _refresh_angle_review=lambda: refreshed.append(True))
    GuidedFramesMixin.frame_shown(fake, str(frame))
    assert refreshed == [True]
    fake.angle_review = SimpleNamespace(isVisible=lambda: False)
    GuidedFramesMixin.frame_shown(fake, str(frame))
    assert refreshed == [True]


def test_a_peak_beyond_the_end_of_the_cut_is_reported_as_a_bound_everywhere(shoulder_run) -> None:
    """A cut that rises to the end of its range has a side maximum the detector cuts off: the run says 2π/q* ≤ … nm
    (PM 8.4), as Analyze's numbers without a model do, in report.md, the batch table, the summary and the rows, not
    "no side maximum". Invented values."""
    import copy

    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.application.gisaxs_report import gisaxs_batch_row, gisaxs_sections
    from src.gimap.features.assistant.presentation.guided_gisaxs import outcome_summary
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    _session, report = shoulder_run
    report = copy.deepcopy(report)
    report["gisaxs"]["spacing"] = None
    report["gisaxs"]["structure"] = None
    report["gisaxs"]["rise_to_end"] = {"lowest_q": 0.02, "from_q": 0.0545, "end_q": 0.06, "significance": 40.0,
                                       "bound_nm": 2 * math.pi / 0.0545 / 10}
    text = "\n".join(gisaxs_sections(report))
    assert "- 2π/q* ≤ 11.53 nm: no maximum inside the measured range" in text and "No side maximum" not in text
    assert gisaxs_batch_row(report)[1] == "≤ 11.53 (peak beyond the end)"
    row = {row.name: row for row in gisaxs_rows(report)}["Length scale 2π/q*"]
    assert row.value == "≤ 11.5 nm (peak beyond the end of the cut)" and row.mark == "partial"
    assert "0.0545 to 0.06 Å⁻¹" in row.tip
    assert "2π/q* ≤ 11.5 nm (peak beyond the end of the cut)" in outcome_summary(report)
    apply_language("zh")
    try:
        assert {row.name: row for row in gisaxs_rows(report)}["特征长度 2π/q*"].value == "≤ 11.5 nm（峰在切线末端之外）"
        assert "2π/q* ≤ 11.5 nm（峰在切线末端之外）" in outcome_summary(report)
    finally:
        apply_language(DEFAULT_LANGUAGE)


def test_the_length_scale_decision_gives_the_bound_of_a_peak_beyond_the_end() -> None:
    """The decision of the run for a cut that rises to its end: the bound, and why (PM 8.4). A stand-in tool answer."""
    from types import SimpleNamespace

    from src.gimap.features.assistant.application.gisaxs_procedure import GisaxsProcedureMixin

    decided = []
    rise = {"lowest_q": 0.02, "from_q": 0.0545, "end_q": 0.06, "significance": 40.0, "bound_nm": 11.53}
    stand_in = SimpleNamespace(_call=lambda name: {"spacing": None, "rise_to_end": rise, "structure": None},
                               _decide=lambda what, decision, why: decided.append((what, decision, why)))
    GisaxsProcedureMixin._spacing(stand_in)
    what, decision, why = decided[0]
    assert what == "length scale" and decision == "2π/q* ≤ 11.5 nm (peak beyond the end of the cut)"
    assert why.startswith("the cut falls from qy = 0") and why.endswith("(from |qy| = 0.0545 to 0.06 Å⁻¹)")


def test_a_brightest_row_above_any_critical_angle_is_a_point_to_check_not_the_band() -> None:
    """The automatic run's horizontal cut at a brightest row above the critical angle of any material (a beam centre
    or αi that is off): its decision says it is no Yoneda band, and the beam centre goes to To check, its hint
    saying that y counts from the top edge. Stand-in cut status."""
    from types import SimpleNamespace

    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.application.gisaxs_procedure import (ABOVE_ANY_HINT, YONEDA_WHY,
                                                                           GisaxsProcedureMixin)
    from src.gimap.features.assistant.presentation.guided_words import words

    decided, attention = [], []
    cuts = {"horizontal_source": "yoneda", "yoneda_alpha_f_deg": 1.3644, "yoneda_above_any": 0.5896,
            "horizontal_rows": [0.0, 5.0], "horizontal_pixel_rows": [0, 5]}
    stand_in = SimpleNamespace(catalog=SimpleNamespace(results=SimpleNamespace(status={"gisaxs": cuts})),
                               _decide=lambda what, decision, why: decided.append((what, decision, why)),
                               _attention=lambda *item: attention.append(item))
    GisaxsProcedureMixin._horizontal_cut(stand_in, cuts)
    assert decided[0][1].startswith("at the brightest row beside the specular rod, αf = 1.364°")
    assert decided[0][1].endswith(": no Yoneda band") and decided[0][2] != YONEDA_WHY
    item, why, option, hint = attention[0]
    assert item == "Yoneda band" and "above the critical angle of any material (0.59° at most" in why
    assert hint == ABOVE_ANY_HINT.format(limit="0.59") and "y counts from the top edge" in hint
    assert hint.endswith("between the horizon and αf = 0.59°.")  # (where a band can lie with this geometry)
    apply_language("zh")
    try:
        assert words(why).startswith("镜面反射杆旁最亮的一行在 αf = 1.364°") and "0.59" in words(why)
        assert "y 从所显示图像的上边缘算起" in words(hint) and "αf = 0.59° 之间" in words(hint)
        assert words(decided[0][1]).endswith("：不是 Yoneda 带")
    finally:
        apply_language(DEFAULT_LANGUAGE)
    decided.clear(), attention.clear()  # the reflected beam at the αi in use: αi and the centre are not called off
    GisaxsProcedureMixin._horizontal_cut(stand_in, {**cuts, "yoneda_reflected_beam": True})
    hint = attention[0][3]
    assert hint.startswith("The brightest row is the reflected beam") and "Check the beam centre" not in hint
    assert hint.endswith("between the horizon and αf = 0.59°.")
    decided.clear(), attention.clear()  # a second bright row does not make it a film and its substrate
    GisaxsProcedureMixin._horizontal_cut(stand_in, {**cuts, "yoneda_second_band_alpha_f_deg": 0.9})
    assert decided[0][1].endswith(": no Yoneda band") and attention[0][0] == "Yoneda band"
    decided.clear(), attention.clear()
    GisaxsProcedureMixin._horizontal_cut(stand_in, {**cuts, "yoneda_above_any": None})
    assert decided[0][2] == YONEDA_WHY and attention == []


def _second_search_row():
    # Invented: the second search of this composition places R (2) and D (1) elsewhere, the D one with a lower BIC.
    row = _weighted_row(1, "sphere (S) + upright cylinder", 0.9, 0.9, 1, "probability", composition_count=2)
    row["diagnostics"]["second_search"] = {"seed": 6, "solutions": 4, "bic_limit": 9.21,
                                           "values": {"R_2": {"value": 11.0, "bic_difference": 1.5},
                                                      "D_1": {"value": 20.0, "bic_difference": -0.8}}}
    row["flags"] = ["second_search:D_1~R_2"]
    return row


def test_a_value_a_second_search_places_elsewhere_needs_attention_with_both_values_and_no_interval():
    report = _fit_report([_second_search_row()])
    values = next(item for item in report["needs_attention"] if item["item"] == "values")
    assert values["why"] == (
        "R (2) is 6 nm in the reported solution and 11 nm in a second search of the same model that fits about as "
        "well (BIC 1.5 higher). D (1) is 50 nm in the reported solution and 20 nm in a second search of the same "
        "model that fits better (BIC 0.8 lower). The curve does not decide between these values.")
    assert values["option"] == "particle_shape"  # what a person can answer that the cut cannot
    # the narrow intervals of those two would read as a precision: only the others are given
    assert _decision(report, "fit intervals")["decision"].startswith("R (1) 3.0 [2.0, 4.0] nm, h (2) 8.0 [7.0, 9.0] nm")
    said = ("Second search of the same model (seed 6): 4 solution(s); those with a BIC at most 9.21 higher, or "
            "lower, place ")
    assert any(item["decision"] == said + "R (2), D (1) elsewhere." for item in report["decisions"])
    assert "not determined (this fit 6.0 nm; upright cylinder, other fits of this model give 11 nm)" in (
        outcome_summary(report))


def test_the_glance_card_reads_a_distance_the_second_search_places_elsewhere_as_not_determined(shoulder_run):
    import copy

    from src.gimap.features.assistant.application import chosen_solution
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    report = copy.deepcopy(shoulder_run[1])
    fit = report["gisaxs"]["fit"]
    _index, best = chosen_solution(fit)
    fit["solutions"] = [best]
    shown = float(best["components"][0]["D"])
    best.setdefault("diagnostics", {})["second_search"] = {
        "seed": 1, "solutions": 3, "bic_limit": 9.21, "values": {"D_1": {"value": 2 * shown, "bic_difference": 2.0}}}
    best["flags"] = [*(best.get("flags") or ()), "second_search:D_1"]
    row = {row.name: row for row in gisaxs_rows(report)}["D"]
    assert row.value.startswith(f"not determined (this fit {shown:.3g} nm)") and row.mark == "check"
    assert f"a second search of the same model gives {2 * shown:.3g} nm" in row.value


def test_the_report_and_the_fit_table_mark_a_value_the_second_search_places_elsewhere():
    from src.gimap.features.assistant.application.gisaxs_export import fit_solutions_csv
    from src.gimap.features.assistant.application.gisaxs_report import gisaxs_sections

    row = _second_search_row()
    row["posterior_summary"] = {"R_1": {"median": 3.0, "low68": 2.0, "high68": 4.0},
                                "R_2": {"median": 6.0, "low68": 5.9, "high68": 6.1}}
    row["least_squares_values"] = {"R_1": 3.0, "R_2": 6.0}
    report = _fit_report([row])
    text = "\n".join(gisaxs_sections(report))
    assert "| R_2 | not determined (this fit 6 nm; second search 11 nm) | — | — |" in text
    assert "| R_1 | 3.0 | 3.0 | 2.0–4.0 |" in text  # a value it did not move: as before
    table = fit_solutions_csv(report["gisaxs"]["fit"], "# source: invented").splitlines()
    header = next(line for line in table if line.startswith("rank,"))
    assert header.endswith(",second_search,at_bounds,chosen,fit_quality,not_determined")
    assert "second_search: the R and D that a second search of the same model places elsewhere" in "\n".join(table)
    assert all(line.split(",")[-5] == "R2:11 D1:20" for line in table if line.startswith("1,"))


def test_the_solutions_table_marks_a_value_the_second_search_places_elsewhere():
    from src.gimap.features.assistant.presentation.guided_gisaxs import GisaxsResults

    _app()
    section = GisaxsResults(_fit_report([_second_search_row()]))
    try:
        headers = [section.fit_table.horizontalHeaderItem(i).text() for i in range(section.fit_table.columnCount())]
        cells = {name: section.fit_table.item(0, i).text() for i, name in enumerate(headers)}
        # (a value the curve does not determine: three digits, as the card's tooltip gives it)
        assert cells["R"] == "3.0 / 6 ⚠" and cells["D"] == "50 / – ⚠" and cells["h"] == "– / 8.0"
        tip = section.fit_table.horizontalHeaderItem(0).toolTip()
        assert "a second search of the same model places it elsewhere" in tip
    finally:
        section.deleteLater()

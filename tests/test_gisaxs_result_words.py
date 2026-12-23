"""The words of a GISAXS result of Run Automatic Analysis that a reader takes numbers from: the status line never leads
with a population that scatters a negligible share and says a radius the curve does not determine before its number;
a D whose R is not determined gives no number on its row but the length the curve shows; Fit details names the shapes
as the card does; (S) is said. Invented values."""

from __future__ import annotations


def _report(**extra) -> dict:
    solution = {
        "model": "upright cylinder + sphere (S)", "chi2": 1.05, "rank": 1,
        "components": [{"type": "vertical_cylinder", "weight": 0.0004, "amplitude": 2.0, "R": 3.4},
                       {"type": "sphere", "weight": 0.9996, "amplitude": 3.0e4, "R": 26.0, "D": 720.0}],
        "flags": ["unconstrained:R_2"], "at_bounds": [], "intervals": {},
    }
    solution.update(extra)
    return {"gisaxs": {"spacing": {"distance_nm": 55.6, "kind": "shoulder", "q": 0.0113},
                       "fit": {"solutions": [solution], "chosen": 0}}}


def test_the_status_line_says_the_population_in_use_and_not_determined_first(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_gisaxs import outcome_summary

    line = outcome_summary(_report())
    assert "3.4" not in line and "upright cylinder" not in line  # 0.04 % of the intensity: left aside
    assert "R not determined (this fit 26 nm; sphere (S)" in line


def test_a_distance_of_particles_of_unknown_size_points_to_the_length_of_the_curve(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_glance import (NEEDS_RADIUS, SEE_LENGTH, WITH_SPACING,
                                                                         gisaxs_rows)

    rows = {row.name: row for row in gisaxs_rows(_report())}
    distance = rows["D (2)"]
    assert distance.value == NEEDS_RADIUS.format(name="R (2)") + "; " + SEE_LENGTH.format(d="55.6")
    assert "720" not in distance.value and "D = 720 nm" in distance.tip and distance.mark == "check"
    assert rows["Model"].tip.startswith(WITH_SPACING)
    assert "Fit details" in rows["R (2)"].tip  # its narrow interval is of this model only


def test_fit_details_names_an_upright_cylinder_as_the_card_does(qt_application) -> None:
    from PyQt5.QtWidgets import QLabel

    from src.gimap.features.assistant.presentation.guided_details import SolutionDetails

    details = SolutionDetails()
    try:
        details.show_solution(_report()["gisaxs"]["fit"], 0)
        texts = [label.text() for label in details.findChildren(QLabel)]
        assert any(text.startswith("upright cylinder 1: R") for text in texts)
        assert not any("vertical cylinder" in text for text in texts)
    finally:
        details.deleteLater()


def test_the_values_of_a_poor_or_unfinished_fit_carry_no_check_mark(qt_application) -> None:
    """R and D of a fit that misses the curve are not measurements: their rows say so beside the number, with the
    χ²ᵣ row, and never show ✓ (a good fit's rows do)."""
    from src.gimap.features.assistant.presentation.guided_glance import FIT_DOUBTS, gisaxs_rows

    def rows(**extra):
        solution = {"model": "sphere (S)", "chi2": 1.1, "rank": 1, "flags": [], "at_bounds": [],
                    "intervals": {"R_1": {"low68": 4.2, "high68": 5.2}, "D_1": {"low68": 17.0, "high68": 19.0}},
                    "components": [{"type": "sphere", "weight": 1.0, "amplitude": 1.0, "R": 4.7, "D": 18.0}]}
        solution.update(extra)
        report = {"gisaxs": {"fit": {"solutions": [solution], "chosen": 0}}}
        return {row.name: row for row in gisaxs_rows(report)}

    good = rows()
    assert good["R"].mark == good["D"].mark == good["Fit quality χ²ᵣ"].mark == "ok"
    for extra, kind in (({"misfit": "poor", "chi2": 24.0}, "poor"),
                        ({"misfit": "systematic", "chi2": 6.9}, "systematic"), ({"converged": False}, "unconverged")):
        found = rows(**extra)
        for name in ("R", "D", "Fit quality χ²ᵣ"):
            assert found[name].mark == "check", (kind, name)
        # a poor or unconverged fit's value is not a measurement: “not determined” first; a systematic misfit's is
        # checked against the residuals first, its number kept in front
        lead = "4.70 nm" if kind == "systematic" else "not determined (this fit 4.70 nm)"  # (digits: its interval)
        assert found["R"].value.startswith(lead) and FIT_DOUBTS[kind][0] in found["R"].value, found["R"].value
        # the interval of a fit that misses the curve is not said once its value is “not determined”
        assert ("68 % interval" in found["R"].value) == (kind == "systematic"), found["R"].value
        assert ("68 % interval" in found["D"].value) == (kind == "systematic"), found["D"].value
        assert FIT_DOUBTS[kind][0] in found["D"].value and FIT_DOUBTS[kind][1] in found["D"].tip


def test_a_radius_not_determined_or_from_a_poor_fit_states_no_error(qt_application) -> None:
    """An error said beside a radius tells how far to trust it: a radius the curve does not determine has none, and
    the 68 % interval or the calibrated error of a fit that misses the curve is not one either."""
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    def r_row(fit_extra=None, **extra):
        solution = {"model": "sphere (S)", "chi2": 1.1, "rank": 1, "flags": [], "at_bounds": [],
                    "intervals": {"R_1": {"low68": 4.2, "high68": 5.2}, "D_1": {"low68": 17.0, "high68": 19.0}},
                    "components": [{"type": "sphere", "weight": 1.0, "amplitude": 1.0, "R": 4.7, "D": 18.0}]}
        solution.update(extra)
        fit = {"solutions": [solution], "chosen": 0, **(fit_extra or {})}
        return {row.name: row for row in gisaxs_rows({"gisaxs": {"fit": fit}})}["R"]

    assert r_row().value == "4.70 nm · 68 % interval 4.2–5.2 nm · sphere (S)" and r_row().mark == "ok"
    at_bound = r_row(at_bounds=[{"parameter": "R", "component": 0, "bound": "upper"}])
    assert at_bound.value.startswith("not determined") and "68 % interval" not in at_bound.value, at_bound.value
    # The shape given at level 3: the calibrated error of such radii (``radius_error``) …
    given = {"shape": "sphere", "substrate_level": 3}
    assert "within about 23 %" in r_row(given, flags=["qzR_cov:R_1"]).value
    poor = r_row(given, flags=["qzR_cov:R_1"], misfit="poor", chi2=24.0)  # … is no error of a fit that misses the curve
    assert poor.value.startswith("not determined") and "within about" not in poor.value, poor.value


def test_a_run_again_on_the_same_frame_says_the_chi2_of_the_run_before_beside_its_own(qt_application) -> None:
    """Run Again with a substrate given: the fit's notes ask to compare the two χ²ᵣ, so the row of χ²ᵣ says the one of
    the run before on this frame and what it was given; a run on another frame does not."""
    from src.gimap.features.assistant.presentation.guided_frames import remember_fit_before
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    before = dict(_report(chi2=1.195), frame="/data/film_0001.tif")
    again = dict(_report(chi2=1.148), frame="/data/film_0001.tif")
    again["gisaxs"]["fit"]["substrate"] = {"material": "Si"}
    remember_fit_before(again, before)
    assert again["gisaxs"]["fit"]["before"] == {"chi2": 1.195, "model": "upright cylinder + sphere (S)",
                                                "substrate": None, "shape": None}
    row = {row.name: row for row in gisaxs_rows(again)}["Fit quality χ²ᵣ"]
    assert row.value.endswith(" · the run before on this frame: 1.195 (substrate not given, shape not given)")
    assert "1.148" in row.value
    elsewhere = dict(_report(chi2=1.1), frame="/data/film_0002.tif")
    remember_fit_before(elsewhere, again)
    assert "before" not in elsewhere["gisaxs"]["fit"]
    shaped = dict(_report(chi2=1.3), frame="/data/film_0001.tif")
    remember_fit_before(shaped, dict(again, gisaxs={"fit": dict(again["gisaxs"]["fit"], shape="sphere")}))
    row = {row.name: row for row in gisaxs_rows(shaped)}["Fit quality χ²ᵣ"]
    assert row.value.endswith("(on Si, spheres given)")

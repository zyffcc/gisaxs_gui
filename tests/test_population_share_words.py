"""A population's part of a GISAXS solution is said one way: its share of the intensity over the fitted points, as
the Results card gives it, in the solution's Fit details and in the solutions table's tooltip — not the weight (the
normalised Scale), which is near 0 for a population of small particles that carries a tenth of the intensity. A
record without the share keeps its weight. Invented solutions."""

from __future__ import annotations

from PyQt5.QtWidgets import QLabel


def _fit(shares=(0.098, 0.902)):
    components = [{"type": "vertical_cylinder", "R": 3.5, "sigma_R": 0.09, "weight": 0.0, "amplitude": 57.9},
                  {"type": "sphere", "R": 25.0, "sigma_R": 0.28, "D": 620.0, "sigma_nn": 0.17, "weight": 1.0,
                   "amplitude": 2.67e6}]
    for component, share in zip(components, shares):
        if share is not None:
            component["intensity_share"] = share
    solution = {"rank": 1, "model": "upright cylinder + sphere (S)", "probability": 0.84, "chi2": 1.1,
                "components": components}
    return {"solutions": [solution], "chosen": 0}


def _texts(fit):
    from src.gimap.features.assistant.presentation.guided_details import SolutionDetails

    details = SolutionDetails()
    try:
        details.show_solution(fit, 0)
        return [label.text() for label in details.findChildren(QLabel)]
    finally:
        details.deleteLater()


def test_fit_details_give_each_population_its_share_of_the_intensity_not_its_weight():
    texts = _texts(_fit())
    assert "share of the intensity" in texts and "9.8 %" in texts and "90 %" in texts
    assert "weight" not in texts


def test_a_record_without_the_share_keeps_the_weight():
    texts = _texts(_fit((None, None)))
    assert "weight" in texts and "share of the intensity" not in texts


def test_the_solutions_tooltip_says_the_share_too():
    from src.gimap.features.assistant.presentation.guided_gisaxs import _details

    tip = _details(_fit()["solutions"][0], _fit()["solutions"])
    assert "share of the intensity 9.8 %" in tip and "share of the intensity 90 %" in tip and "weight 0" not in tip


def test_the_share_has_its_chinese_name():
    from src.gimap.app.presentation.i18n import translate
    from src.gimap.features.assistant.presentation.guided_populations import SHARE_NAME

    assert translate(SHARE_NAME, "zh") == "强度占比"

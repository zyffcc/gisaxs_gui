"""The reflected paths of a horizontal cut change the curve of spheres, hemispheroids and lying cylinders. An upright
cylinder's form factor separates into a q_y and a q_z factor, so every path has the same q_y dependence along the cut
and changes only the scale: neither the substrate nor the reflection coefficient changes its curve, except through the
coherent height average of the DA. The Methods, the fit report, the decisions and the poor-fit hint of the automatic
analysis must not say otherwise. Invented models and fits."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.application import fit_methods as fm
from src.gimap.features.fitting.domain.fit_model import FitModel, evaluate, new_component, reflected_paths
from src.gimap.shared.methods_text import render

ANGLES = {("globals", "alpha_i"): 0.2, ("globals", "alpha_f"): 0.14, ("globals", "wavelength"): 0.1033,
          ("globals", "refl_amp"): 0.3}


def _text(*families) -> str:
    model = FitModel(components=tuple(new_component(family, radius=10.0, distance=40.0) for family in families))
    return " ".join(render(phrase, str) for phrase in fm._geometry_sentences(model.with_values(ANGLES)))


def test_the_methods_say_the_substrate_does_not_change_upright_cylinders() -> None:
    alone = _text("vertical_cylinder", "vertical_cylinder")
    assert "do not change the fitted curve" in alone and "substrate-reflected" not in alone
    assert alone.count("separates into a q_y and a q_z factor") == 1  # said once for both populations
    spheres = _text("sphere")
    assert "substrate-reflected exit beam" in spheres and "does not change" not in spheres
    mixed = _text("sphere", "vertical_cylinder")
    assert "substrate-reflected exit beam" in mixed and "For some particle terms the substrate" in mixed
    for template in (fm.NO_REFLECTED_PATH, fm.SOME_WITHOUT_PATH, *fm.NO_PATH_WORDS.values()):
        assert template in fm.TEMPLATES and translate(template, "zh") != template


def test_the_automatic_analysis_does_not_blame_the_substrate_for_a_poor_fit_of_upright_cylinders() -> None:
    from src.gimap.features.assistant.application import gisaxs_procedure as gp
    from tests import test_poor_fit_with_substrate as poor

    def cylinders(rank, composition, probability, **kwargs):
        row = original(rank, composition, probability, **kwargs)
        return {**row, "components": [{**component, "type": "vertical_cylinder"} for component in row["components"]]}

    import tests.test_gisaxs_particle_shape as shape
    original = shape._row
    shape._row = cylinders
    try:
        report = poor._poor_run(substrate="Si")
    finally:
        shape._row = original
    assert poor._fit_hints(report) == [gp.POOR_FIT_HINT]
    decisions = [item for item in report["decisions"] if item.get("what") == "substrate"]
    assert decisions and all(item.get("why") == gp.SUBSTRATE_UNUSED_WHY for item in decisions)
    assert translate(gp.SUBSTRATE_UNUSED_WHY, "zh") != gp.SUBSTRATE_UNUSED_WHY


def _shape(component, reflection: float) -> np.ndarray:
    model = FitModel(components=(component,)).with_values({**ANGLES, ("globals", "refl_amp"): reflection})
    curve = evaluate(model, np.linspace(0.05, 0.6, 60))
    return curve / curve[0]


def test_only_the_height_average_of_the_da_makes_upright_cylinders_depend_on_the_paths() -> None:
    lma = new_component("vertical_cylinder", radius=10.0, distance=40.0, heights=True)
    lma = replace(lma, params={**lma.params, "sigma_h": replace(lma.params["sigma_h"], value=0.3)})
    da = replace(lma, coupling="da")
    assert np.allclose(_shape(lma, 0.1), _shape(lma, 0.8), rtol=1e-9)
    assert not np.allclose(_shape(da, 0.1), _shape(da, 0.8), rtol=1e-3)
    assert not reflected_paths(FitModel(components=(lma,))) and reflected_paths(FitModel(components=(da,)))
    text = " ".join(render(phrase, str) for phrase in fm._geometry_sentences(
        FitModel(components=(da,)).with_values(ANGLES)))
    assert "substrate-reflected exit beam" in text and "does not change" not in text

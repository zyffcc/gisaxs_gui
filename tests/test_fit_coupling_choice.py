"""Sizes that spread enter a paracrystal in one of two ways, LMA or DA, and which one a sample follows is not known
beforehand. Near the interference peak they differ by tens of per cent: islands that follow DA, fitted with LMA,
miss the curve and push H/R to its bound. After such a poor fit Fitting offers the other coupling in one click and
then shows both χ²ᵣ."""
from dataclasses import replace

import pytest

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.application.fit_quality import MISFITS, caution, other_coupling, with_coupling
from tests.test_fit_page import _page, _wait


def _islands(coupling: str):
    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.domain.substrates import Substrate

    si = Substrate("Si")
    component = replace(fm.new_component("hemispheroid", radius=4.0, structure=True, distance=14.0,
                                         law="number_gauss"), coupling=coupling)
    return fm.FitModel((component,), substrate=si).with_values({
        (0, "sigma_R"): 0.15, (0, "aspect"): 0.8, (0, "sigma_nn"): 0.25, ("globals", "alpha_i"): 0.4,
        ("globals", "wavelength"): 0.1045, ("globals", "alpha_f"): si.critical_angle_deg(0.1045)})


def _curve_of(model, tmp_path, name):
    """A horizontal cut of ``model`` from near q = 0 like one from Analyze (|q| in Å⁻¹, counts with σ): its flat
    start holds the beam-tail term, which on a curve starting at the shoulder grows wide enough to stand in for
    DA's scattering of the size spread."""
    import numpy as np

    from src.gimap.features.fitting.domain.fit_model import evaluate

    q = np.linspace(0.005, 2.0, 400)
    clean = evaluate(model, q)
    counts = np.random.default_rng(3).poisson(clean / clean.max() * 1e4).astype(float)
    path = tmp_path / name
    np.savetxt(path, np.column_stack([q / 10.0, counts, np.sqrt(np.maximum(counts, 1.0))]))
    return path


def test_the_other_coupling_is_offered_only_for_sizes_that_spread_under_a_structure_factor():
    model = _islands("lma")
    assert other_coupling(model) == "da" and other_coupling(with_coupling(model, "da")) == "lma"
    assert other_coupling(model.with_values({(0, "sigma_R"): 0.02})) is None  # alike sizes: the same curve
    dilute = replace(model, components=(replace(model.components[0], structure=False),))
    assert other_coupling(dilute) is None
    switched = with_coupling(model, "da")
    assert switched.components[0].coupling == "da" and switched.components[0].params == model.components[0].params


def test_islands_that_follow_da_fitted_with_lma_get_one_click_to_refine_with_da(tmp_path):
    from src.gimap.features.fitting.presentation.single.method_hint import COUPLING_COMPARED

    truth = _islands("da")
    p = _page()
    try:
        assert p.open_curve(_curve_of(truth, tmp_path, "islands_fit_input.dat"))
        p.set_model(with_coupling(truth, "lma").with_values({(0, "R"): 4.5, (0, "aspect"): 0.6}))
        p.run_fit("local")
        _wait(p)
        first = p.session.result
        assert caution(first) in MISFITS
        line, action = p.poor_fit_next(first)
        assert line.startswith("Next: the sizes spread") and "LMA (each size" in line and action[0] == "Refine with DA"
        assert line in p.quality_label.text()
        # the button stays in Results with the line (the status toast closes)
        assert not p.poor_next_button.isHidden() and p.poor_next_button.text() == "Refine with DA"
        action[1]()  # every population with S(q) to DA, Refine
        _wait(p)
        component = p.session.model.components[0]
        assert component.coupling == "da" and p.session.result.chi2_reduced < 1.5
        assert component.value("R") == pytest.approx(4.0, rel=0.03)
        assert component.value("aspect") == pytest.approx(0.8, abs=0.05)
        assert component.value("D") == pytest.approx(14.0, rel=0.02)
        compared = COUPLING_COMPARED.format(coupling="LMA", chi2=f"{first.chi2_reduced:.3g}")
        assert compared in p.quality_label.text()
        # the comparison is made: a misfit after it does not offer the coupling back, nor after a return to LMA
        assert not p.poor_fit_next(p.session.result)[0].startswith("Next: the sizes spread")
        back = replace(p.session.result, model=with_coupling(p.session.result.model, "lma"))
        assert not p.poor_fit_next(back)[0].startswith("Next: the sizes spread")
        assert p.coupling_compared_text(back) == ""  # (its χ²ᵣ is the LMA fit's own)
        # after Search the ranges the advice no longer names it
        assert p.poor_fit_next(replace(p.session.result, method="global"))[0] == (
            "Next: check the model (particle shape, structure factor) and the fitting range.")
    finally:
        p.dispose()


def test_the_coupling_advice_reads_in_chinese():
    from src.gimap.features.fitting.presentation.single import method_hint as hint

    for text in (hint.POOR_NEXT_COUPLING, hint.POOR_NEXT_SEARCHED, hint.REFINE_WITH, hint.COUPLING_COMPARED,
                 *hint.COUPLING_WORDS.values(), "Coupling changed"):
        zh = translate(text, "zh")
        assert zh and zh != text

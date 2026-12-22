"""One verdict on a GISAXS fit: the automatic analysis judges the solution it reports as Fitting's Results judges a
fit — χ²ᵣ above 10 or residuals on one side along stretches of the curve miss the curve, deviations within 1 % of the
intensity are the data's precision — so the same solution is never a poor fit in one place and a good one in the
other. Synthetic curves and the public GALAXI frame with invented fit rows."""

from __future__ import annotations

import numpy as np
import pytest

from src.gimap.features.assistant.application.gisaxs_choice import PRECISE_SHARE, misfit, poor_fit
from src.gimap.features.assistant.application import PipelineOptions
from tests.test_guided_gisaxs import DATA, GALAXI, FakeFitter, _geometry, _row


def _fitted(ripple: float, noise: float):
    """The truth of Fitting's page tests with a slow ripple of ``ripple`` (a fraction of I) and σ = ``noise`` of I,
    fitted from the truth: the fit result and the points it fitted."""
    from src.gimap.features.fitting.application.single_fit import evaluate
    from src.gimap.features.fitting.domain.fit_engine import FitData, fit
    from tests.test_fit_page import Q_NM, _truth

    exact = evaluate(_truth(), Q_NM)
    measured = exact * (1.0 + ripple * np.sin(2 * np.pi * Q_NM / 0.6))
    measured = measured + np.random.default_rng(5).normal(0.0, noise * exact)
    data = FitData.prepare(Q_NM, measured, noise * exact)
    return fit(_truth(), data, method="local"), data


@pytest.mark.parametrize("ripple, noise, word, said", [
    (0.0, 0.02, "", ""),
    (0.004, 0.0005, "precise", ""),  # beyond its tiny noise, but within 1 % of the intensity
    (0.04, 0.002, "poor", "Poor fit"),
])
def test_the_word_for_a_solution_is_what_results_says_of_it(ripple, noise, word, said) -> None:
    from src.gimap.features.fitting.application.fit_quality import solution_caution, solution_verdict

    result, data = _fitted(ripple, noise)
    found, percent = solution_verdict(result.model, data, result.chi2_reduced)
    assert found == word and solution_caution(result.model, data, result.chi2_reduced).startswith(said)
    if word == "precise":
        assert 0 < percent <= 100 * PRECISE_SHARE


def test_the_assistant_takes_the_word_and_keeps_fittings_limits() -> None:
    from src.gimap.features.fitting.application.fit_quality import SYSTEMATIC_RELATIVE

    assert PRECISE_SHARE == SYSTEMATIC_RELATIVE
    assert poor_fit({"misfit": "systematic", "chi2": 1.4}) and poor_fit({"misfit": "poor", "chi2": 40.0})
    assert not poor_fit({"misfit": "precise", "chi2": 40.0}) and not poor_fit({"misfit": "", "chi2": 40.0})
    assert misfit({"chi2": 472.0}) == "poor"  # a solution saved without the word: by χ²ᵣ
    assert misfit({"misfit": "poor", "chi2": 472.0, "converged": False}) == ""  # said as not converged


class WordFitter(FakeFitter):
    """One converged solution of the GALAXI cut that Fitting would call ``word``."""

    def __init__(self, word: str, chi2: float, percent: float):
        super().__init__()
        self.word, self.chi2, self.percent = word, chi2, percent

    def __call__(self, q, intensity, sigma, *, components=(), report=None, cancelled=None, cut_qz=None, grazing=None):
        self.calls.append({"points": len(q), "components": components, "q_min": float(np.min(q))})
        row = _row(q, intensity, sigma, 1, "sphere", 7.18, 16.9, self.chi2)
        row.update(misfit=self.word, misfit_percent=self.percent)
        return [row]


def _report(fitter) -> dict:
    from src.gimap.app.headless_assistant import open_headless_session

    session = open_headless_session(DATA / GALAXI["frame"], saved_profiles=False)
    try:
        session.catalog.fitter = fitter
        return session.run_pipeline(PipelineOptions(technique="gisaxs", geometry=_geometry(),
                                                    incidence_deg=GALAXI["incidence_deg"]))
    finally:
        session.close()


def test_residuals_on_one_side_are_a_point_to_check_and_precise_data_a_decision() -> None:
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.assistant.presentation.guided_words import words

    systematic = _report(WordFitter("systematic", 2.4, 4.2))
    point = next(item for item in systematic["needs_attention"] if item["item"] == "fit")
    assert point["why"].startswith("The reported solution (sphere) misses the curve systematically")
    assert "by up to 4.2 % of the intensity" in point["why"] and "check the residuals before quoting" in point["why"]
    precise = _report(WordFitter("precise", 25.0, 0.6))
    assert not [item for item in precise["needs_attention"] if item["item"] == "fit"]
    caveat = next(item for item in precise["decisions"] if item["decision"].startswith("χ²ᵣ = 25"))
    assert "up to 0.6 % of the intensity" in caveat["decision"] and "1 % of the intensity or less" in caveat["why"]
    apply_language("zh")
    try:
        assert "系统性地偏离曲线" in words(point["why"]) and "最多达强度的 0.6 %" in words(caveat["decision"])
    finally:
        apply_language(DEFAULT_LANGUAGE)

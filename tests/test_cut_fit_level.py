"""The fit of one GISAXS cut (``create_curve_fit``) takes both angles of the cut when they are known, keeps the level
of a replayed record, and says how far it is while it runs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.fitting.bootstrap import create_curve_fit, exit_path_qz

GRAZING = {"wavelength": .105, "alpha_i": .4, "alpha_f": .15}


def _cut():
    from src.gimap.features.fitting.domain.cut_model import population_terms

    q = np.linspace(.05, 2., 120)
    y = 1e5 * population_terms("sphere", q, radius=4.5, radius_spread=.15, distance=16., distance_spread=.19)[0] + 3.
    return q / 10., y, np.sqrt(y)  # q in Å⁻¹, as the analyses give it


def _cut_qz() -> float:
    k = 2 * math.pi / GRAZING["wavelength"]
    return k * (math.sin(math.radians(GRAZING["alpha_i"])) + math.sin(math.radians(GRAZING["alpha_f"])))


def test_both_angles_without_a_substrate_fit_the_exit_reflected_path_and_the_fit_says_how_far_it_is() -> None:
    heard = []
    q, y, sigma = _cut()
    rows = create_curve_fit()(q, y, sigma, components=(1,), cut_qz=_cut_qz(), grazing=GRAZING, report=heard.append)
    diagnostics = rows[0]["diagnostics"]
    assert diagnostics["substrate_level"] == 3
    assert diagnostics["cut_qz_minus"] == pytest.approx(exit_path_qz(GRAZING))
    assert rows[0]["reproduction"]["options"]["qz_minus"] == pytest.approx(exit_path_qz(GRAZING))
    stages = [item["stage"] for item in heard if "stage" in item]
    assert stages[0] == "proposals" and "refinement" in stages and stages[-1] == "sampling"
    assert all(0 <= item["done"] <= item["total"] for item in heard if "stage" in item)
    best = [item for item in heard if "best" in item]
    assert best and best[-1]["best"] == "sphere (S)" and best[-1]["chi2"] > 0


def test_a_replayed_record_of_the_born_term_alone_is_fitted_so_again() -> None:
    q, y, sigma = _cut()
    plan = create_curve_fit()(q, y, sigma, components=(1,), cut_qz=_cut_qz())[0]["reproduction"]["options"]
    assert plan["qz_minus"] is None  # no grazing geometry: level 2
    rows = create_curve_fit(predict_settings=plan)(q, y, sigma, components=(1,), cut_qz=_cut_qz(), grazing=GRAZING)
    assert rows[0]["diagnostics"]["substrate_level"] == 2
    seeded = create_curve_fit(predict_settings={"seed": 1})  # settings that do not name the level: the angles decide
    assert seeded(q, y, sigma, components=(1,), cut_qz=_cut_qz(), grazing=GRAZING)[0]["diagnostics"]["substrate_level"] == 3


def test_the_exit_reflected_path_needs_both_angles() -> None:
    assert exit_path_qz(GRAZING) == pytest.approx(
        2 * math.pi / .105 * (math.sin(math.radians(.4)) - math.sin(math.radians(.15))))
    with pytest.raises(ValueError, match="both positive grazing angles"):
        exit_path_qz({**GRAZING, "alpha_f": 0.})

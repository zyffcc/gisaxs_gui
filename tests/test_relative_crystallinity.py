"""The relative degree of crystallinity of a ring (Physics and Methods 7.13) on synthetic pole figures.

A ring of mean intensity b + A ρ(χ), ρ normalised over the hemisphere, holds ∫ N dχ = A/(2π) whatever its texture.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.analyze.application.pole_figure import PoleFigure
from src.gimap.features.analyze.domain.crystal import fit_pole_figure, fold_profile, pole_models
from src.gimap.shared.orientation_notes import crystallinity_text

SCALE = 5000.0
TRUE = SCALE / (2.0 * math.pi)


def _ring(model: str, fraction: float, width: float, chi0: float, *, wedge: float = 4.0, seed: int = 3,
          scale: float = 1.0):
    chi = np.arange(-89.5, 90.0, 1.0)
    rho = pole_models.pole_density(np.radians(np.abs(chi)), model, fraction, width, chi0)
    background = 40.0
    raw = background + scale * SCALE * rho
    sigma = np.sqrt(raw)
    raw = raw + np.random.default_rng(seed).normal(0.0, sigma)
    raw[np.abs(chi) < wedge] = np.nan
    return fold_profile(chi, raw, sigma, background)


@pytest.mark.parametrize("texture", [("gaussian", 0.2, 15.0, 40.0), ("gaussian", 0.9, 20.0, 0.0)])
def test_a_ring_with_little_intensity_in_the_wedge_gives_one_value_that_holds_every_crystallite(texture) -> None:
    fit = fit_pole_figure(_ring(*texture), texture[0], chi0_deg=None if texture[3] else 0.0, chi_max=90.0)
    rdoc = fit.relative_crystallinity
    assert fit.ok and not fit.quality_reasons
    assert rdoc["filled_share"] < 0.05
    assert abs(rdoc["filled"] - TRUE) < 3 * rdoc["measured_err"] + 0.005 * TRUE
    assert rdoc["unmeasured_deg"] == [[0.0, 4.0]]
    text = crystallinity_text(rdoc)
    assert text.startswith("Relative crystallinity (rDoC) = ") and "(counting statistics" in text


def test_one_value_says_how_much_of_it_the_fit_filled_when_that_is_more_than_a_trace() -> None:
    fit = fit_pole_figure(_ring("gaussian", 0.2, 35.0, 0.0), "gaussian", chi0_deg=0.0, chi_max=90.0)
    rdoc = fit.relative_crystallinity
    assert 0.005 <= rdoc["filled_share"] < 0.05
    text = crystallinity_text(rdoc)
    assert text.startswith("Relative crystallinity (rDoC) = ")
    assert f"the pole fit fills {100 * rdoc['filled_share']:.1f} % of it at |χ| 0–4°" in text


def test_a_sharp_face_on_ring_is_given_as_the_range_the_wedge_leaves_open() -> None:
    fit = fit_pole_figure(_ring("gaussian", 0.05, 6.0, 0.0, wedge=6.0), "gaussian", chi0_deg=0.0, chi_max=90.0)
    rdoc = fit.relative_crystallinity
    assert fit.ok and rdoc["filled_share"] >= 0.05
    assert rdoc["measured"] < TRUE
    assert rdoc["measured"] < rdoc["filled"]
    assert abs(rdoc["filled"] - TRUE) < 0.03 * TRUE
    text = crystallinity_text(rdoc)
    assert "from the measured χ — compare this value between frames of the same αi" in text
    assert "extrapolated into |χ| 0–6° where nothing is measured, makes it about 801, of which 89 % depends on the model" \
        in text


def test_without_a_determined_fit_only_the_measured_part_is_given_as_a_lower_bound() -> None:
    profile = _ring("gaussian", 0.3, 10.0, 0.0)
    fit = fit_pole_figure(profile, "gaussian", chi0_deg=0.0, chi_max=90.0)
    failed = type(fit)(False, fit.model, "the fit failed from every start", profile, chi_max=90.0)
    rdoc = failed.relative_crystallinity
    assert rdoc["filled"] is None and rdoc["measured"] == pytest.approx(fit.relative_crystallinity["measured"])
    text = crystallinity_text(rdoc)
    assert text.startswith("Relative crystallinity (rDoC) at least ") and "±" not in text
    assert text.split("at least ")[1].split(" ")[0] == f"{rdoc['measured']:.3g}"  # three digits: a bound, not a value


def test_the_record_of_a_pole_fit_keeps_the_crystallinity_for_the_report_and_the_csv() -> None:
    fit = fit_pole_figure(_ring("gaussian", 0.2, 15.0, 40.0), "gaussian", chi0_deg=None, chi_max=90.0)
    record = fit.record()["relative_crystallinity"]
    assert set(record) == {"measured", "measured_err", "filled", "filled_share", "unmeasured_deg", "chi_max"}
    assert record["filled"] == pytest.approx(fit.relative_crystallinity["filled"])


def test_rdoc_is_integrated_over_the_q_band_so_a_sharper_peak_in_a_narrower_band_is_not_more_crystalline() -> None:
    """The band mean of a peak of area A in a band of ±¾ FWHM is 0.92 A/(1.5 FWHM): twice as high for a peak half as
    wide. Times the band width, rDoC holds 0.92 A for both."""
    fit = fit_pole_figure(_ring("gaussian", 0.2, 15.0, 40.0), "gaussian", chi0_deg=None, chi_max=90.0)
    wide = PoleFigure(fit, (1.00, 1.02), 40.0, "given", False, None)
    sharp_fit = fit_pole_figure(_ring("gaussian", 0.2, 15.0, 40.0, scale=2.0), "gaussian", chi0_deg=None, chi_max=90.0)
    sharp = PoleFigure(sharp_fit, (1.005, 1.015), 40.0, "given", False, None)
    for result, width in ((wide, 0.02), (sharp, 0.01)):
        rdoc = result.record()["relative_crystallinity"]
        assert rdoc["q_band_inv_A"] == pytest.approx(width)
        assert rdoc["measured"] == pytest.approx(result.fit.relative_crystallinity["measured"] * width)
    assert sharp.relative_crystallinity["filled"] == pytest.approx(wide.relative_crystallinity["filled"], rel=0.01)


def test_an_rdoc_below_zero_or_within_three_errors_is_not_determined_and_says_why() -> None:
    """A ring that does not stand above the background has no relative crystallinity to compare: a negative value
    (background above the ring's band) or one within 3σ is "not determined", not "at least −2.9"."""
    from src.gimap.shared.orientation_notes import crystallinity_text

    negative = crystallinity_text({"measured": -2.94, "measured_err": 0.8, "filled": None, "unmeasured_deg": [[0, 1]]})
    assert negative.startswith("Relative crystallinity (rDoC) not determined: -2.94 ± 0.80 is not above 3 times")
    assert "lies above" in negative and "at least" not in negative  # (far below zero: the background beside it)
    small = crystallinity_text({"measured": 1.0, "measured_err": 0.5, "filled": 1.1, "filled_share": 0.1})
    assert small.startswith("Relative crystallinity (rDoC) not determined") and "no ring stands above" in small
    assert crystallinity_text({"measured": 5.0, "measured_err": 0.1, "filled": None,
                               "unmeasured_deg": [[0, 2]]}).startswith("Relative crystallinity (rDoC) at least 5")
    for error in (None, float("nan")):  # no uncertainty: no "3 times its error", and a positive value is given
        below = crystallinity_text({"measured": -2.94, "measured_err": error, "filled": None})
        assert below.startswith("Relative crystallinity (rDoC) not determined: -2.94 (below zero")
        assert "3 times" not in below and "nan" not in below
        assert "not determined" not in crystallinity_text({"measured": 5.0, "measured_err": error, "filled": None})

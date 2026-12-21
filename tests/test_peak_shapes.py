"""The shape of a fitted peak in the automatic peak search (``shared/radial_peaks``, Physics and Methods 7.4).

Small or strained crystallites give a peak Lorentzian tails. A Gaussian widened to take them in reports a FWHM larger
than the width at half maximum, and a size too small; such a peak is fitted again as a pseudo-Voigt. A peak a Gaussian
describes stays a Gaussian, and a peak no symmetric shape describes keeps the *shape misfit* flag. The curves are
invented: counts drawn from a known peak on a line.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.assistant.application.pipeline_rows import PSEUDO_VOIGT_MODEL, peak_fit
from src.gimap.shared.profiles import Profile
from src.gimap.shared.radial_peaks import POOR_FIT_CHI2, find_peaks, pseudo_voigt_area

Q = np.linspace(0.6, 1.4, 801)
CENTRE, FWHM = 1.0, 0.012


def _counted(shape, top=2e5, seed=3):
    expected = 300.0 - 50.0 * (Q - 1.0) + top * shape
    counts = np.random.default_rng(seed).poisson(expected).astype(float)
    return Profile.of(Q, counts, np.sqrt(np.maximum(counts, 1.0)))


def _lorentzian(centre=CENTRE, fwhm=FWHM):
    return 1.0 / (1.0 + 4.0 * ((Q - centre) / fwhm) ** 2)


def _gaussian(centre=CENTRE, fwhm=FWHM):
    return np.exp(-4.0 * math.log(2.0) * ((Q - centre) / fwhm) ** 2)


def _only(search):
    """The peak at the centre (a noise bump elsewhere on the line may pass the search too)."""
    near = [peak for peak in search.peaks if abs(peak.q - CENTRE) < 0.02]
    assert len(near) == 1, [peak.q for peak in search.peaks]
    return near[0]


def test_a_peak_with_lorentzian_tails_is_refitted_and_its_width_is_the_half_maximum_width():
    search = find_peaks(_counted(_lorentzian()))
    peak = _only(search)
    assert peak.eta == pytest.approx(1.0, abs=0.03) and peak.gaussian_chi2 > POOR_FIT_CHI2
    assert peak.fwhm == pytest.approx(FWHM, rel=0.01) and peak.q == pytest.approx(CENTRE, abs=2e-5)
    assert peak.reduced_chi2 < 2.0 and "poor_fit" not in peak.flags
    assert peak.area == pytest.approx(pseudo_voigt_area(peak.height, peak.fwhm, peak.eta))
    assert peak.area == pytest.approx(2e5 * FWHM * math.pi / 2, rel=0.02)  # a Lorentzian's area: h w π/2
    fit = peak_fit(search, peak)
    assert fit["model"] == PSEUDO_VOIGT_MODEL and fit["eta"] == pytest.approx(peak.eta)
    assert fit["gaussian_reduced_chi2"] == pytest.approx(peak.gaussian_chi2)


def test_a_gaussian_peak_stays_a_gaussian():
    peak = _only(find_peaks(_counted(_gaussian())))
    assert peak.eta is None and peak.gaussian_chi2 is None and peak.reduced_chi2 < 2.0
    assert peak.fwhm == pytest.approx(FWHM, rel=0.01)


def test_an_asymmetric_peak_keeps_the_shape_misfit_flag():
    """A peak steeper on one side than on the other (a Gaussian left flank, a Lorentzian right one): no symmetric
    shape describes it, whichever is kept."""
    shape = np.where(Q < CENTRE, _gaussian(fwhm=0.008), _lorentzian(fwhm=0.016))
    peak = _only(find_peaks(_counted(shape)))
    assert "poor_fit" in peak.flags and peak.reduced_chi2 > POOR_FIT_CHI2

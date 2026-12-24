"""Analyze ▸ Pole Figure and Run Automatic Analysis: the background under a sharp ring on a broad peak of I(q) (an
amorphous halo) is that peak's shape, fitted on the radial I(q) without the rings, times a free amplitude, plus a
straight line, and its error includes the trade between the ring's tails and the broad peak (Physics and Methods 7.7,
*A ring on a broad peak*). A straight or quadratic baseline passes far from the halo's curved flank, and the random
share of the ring's crystallites takes the difference. Curves and frames are synthetic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.analyze.domain.peak_fit import PSEUDO_VOIGT, shape
from src.gimap.features.analyze.domain.ring_background import (
    BACKGROUND_HALO,
    BACKGROUND_HALO_PV,
    local_background,
)
from src.gimap.shared.amorphous_halo import Halo, find_halos

HALO_Q, HALO_FWHM = 1.45, 0.55


def _gauss(q, centre, fwhm):
    return np.exp(-4.0 * math.log(2.0) * ((q - centre) / fwhm) ** 2)


def _ring(q, centre, fwhm, height, eta=0.35):
    return height * shape(q, centre, fwhm, eta, PSEUDO_VOIGT) / shape(np.array([centre]), centre, fwhm, eta,
                                                                     PSEUDO_VOIGT)[0]


def _noisy(values, counts, seed):
    sigma = np.sqrt(values / counts)
    return values + np.random.default_rng(seed).normal(0.0, 1.0, values.size) * sigma, sigma


def test_the_halo_is_fitted_without_the_rings_on_it_and_a_ring_seen_on_a_sector_only() -> None:
    q = np.arange(0.30, 2.60, 0.004)
    halo = 400.0 * _gauss(q, HALO_Q, HALO_FWHM) * (1.0 + 0.04 * (q - HALO_Q)) + 60.0 + 8.0 * q
    radial, sigma = _noisy(halo + _ring(q, 1.14, 0.05, 150.0) + _ring(q, 1.65, 0.11, 15.0), 200.0, 1)
    sector, sector_sigma = _noisy(halo + _ring(q, 1.14, 0.05, 60.0) + _ring(q, 1.65, 0.11, 200.0), 200.0, 2)
    halos = find_halos(q, radial, sigma, others=[(q, sector, sector_sigma)])
    assert len(halos) == 1
    assert halos[0].q == pytest.approx(HALO_Q, abs=0.015) and halos[0].fwhm == pytest.approx(HALO_FWHM, abs=0.03)
    assert 0 < halos[0].q_err < 0.01 and 0 < halos[0].fwhm_err < 0.02
    flat, flat_sigma = _noisy(100.0 + _ring(q, 1.14, 0.05, 150.0), 200.0, 3)
    assert find_halos(q, flat, flat_sigma) == ()


def _on_flank(seed: int, height: float = 60.0):
    """A ring at 1.65 Å⁻¹ (FWHM 0.11, η 0.35) on the falling flank of a halo whose shape in the ring's curve is the
    halo's Gaussian times a slowly varying factor; the window and the true mean background over it."""
    q = np.arange(1.462, 1.838, 0.0016)
    low, high = 1.556, 1.744
    background = 500.0 * _gauss(q, HALO_Q, HALO_FWHM) * (1.0 + 0.05 * (q - HALO_Q)) + 40.0
    values, sigma = _noisy(background + _ring(q, 1.65, 0.11, height), 400.0, seed)
    truth = float(np.mean(background[(q >= low) & (q <= high)]))
    return q, values, sigma, low, high, truth


def test_a_ring_on_the_flank_of_a_halo_has_the_halo_under_it() -> None:
    halo = Halo(HALO_Q, HALO_FWHM, 0.002, 0.004)
    for seed in (4, 5, 6):
        q, values, sigma, low, high, truth = _on_flank(seed)
        found = local_background(q, values, sigma, low, high, halos=(halo,))
        assert found.halo is halo and found.source in (BACKGROUND_HALO, BACKGROUND_HALO_PV)
        assert abs(found.value - truth) < max(2.0 * found.sigma, 1e-9) and abs(found.value - truth) < 0.05 * 60.0
        assert found.centre == pytest.approx(1.65, abs=0.005) and found.fwhm == pytest.approx(0.11, abs=0.015)
        plain = local_background(q, values, sigma, low, high)
        assert plain.halo is None and abs(plain.value - truth) > 3.0 * abs(found.value - truth)


def test_rings_far_from_the_halo_and_the_halo_itself_keep_their_baseline() -> None:
    halo = Halo(HALO_Q, HALO_FWHM, 0.002, 0.004)
    q = np.arange(0.25, 2.60, 0.002)
    values, sigma = _noisy(30.0 + 300.0 * np.exp(-q / 0.25) + 400.0 * _gauss(q, HALO_Q, HALO_FWHM)
                           + _ring(q, 0.40, 0.03, 80.0), 400.0, 7)
    far = local_background(q, values, sigma, 0.37, 0.43, halos=(halo,))
    assert far.halo is None and far == local_background(q, values, sigma, 0.37, 0.43)
    wide = local_background(q, values, sigma, 1.20, 1.70, halos=(halo,))  # (the window of the halo itself)
    assert wide.halo is None


def test_the_reduction_finds_the_halo_and_records_it_with_the_ring_background() -> None:
    from src.gimap.features.analyze.domain import GiwaxsSettings
    from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps, reduce_giwaxs
    from src.gimap.shared.geometry import DetectorGeometry
    from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH

    geometry = DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1], WAVELENGTH, 0.2)
    maps = giwaxs_maps(SHAPE, geometry)
    q, chi = maps.q.astype(float), np.abs(maps.chi_deg.astype(float))
    ring = _ring(q, 1.20, 0.06, 1.0) * np.exp(-((chi - 60.0) ** 2) / (2 * 15.0 ** 2))
    image = np.random.default_rng(8).poisson(20.0 + 300.0 * _gauss(q, 1.0, 0.45) + 400.0 * ring).astype(np.float32)
    reduction = reduce_giwaxs(image, np.ones(image.shape, dtype=bool), geometry,
                              GiwaxsSettings(chi_q_window=(1.15, 1.25)))
    assert len(reduction.halos) == 1 and reduction.halos[0].q == pytest.approx(1.0, abs=0.03)
    region = reduction.curve("azimuthal").region
    assert region["background_source"] in (BACKGROUND_HALO, BACKGROUND_HALO_PV)
    assert region["background_halo"]["q"] == pytest.approx(reduction.halos[0].q)
    assert region["background_sigma"] > 0


def test_the_error_keeps_the_trade_between_the_tails_and_the_halo_when_the_ring_is_half_lorentzian() -> None:
    """η moved both ways from its fitted value: a ring whose η is near 0.5 still has the trade in its error."""
    q = np.arange(1.462, 1.838, 0.0016)
    background = 500.0 * _gauss(q, HALO_Q, HALO_FWHM) + 40.0
    values, sigma = _noisy(background + _ring(q, 1.65, 0.11, 60.0, eta=0.5), 400.0, 9)
    halo = Halo(HALO_Q, HALO_FWHM, 0.0, 0.0)  # (no error of the halo: only the fit and the trade remain)
    found = local_background(q, values, sigma, 1.556, 1.744, halos=(halo,))
    assert found.halo is halo and 0.3 < found.eta < 0.7
    from src.gimap.features.analyze.domain.ring_background import _halo_fit

    alone = _halo_fit(q, values, sigma, 1.556, 1.744, HALO_Q, HALO_FWHM)
    assert found.sigma > 1.2 * alone.error


def test_a_trough_a_narrow_window_and_bad_points_fall_back_or_are_skipped() -> None:
    halo = Halo(HALO_Q, HALO_FWHM, 0.002, 0.004)
    q = np.arange(1.462, 1.838, 0.0016)
    trough = 300.0 - 200.0 * _gauss(q, HALO_Q, HALO_FWHM)  # (a dip of I(q), not a broad peak)
    values, sigma = _noisy(trough + _ring(q, 1.65, 0.11, 40.0), 400.0, 10)
    assert local_background(q, values, sigma, 1.556, 1.744, halos=(halo,)).halo is None
    values, sigma = _noisy(500.0 * _gauss(q, HALO_Q, HALO_FWHM) + 40.0 + _ring(q, 1.65, 0.004, 60.0), 400.0, 11)
    narrow = local_background(q, values, sigma, 1.6436, 1.6564, halos=(halo,))  # (8 steps wide)
    assert math.isfinite(narrow.value)
    x = np.arange(0.30, 2.60, 0.004)
    y, s = _noisy(400.0 * _gauss(x, HALO_Q, HALO_FWHM) + 60.0 + _ring(x, 1.14, 0.05, 150.0), 200.0, 12)
    x, s = x.copy(), s.copy()
    x[5], s[40] = math.nan, math.inf
    halos = find_halos(x, y, s, others=[(np.array([math.nan, 1.14]), y[:2], s[:2])])
    assert len(halos) == 1 and halos[0].q == pytest.approx(HALO_Q, abs=0.015)

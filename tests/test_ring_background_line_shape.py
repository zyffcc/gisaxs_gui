"""The background under a ring in I(q): a pseudo-Voigt where the ring has Lorentzian tails, a Gaussian where it has
none, and an I(q) whose χ sectors keep one weight at every q, so that a textured ring keeps its line shape."""

import numpy as np

from src.gimap.features.analyze.domain.curve_errors import pixel_errors
from src.gimap.features.analyze.domain.peak_fit import GAUSSIAN, fit_peak
from src.gimap.features.analyze.domain.ring_background import (BACKGROUND_PEAK, BACKGROUND_PEAK_PV, balanced_radial,
                                                               local_background)

LEVEL, CENTRE, FWHM = 20.0, 0.40, 0.012


def _pseudo_voigt(q, eta):
    gauss = np.exp(-4 * np.log(2) * ((q - CENTRE) / FWHM) ** 2)
    lorentz = 1.0 / (1.0 + 4 * ((q - CENTRE) / FWHM) ** 2)
    return eta * lorentz + (1 - eta) * gauss


def _pixels(eta, seed=7, textured=True):
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.33, 0.47, 600_000)
    chi = rng.uniform(-90.0, 90.0, q.size)
    texture = 0.15 + 0.85 * np.exp(-0.5 * (chi / 8.0) ** 2) if textured else np.ones_like(q)
    counts = rng.poisson(LEVEL + 400.0 * texture * _pseudo_voigt(q, eta)).astype(float)
    return q, chi, counts


def _background(q, chi, counts):
    low, high = CENTRE - 0.75 * FWHM, CENTRE + 0.75 * FWHM
    half = 0.5 * (high - low)
    x, y, sigma = balanced_radial(q, chi, counts, pixel_errors(True), low - 2 * half, high + 2 * half, 60)
    return local_background(x, y, sigma, low, high), (x, y, sigma), (low, high)


def test_a_ring_with_lorentzian_tails_keeps_its_baseline_at_the_background() -> None:
    found, (x, y, sigma), (low, high) = _background(*_pixels(eta=0.5))
    assert found.source == BACKGROUND_PEAK_PV and 0.3 < found.eta < 0.7
    assert abs(found.value - LEVEL) < 3 * found.sigma and abs(found.value - LEVEL) < 0.02 * LEVEL
    # A Gaussian line leaves the tails to its baseline, which then rises under the ring.
    centre, half = 0.5 * (low + high), 0.5 * (high - low)
    gaussian = fit_peak(x, y, sigma, (centre - 3 * half, centre + 3 * half), profile=GAUSSIAN)
    assert gaussian.background_center - LEVEL > 5 * gaussian.background_center_err


def test_a_gaussian_ring_keeps_the_gaussian_line_and_its_smaller_error() -> None:
    found, *_ = _background(*_pixels(eta=0.0))
    assert found.source == BACKGROUND_PEAK and found.eta == 0.0
    assert abs(found.value - LEVEL) < 3 * found.sigma


def test_a_textured_ring_on_the_pixel_grid_keeps_its_line_shape_in_i_of_q() -> None:
    # Pixels on a grid: a ring a few pixels wide meets it differently at each radius, and so does each χ.
    size, pitch = 960, 0.001  # (q per pixel; the ring is 12 pixels wide)
    row, column = np.mgrid[:size, :size]
    x, y = (column + 0.5 - 0.5 * size) * pitch, (0.5 * size - row - 0.5) * pitch
    q, chi = np.hypot(x, y), np.degrees(np.arctan2(x, y))
    keep = (q > 0.33) & (q < 0.47) & (np.abs(chi) <= 90)
    q, chi = q[keep], chi[keep]
    rng = np.random.default_rng(11)
    texture = 0.15 + 0.85 * np.exp(-0.5 * (chi / 3.0) ** 2)
    counts = rng.poisson(LEVEL + 400.0 * texture * _pseudo_voigt(q, 0.3)).astype(float)
    found, (xs, ys, sigma), _ = _background(q, chi, counts)
    assert abs(found.value - LEVEL) < 0.03 * LEVEL
    fit = fit_peak(xs, ys, sigma, (xs[0], xs[-1]))
    assert fit.ok and fit.chi2_red < 3.0

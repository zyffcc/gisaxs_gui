"""The pixels of each 1° χ bin sample a narrow ring unevenly across its q window; the net intensity of each bin is
divided by that sampling (Physics and Methods 7.7, radial sampling), so an isotropic ring gives a flat I(χ)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.analyze.domain.binning import BinnedMean
from src.gimap.features.analyze.domain.ring_sampling import MOST, radial_sampling, resampled


def _pixels():
    """An invented flat detector of 172 µm pixels 200 mm from the sample at 12 keV, the beam near its bottom edge."""
    rows, cols = np.indices((260, 420))
    dx = (cols + 0.5 - 210.0) * 172e-6
    dy = (250.0 - (rows + 0.5)) * 172e-6
    two_theta = np.arctan2(np.hypot(dx, dy), 0.2)
    q = 4 * math.pi / 1.0332 * np.sin(two_theta / 2)
    chi = np.degrees(np.arctan2(dx, dy))
    return q.ravel(), chi.ravel()


def test_an_isotropic_narrow_ring_is_flat_in_chi_once_each_bin_is_divided_by_its_sampling() -> None:
    q, chi = _pixels()
    centre, fwhm, background = 1.0, 0.019, 2.5
    low, high = centre - 0.75 * fwhm, centre + 0.75 * fwhm
    signal = background + 100.0 * np.exp(-4 * math.log(2) * ((q - centre) / fwhm) ** 2)
    ring = (q >= low) & (q <= high) & (np.abs(chi) <= 60)
    acc = BinnedMean.linear(-90.0, 90.0, 180)
    acc.add(chi[ring], signal[ring])
    azimuth, means, sigma, pixels = acc.result(counts=None)
    net = means - background
    assert np.ptp(net) / np.mean(net) > 0.06  # (the raw bin means scatter by several per cent)
    factor = radial_sampling(q[ring], chi[ring], centre, fwhm, low, high, azimuth)
    corrected, _ = resampled(means, sigma, background, factor)
    flat = corrected - background
    good = np.isfinite(flat)
    assert good.sum() >= 100 and np.ptp(flat[good]) / np.mean(flat[good]) < 0.02


def test_no_gaussian_no_correction_and_a_bin_on_the_tails_is_unmeasured() -> None:
    assert radial_sampling([1.0], [0.5], math.nan, 0.02, 0.98, 1.02, [0.5]) is None
    means, sigma = resampled([3.0], [0.1], 1.0, None)
    assert list(means) == [3.0] and list(sigma) == [0.1]
    # (a bin's pixels at the edge of a window ±2 FWHM wide, where the ring is 1/65536 of its top: more than MOST)
    factor = radial_sampling([1.04, 1.04, 1.04], [0.5, 0.5, 0.5], 1.0, 0.02, 0.96, 1.04, [0.5])
    assert MOST == 4.0 and math.isnan(factor[0])
    # a bin of pixels at the ring's top is corrected down; a pixel outside the window is not counted
    top = radial_sampling([1.0, 1.0, 1.0, 1.05], [0.5, 0.5, 0.5, 0.5], 1.0, 0.02, 0.98, 1.02, [0.5])[0]
    assert top == pytest.approx(0.521, abs=0.001)  # (the mean of the ring over the window ±1 FWHM)

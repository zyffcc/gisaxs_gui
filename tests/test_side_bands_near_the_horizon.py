"""Next to the sample horizon a low-q ring has a few pixels per side-band slice in 5° of χ, and the background there
can change within 5° (the Yoneda band): the sectors stay 5° wide while each side band holds enough pixels."""

import numpy as np

from src.gimap.features.analyze.domain.curve_errors import PixelErrors
from src.gimap.features.analyze.domain.ring_side_bands import chi_background

Q0, FWHM = 1.0, 0.02
HALF = 0.75 * FWHM


def _band(chi):
    return 100.0 + 80.0 * (np.abs(chi) >= 80.0)  # (a band brighter by 80 % within 10° of the horizon)


def test_a_background_step_next_to_the_horizon_is_measured_in_5_degree_sectors():
    rng = np.random.default_rng(5)
    size = 20_000  # (about 11 pixels per slice of a side band in 5° of χ)
    q = rng.uniform(Q0 - 6 * HALF, Q0 + 6 * HALF, size)
    chi = rng.uniform(-90.0, 90.0, size)
    line = np.exp(-0.5 * ((q - Q0) / (FWHM / 2.3548)) ** 2)
    signal = rng.poisson(_band(chi) + 60.0 * line * np.exp(-0.5 * (chi / 15.0) ** 2)).astype(float)
    inside = (q > Q0 - HALF) & (q < Q0 + HALF)
    found = chi_background(q, chi, signal, PixelErrors(), Q0 - HALF, Q0 + HALF, background=float(np.mean(
        _band(chi[inside]))), centre=Q0, fwhm=FWHM, ring_chi=chi[inside])
    assert found.active
    widths = {tuple(sector): sector[1] - sector[0] for sector in found.sectors}
    assert widths.get((80.0, 85.0)) == 5.0 and widths.get((85.0, 90.0)) == 5.0
    centres, values, sigma = np.asarray(found.centres), np.asarray(found.values), np.asarray(found.sigma)
    near = np.abs(centres) > 80.0
    assert near.sum() >= 2
    assert np.all(np.abs(values[near] - 180.0) < 3 * sigma[near] + 5.0)
    assert np.all(np.abs(values[np.abs(centres) < 70.0] - 100.0) < 3 * sigma[np.abs(centres) < 70.0] + 5.0)

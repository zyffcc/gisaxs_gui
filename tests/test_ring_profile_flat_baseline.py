"""Analyze ▸ Pole Figure and Run Automatic Analysis: a χ bin whose pixels cover only part of the ring's q window (beside
a module gap, the missing wedge or the exit-angle cut) holds the baseline's mean over those q, not b; each pixel of
the window gives up B(q) − b before it is binned (Physics and Methods 7.7). On a steep background an isotropic ring
then stays flat in χ beside a gap. Frames are synthetic."""

from __future__ import annotations

import math

import numpy as np

from src.gimap.features.analyze.domain import GiwaxsSettings
from src.gimap.features.analyze.domain.corrections import Corrections
from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps, reduce_giwaxs
from src.gimap.features.analyze.domain.ring_background import Baseline, local_background
from src.gimap.shared.geometry import DetectorGeometry
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH


def _gauss(q, centre, fwhm):
    return np.exp(-4.0 * math.log(2.0) * ((q - centre) / fwhm) ** 2)


def test_the_baseline_of_the_fit_is_kept_and_its_window_mean_is_b() -> None:
    q = np.arange(0.9, 1.5, 0.002)
    values = 30.0 + 900.0 * _gauss(q, 1.0, 0.45) + 200.0 * _gauss(q, 1.2, 0.06)
    found = local_background(q, values, np.sqrt(values), 1.15, 1.25)
    assert isinstance(found.baseline, Baseline)
    inside = (q >= 1.15) & (q <= 1.25)
    assert abs(float(np.mean(found.baseline(q[inside]))) - found.value) < 0.01 * found.value


def _isotropic_ring_beside_a_gap(seed: int):
    geometry = DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1], WAVELENGTH, 0.2)
    maps = giwaxs_maps(SHAPE, geometry)
    q = maps.q.astype(float)
    expected = 30.0 + 900.0 * _gauss(q, 1.0, 0.45) + 150.0 * _gauss(q, 1.2, 0.06)
    image = np.random.default_rng(seed).poisson(expected).astype(np.float32)
    mask = np.ones(image.shape, dtype=bool)
    rows, cols = np.indices(image.shape)
    # (a module gap a few pixels wide, tilted against the ring so that it cuts the window's q range unevenly)
    mask[np.abs((rows - 0.35 * cols) - 60.0) < 4.0] = False
    # (no polarisation in the frame, none divided out: the flat background stays flat around the ring)
    reduction = reduce_giwaxs(image, mask, geometry, GiwaxsSettings(chi_q_window=(1.15, 1.25)),
                              corrections=Corrections(orientation_polarization=False))
    return reduction.curve("azimuthal")


def test_an_isotropic_ring_on_a_steep_background_stays_flat_beside_a_gap() -> None:
    for seed in (1, 2):
        curve = _isotropic_ring_beside_a_gap(seed)
        b = curve.region["background"]
        keep = np.isfinite(curve.intensity) & np.isfinite(curve.sigma) & (curve.sigma > 0) & (curve.pixels >= 20)
        net, sigma = curve.intensity[keep] - b, curve.sigma[keep]
        level = float(np.sum(net / sigma**2) / np.sum(1.0 / sigma**2))
        chi2_red = float(np.mean(((net - level) / sigma) ** 2))
        assert keep.sum() > 30 and chi2_red < 2.0

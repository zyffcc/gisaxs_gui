"""A detector gap tangent to the rings along the surface normal masks the bright part of a textured ring over part of
q ± FWHM: a few % of the ring masked then makes a step in I(q), and the peak there is a *peak edge* (Physics and
Methods 7.3, points to check). An isotropic ring under the same gap, or a textured ring without it, is not.
Frames are synthetic."""

from __future__ import annotations

import math

import numpy as np

from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps
from src.gimap.features.analyze.domain.peak_pixels import edge_distortion, peak_pixels
from src.gimap.shared.geometry import DetectorGeometry

SHAPE = (620, 600)
GEOMETRY = DetectorGeometry(pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=0.220, beam_center_x_px=300.5,
                            beam_center_y_px=600.5, wavelength_angstrom=1.0332).with_incidence(0.15)
CENTRE, FWHM = 1.0, 0.06


def _frame(textured: bool, seed: int):
    maps = giwaxs_maps(SHAPE, GEOMETRY)
    q, chi = maps.q.astype(np.float64), maps.chi_deg
    radial = np.exp(-4.0 * math.log(2.0) * ((q - CENTRE) / FWHM) ** 2)
    along = np.exp(-0.5 * (chi / 12.0) ** 2) if textured else np.full_like(chi, 0.3)  # bright along the normal
    clean = 50.0 + 2000.0 * radial * along
    image = np.random.default_rng(seed).poisson(clean).astype(np.float64)
    return maps, q, image


def _tangent_gap(maps, q):
    """A band of rows above the beam, tangent to the ring just above its centre along the normal (χ ≈ 0)."""
    column = q[:, 300]  # (the column of the direct beam: χ near 0 above the horizon)
    top = int(np.argmin(np.where(maps.above_horizon[:, 300], np.abs(column - (CENTRE + 0.25 * FWHM)), np.inf)))
    valid = np.ones(SHAPE, bool)
    valid[top - 12:top + 1, :] = False
    return valid


def test_a_gap_tangent_to_a_textured_ring_is_a_peak_edge() -> None:
    maps, q, image = _frame(textured=True, seed=1)
    valid = _tangent_gap(maps, q)
    plain = peak_pixels(q, maps.chi_deg, maps.above_horizon, valid, CENTRE, FWHM)
    assert not plain.gap_edge  # (the share of valid pixels alone changes by much less than 20 %)
    checked = peak_pixels(q, maps.chi_deg, maps.above_horizon, valid, CENTRE, FWHM, image=image)
    assert checked.gap_edge
    edges = np.linspace(CENTRE - FWHM, CENTRE + FWHM, 7)
    spread, sigma = edge_distortion(image, q, maps.chi_deg, maps.above_horizon, valid, edges)
    assert spread > 0.05 and spread > 3 * sigma


def test_the_same_gap_on_an_isotropic_ring_or_a_textured_ring_without_it_is_not() -> None:
    maps, q, isotropic = _frame(textured=False, seed=2)
    valid = _tangent_gap(maps, q)
    assert not peak_pixels(q, maps.chi_deg, maps.above_horizon, valid, CENTRE, FWHM, image=isotropic).gap_edge
    _maps, _q, textured = _frame(textured=True, seed=3)
    whole = np.ones(SHAPE, bool)
    assert not peak_pixels(q, maps.chi_deg, maps.above_horizon, whole, CENTRE, FWHM, image=textured).gap_edge

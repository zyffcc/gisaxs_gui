"""At grazing incidence the scattering itself can fall to the level of the sample's shadow: far out along q_y, and
in a strip just above the horizon, where the transmission to the exit angle goes to zero. Such dark runs along the
rows are no stop (GISAXS stops are discs and rods across the rows): only the stop at the specular beam is traced,
not the dim half of the detector beside it."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

from src.gimap.features.analyze.domain.beam_stop import beam_stop, seeds_and_region, suggested_threshold
from tests.test_beam_stop import SHAPE, _geometry, _grid, _painted


def test_a_dim_far_field_and_the_dark_strip_above_the_horizon_are_not_taken_for_a_stop() -> None:
    geometry = _geometry(incidence=0.5, centre=(250.0, 350.0), distance=2.0)
    horizon, specular = geometry.horizon_row(250.0), geometry.specular_row()
    x, y = _grid()
    above = y < horizon
    transmission = np.clip((horizon - y) / 30.0, 0.0, 1.0)  # zero at the horizon, as |t(α_f)|² is
    scattering = 2000.0 * (1 + ((x - 250.0) / 60.0) ** 2) ** -1.5 * transmission / (1 + ((horizon - y) / 120.0) ** 2)
    expected = np.where(above, scattering, 0.0) + 1.5  # a background of 1.5 counts everywhere, the shadow too
    stop = np.hypot(x - 250.0, y - specular) <= 9.0
    expected = np.where(stop | ((np.abs(x - 250.0) < 14.0) & (y > 334.0)), 0.3, expected)  # and the beam's stop
    data = np.random.default_rng(34).poisson(expected).astype(float)
    valid = np.ones(SHAPE, bool)
    seeds, region = seeds_and_region(geometry, True, SHAPE)
    threshold = suggested_threshold(data, valid, seeds, allowed=region)
    assert threshold is not None
    painted = _painted(beam_stop(data, valid, seeds, threshold, allowed=region))
    assert painted[stop].all()
    assert not painted[~binary_dilation(stop, iterations=6)].any()


def test_a_stop_held_by_an_arm_from_the_side_keeps_its_arm() -> None:
    """A bar a few pixels thick across the rows, with scattering above and below it, is the arm of a stop held from
    the side: kept, though its dark run along the rows is longer than a stop is wide."""
    geometry = _geometry(incidence=0.5, centre=(250.0, 350.0), distance=2.0)
    horizon, specular = geometry.horizon_row(250.0), geometry.specular_row()
    x, y = _grid()
    above = y < horizon
    scattering = 400.0 * (1 + ((x - 250.0) / 300.0) ** 2) ** -1.5 / (1 + ((horizon - y) / 200.0) ** 2)
    expected = np.where(above, scattering, 0.0) + 1.5
    stop = np.hypot(x - 250.0, y - specular) <= 9.0
    arm = (np.abs(y - specular) <= 3.0) & (x < 250.0)  # from the left edge of the detector to the stop
    expected = np.where(stop | arm, 0.3, expected)
    data = np.random.default_rng(35).poisson(expected).astype(float)
    valid = np.ones(SHAPE, bool)
    seeds, region = seeds_and_region(geometry, True, SHAPE)
    threshold = suggested_threshold(data, valid, seeds, allowed=region)
    assert threshold is not None
    painted = _painted(beam_stop(data, valid, seeds, threshold, allowed=region))
    assert painted[stop].all()
    assert painted[arm & (x > 20.0)].mean() > 0.95  # the arm too (its last pixels at the edge: the frame's border)
    assert not painted[~binary_dilation(stop | arm, iterations=6)].any()

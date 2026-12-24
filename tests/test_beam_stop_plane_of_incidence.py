"""At grazing incidence a beam stop holds the direct or the specular beam, both in the plane of incidence. Just above
the horizon the transmission to the exit angle goes to zero and the diffuse scattering with it, while the specular
rod and the Bragg rods of a film's lateral order stay lit: the dim strip between two rods is short along the rows,
no wide run, and touches the seed at the horizon. It does not reach the plane of incidence and is no stop."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

import src.gimap.features.analyze.domain.beam_stop as beam_stop_module
from src.gimap.features.analyze.domain.beam_stop import beam_stop, seeds_and_region, suggested_threshold
from tests.test_beam_stop import SHAPE, _geometry, _grid, _painted


def _rods_frame(plane=250.0, radius=9.0):
    """``plane``: the column of the true plane of incidence (the geometry's beam centre stays at 250)."""
    geometry = _geometry(incidence=0.5, centre=(250.0, 350.0), distance=2.0)
    horizon, specular = geometry.horizon_row(250.0), geometry.specular_row()
    x, y = _grid()
    above = y < horizon
    height = np.clip(horizon - y, 0.0, None)
    transmission = np.clip(height / 30.0, 0.0, 1.0) ** 3  # falls to zero at the horizon, as |t(α_f)|² does
    diffuse = 3000.0 * (1 + ((x - plane) / 80.0) ** 2) ** -1.5 * transmission / (1 + (height / 150.0) ** 2)
    rods = sum(amplitude * np.exp(-0.5 * ((x - centre) / 1.5) ** 2)
               for centre, amplitude in ((plane, 8000.0), (plane - 40.0, 3000.0), (plane + 40.0, 3000.0)))
    expected = np.where(above, diffuse + rods * (0.2 + transmission), 0.0) + 1.5
    stop = np.hypot(x - plane, y - specular) <= radius
    expected = np.where(stop | ((np.abs(x - plane) < 14.0) & (y > 334.0)), 0.3, expected)
    data = np.random.default_rng(36).poisson(expected).astype(float)
    strip = above & (height < 8.0) & (np.abs(x - plane) > 6.0) & (np.abs(x - plane) < 34.0)
    return geometry, data, stop, strip


def _found(geometry, data):
    valid = np.ones(SHAPE, bool)
    seeds, region = seeds_and_region(geometry, True, SHAPE)
    threshold = suggested_threshold(data, valid, seeds, allowed=region)
    assert threshold is not None
    return _painted(beam_stop(data, valid, seeds, threshold, allowed=region))


def test_the_dim_strip_between_rods_above_the_horizon_is_not_taken_for_a_stop(monkeypatch) -> None:
    geometry, data, stop, strip = _rods_frame()
    painted = _found(geometry, data)
    assert painted[stop].all()
    assert not painted[~binary_dilation(stop, iterations=6)].any()
    monkeypatch.setattr(beam_stop_module, "_in_plane", lambda _labels, touching, _columns: touching)  # without it,
    # the strip is traced instead (the larger dark area)
    assert _found(geometry, data)[strip].mean() > 0.5


def test_a_small_stop_off_the_beam_centre_column_is_still_traced() -> None:
    """A beam centre 2 px off the plane of incidence (a header value, a roll): a stop 2 × 6 px across still covers
    the column, the strip beside the rod does not."""
    geometry, data, stop, strip = _rods_frame(plane=252.0, radius=6.0)
    painted = _found(geometry, data)
    assert painted[stop].all() and not painted[strip].any()

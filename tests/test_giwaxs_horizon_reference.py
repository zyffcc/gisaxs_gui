"""Cross-check a flat detector crossing the sample horizon against an independent polar grid."""

import numpy as np
import pytest

from src.gimap.features.analyze.domain import GiwaxsSettings, reduce_giwaxs
from src.gimap.features.analyze.domain.intensity import intensity_factor
from src.gimap.shared.geometry import DetectorGeometry


@pytest.mark.parametrize("solid_angle", [False, True])
def test_sectors_and_map_exclude_shadow_and_gaps(solid_angle):
    # One detector distance = 400 pixels. No refraction, tilt or sample roll.
    geometry = DetectorGeometry(1e-4, 1e-4, .04, 280.12, 242.65, 1., .22)
    row, col = np.indices((400, 560))
    x, y = (col + .5 - 280.12) / 400, (242.65 - row - .5) / 400
    incidence = np.deg2rad(.22)
    radius = np.hypot(x, y)
    ray_length = np.hypot(radius, 1.)
    q = 4 * np.pi * np.sin(.5 * np.arctan(radius))
    qz = 2 * np.pi * ((y * np.cos(incidence) - np.sin(incidence)) / ray_length + np.sin(incidence))
    parallel = np.copysign(np.sqrt(np.maximum(q**2 - qz**2, 0)), x)
    chi = np.abs(np.rad2deg(np.arctan2(parallel, qz)))
    vertical = y / radius
    counts = 12 + 500 * np.exp(-.5 * ((q - 1.6) / .035)**2) * (.1 + vertical**4)
    counts += 280 * np.exp(-.5 * ((q - 2.7) / .04)**2) * (1 - .9 * vertical**2)
    # A much brighter arc in the shadow must never appear in the curves or the map.
    counts += np.where(y < -.03, 2400 * np.exp(-.5 * ((q - 2.12) / .04)**2), 0)
    counts = np.rint(counts)
    counts[:, 227:232] = -2
    counts[150:153, :] = -2
    valid = counts >= 0
    use = valid & (y >= np.tan(incidence))
    factor = intensity_factor(counts.shape, geometry, solid_angle=solid_angle).astype(float)
    result = reduce_giwaxs(counts / factor, valid, geometry, GiwaxsSettings(bins=140), counts=1 / factor)
    scale = ray_length**3 if solid_angle else np.ones_like(x)
    corrected = counts * scale

    # Compare in increasing q, using only the reported occupancy to group adjacent sparse bins.
    # Grid coordinates have float32 precision. Independent means and variances use float64.
    q_grid = q.astype(np.float32).astype(float)
    edges = np.linspace(q_grid[use].min(), q_grid[use].max(), 141)
    mid = (edges[:-1] + edges[1:]) / 2
    bin_centres = mid[np.clip(np.searchsorted(edges, q_grid, side="right") - 1, 0, len(mid) - 1)]
    for name, mask in (("radial", use), ("in_plane", use & (chi >= 80)), ("out_of_plane", use & (chi <= 10))):
        curve = result.curve(name)
        n = curve.pixels.astype(int)
        assert n.sum() == np.count_nonzero(mask)
        order = np.argsort(q[mask])
        starts = np.r_[0, n.cumsum()[:-1]]

        def mean(values):
            return np.add.reduceat(values[mask][order], starts) / n

        np.testing.assert_allclose(curve.x, mean(bin_centres), rtol=1e-8)
        np.testing.assert_allclose(curve.intensity, mean(corrected), rtol=1e-6)
        np.testing.assert_allclose(curve.sigma, np.sqrt(mean(counts * scale**2) / n), rtol=1e-6)

    grid = result.reciprocal_space_map.image
    z, p = (axis[use].astype(np.float32).astype(float) for axis in (qz, parallel))
    limits = [(axis.min(), axis.max() + 1e-12) for axis in (z, p)]
    hits = np.histogram2d(z, p, bins=grid.shape, range=limits)[0]
    totals = np.histogram2d(z, p, bins=grid.shape, range=limits, weights=corrected[use])[0]
    reference = totals / np.where(hits > 0, hits, np.nan)
    np.testing.assert_allclose(grid, reference[::-1], equal_nan=True, rtol=1e-6)

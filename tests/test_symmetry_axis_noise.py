"""The mirror axis of a horizontal GISAXS band on noisy counts (Physics and Methods 8.2): a beam near one edge of the
frame, whose far side runs into a long low tail, and the noise of interpolated columns, which must not pull the axis
towards quarter-pixel positions. Synthetic Poisson bands of spheres with a correlation peak, the axis known."""

from __future__ import annotations

import numpy as np

from src.gimap.features.analyze.domain.symmetry import symmetric_center_x
from src.gimap.features.analyze.domain.symmetry_coarse import coarse_center

Q_PER_PIXEL = 3.84e-4  # Å⁻¹: a Pilatus pixel 2.5 m from the sample at 11 keV


def _band(axis: float, seed: int, *, radius: float, peak_q: float = 0.0524, scale: float = 1500.0,
          columns: int = 981, rows: int = 5) -> np.ndarray:
    """Counts of a band symmetric about the canonical column ``axis``: spheres of ``radius`` (Å) with a side maximum
    at ``peak_q`` (Å⁻¹) and a dip at q = 0 between the maxima, on 1.5 counts of background, Poisson noise."""
    q = np.abs(np.arange(columns) + 0.5 - axis) * Q_PER_PIXEL
    x = q * radius
    form = np.ones_like(x)
    far = x > 1e-3
    form[far] = (3 * (np.sin(x[far]) - x[far] * np.cos(x[far])) / x[far] ** 3) ** 2
    order = (1 + 1.6 * np.exp(-0.5 * ((q - peak_q) / (0.22 * peak_q)) ** 2)
             - 0.6 * np.exp(-0.5 * (q / (0.5 * peak_q)) ** 2))
    expected = scale * form * order + 1.5
    return np.random.default_rng(seed).poisson(np.broadcast_to(expected, (rows, columns))).astype(float)


def test_a_long_low_tail_on_the_far_side_of_the_beam_does_not_hide_the_axis() -> None:
    """The beam at a third of the width: the far side's tail of a few counts lies further below the median than the
    side maxima rise above it, but it stands out only by its noise; the axis is found at the beam."""
    for seed in range(3):
        image = _band(300.0, seed, radius=30.0)
        image[:, 487:494] = np.nan  # a gap between detector modules on the far side
        valid = np.isfinite(image)

        assert abs(coarse_center(image.mean(axis=0)) - 299.5) <= 0.5  # (index: the centre of column 299)
        found = symmetric_center_x(np.nan_to_num(image), valid, (0, image.shape[0]), 302.0)
        assert abs(found.x_px - 300.0) < 0.3


def test_noise_does_not_pull_the_axis_towards_quarter_pixels() -> None:
    """Axes on a pixel edge and on a pixel centre, searched from 1.3 px away: about half of them are found within
    0.06 px; the smaller noise of interpolated columns used to pull each by about 0.2 px to a quarter-pixel position."""
    errors = []
    for seed in range(20):
        axis = 450.0 + 0.5 * (seed % 2)
        image = _band(axis, 100 + seed, radius=42.0, scale=3000.0)
        found = symmetric_center_x(image, np.ones_like(image, bool), (0, image.shape[0]), axis + 1.3)
        errors.append(found.x_px - axis)

    assert np.median(np.abs(errors)) < 0.1

"""One synthetic detector, three coordinate interfaces and an independent vector calculation."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.gimap.features.calibration.presentation.pixel_coordinates import fitted_center, shown_center
from src.gimap.features.xrr.presentation.pixel_coordinates import extraction_coordinate, shown_coordinate
from src.gimap.shared.geometry import DetectorGeometry, grazing_q_map, transmission_map


@pytest.mark.parametrize("orientation", [1, 2, 3, 4])
def test_fractional_center_and_signed_q_for_a_tilted_rectangular_detector(orientation):
    candidate = SimpleNamespace(center_x_px=12.375, center_y_px=9.125)
    cx, cy = shown_center(candidate)
    assert (cx, cy) == (12.875, 9.625)
    assert fitted_center(cx, cy) == (12.375, 9.125)
    assert tuple(extraction_coordinate(u, 3) for u in (cx, cy)) == (12.375, 9.125)
    assert (shown_coordinate(12.375), shown_coordinate(9.125)) == (cx, cy)

    shape = (19, 31)
    geometry = DetectorGeometry(75e-6, 125e-6, .18, cx, cy, 1.24, .37,
                                rot1_rad=.11, rot2_rad=-.07, rot3_rad=.16, orientation=orientation)
    # Construct every ray in pyFAI axes (row, column, beam), using mm and extrinsic rotations.
    # Subtract the incoming unit vector before expressing the difference in the sample basis.
    row, col = np.indices(shape, dtype=float)
    down = (row - 9.125) * .125 * (-1 if orientation in (1, 2) else 1)
    right = (col - 12.375) * .075 * (-1 if orientation in (1, 4) else 1)
    local = np.stack((down, right, np.zeros(shape)), axis=-1).reshape(-1, 3)
    rays = Rotation.from_euler("xyz", [-.11, .07, .16]).apply(local) + [0., 0., 180.]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    delta = (rays - [0., 0., 1.]) * (2 * np.pi / 1.24)
    lab = np.column_stack((delta[:, 2], delta[:, 1], -delta[:, 0]))
    expected = Rotation.from_euler("y", .37, degrees=True).apply(lab)
    q = grazing_q_map(shape, geometry)
    actual = np.stack((q.qx, q.qy, q.qz), axis=-1).reshape(-1, 3)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=4e-15)
    np.testing.assert_allclose(transmission_map(shape, geometry).q.ravel(),
                               np.linalg.norm(delta, axis=1), rtol=0, atol=4e-15)


@pytest.mark.parametrize("orientation", [1, 2, 3, 4])
@pytest.mark.parametrize("kx,ky", [(1, 1), (2, 2), (3, 2)])
def test_cropped_and_rebinned_pixel_centres_match_full_detector_rays(orientation, kx, ky):
    from dataclasses import replace
    from src.gimap.shared.geometry.poni import format_poni, read_poni

    full = DetectorGeometry(75e-6, 125e-6, .18, 12.875, 9.625, 1.24, .37,
                            rot1_rad=.11, rot2_rad=-.07, rot3_rad=.16, orientation=orientation)
    left, top = 5, 3
    shape = (7, 8)
    crop = full.cropped(left, top)
    # The input has already been binned. Supply its effective pitch and centre in corner coordinates.
    binned = replace(crop, pixel_size_x_m=75e-6*kx, pixel_size_y_m=125e-6*ky,
                     beam_center_x_px=crop.beam_center_x_px/kx, beam_center_y_px=crop.beam_center_y_px/ky)
    restored = read_poni(format_poni(binned, shape=shape)).geometry(incidence_deg=.37)
    np.testing.assert_allclose(fitted_center(restored.beam_center_x_px, restored.beam_center_y_px),
                               [(12.375-left-(kx-1)/2)/kx, (9.125-top-(ky-1)/2)/ky], atol=1e-12, rtol=0)
    # Centres of even-sized blocks fall between the old pixel centres. Evaluate those rays directly.
    row, col = np.indices(shape, dtype=float)
    right = (left + kx*col + (kx-1)/2 - 12.375) * .075 * (-1 if orientation in (1, 4) else 1)
    down = (top + ky*row + (ky-1)/2 - 9.125) * .125 * (-1 if orientation in (1, 2) else 1)
    local = np.stack((down, right, np.zeros(shape)), axis=-1).reshape(-1, 3)
    rays = Rotation.from_euler("xyz", [-.11, .07, .16]).apply(local) + [0., 0., 180.]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    expected = np.linalg.norm(rays - [0., 0., 1.], axis=1) * (2*np.pi / 1.24)
    np.testing.assert_allclose(transmission_map(shape, restored).q.ravel(), expected, rtol=0, atol=4e-15)

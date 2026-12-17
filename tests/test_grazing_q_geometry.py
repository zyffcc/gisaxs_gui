"""The grazing-incidence q of a pixel checked against what can be worked out by hand: |q| of pyFAI's tilted
detector whatever αi, the specular reflection and the plane of incidence, the refracted q_z inside a film
(Busch et al. 2006), and the solid angle that ring orientation divides out (Physics and Methods 5.1, 7.7)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.gimap.shared.geometry import grazing_q_map
from src.gimap.shared.geometry.detector_tilt import DetectorTilt, tilted_cos_two_theta, tilted_rays
from src.gimap.shared.geometry.q_mapping import geometry_rays, refracted_qz, scattering_vectors

SHAPE = (300, 400)
K = 2 * math.pi  # λ = 1 Å


def _tilted(incidence_deg: float = 0.2):
    """A pyFAI geometry turned about all three axes, and GIMaP's geometry made from it."""
    tilt = DetectorTilt(0.15, 0.040, 0.030, math.radians(5.0), math.radians(3.0), math.radians(2.0), 172e-6, 172e-6)
    flat = tilt.flat_geometry(1.0, incidence_deg)
    return tilt, replace(flat, rot1_rad=tilt.rot1_rad, rot2_rad=tilt.rot2_rad, rot3_rad=tilt.rot3_rad)


@pytest.mark.parametrize("incidence_deg", [0.0, 0.2, 1.5])
def test_q_on_a_tilted_detector_is_pyfai_s_whatever_the_incidence_angle(incidence_deg):
    tilt, geometry = _tilted(incidence_deg)
    q = grazing_q_map(SHAPE, geometry)
    cos_two_theta = tilted_cos_two_theta(tilt, np.arange(SHAPE[0], dtype=float)[:, None],
                                         np.arange(SHAPE[1], dtype=float)[None, :])
    pyfai = 2 * K * np.sqrt((1 - cos_two_theta) / 2)
    far = pyfai > 0.05
    assert np.max(np.abs(q.q[far] / pyfai[far] - 1)) < 1e-9
    np.testing.assert_allclose(q.q_parallel ** 2, q.qx ** 2 + q.qy ** 2, rtol=1e-12, atol=1e-15)


def test_the_specular_reflection_and_the_plane_of_incidence():
    incidence = math.radians(0.2)
    distance = 0.2
    # The specular ray leaves at 2αi above the beam: αf = αi, so q lies along the normal with q_z = 2k sin αi.
    specular = scattering_vectors(np.array([0.0]), np.array([distance * math.tan(2 * incidence)]), distance,
                                  incidence, K)
    assert specular.sin_exit[0] == pytest.approx(math.sin(incidence), rel=1e-12)
    assert abs(specular.qx[0]) < 1e-12 and abs(specular.qy[0]) < 1e-12
    assert specular.qz[0] == pytest.approx(2 * K * math.sin(incidence), rel=1e-12)
    # In the plane of incidence q_y = 0 and |q_∥| = k |cos αf − cos αi|: the edge of the missing wedge.
    heights = np.linspace(0.0, 0.05, 11)
    plane = scattering_vectors(np.zeros_like(heights), heights, distance, incidence, K)
    exit_angle = np.arcsin(plane.sin_exit)
    assert np.all(plane.qy == 0)
    np.testing.assert_allclose(np.abs(plane.q_parallel), K * np.abs(np.cos(exit_angle) - math.cos(incidence)),
                               rtol=1e-12, atol=1e-15)


def test_the_refracted_q_z_inside_a_film_is_the_hand_computed_one():
    critical, incidence = math.radians(0.15), math.sin(math.radians(0.25))
    # k (√(sin²0.30° − sin²0.15°) + √(sin²0.25° − sin²0.15°)) at λ = 1 Å; 0.060314 Å⁻¹ in vacuum.
    assert float(refracted_qz(math.sin(math.radians(0.30)), incidence, critical, K)) == pytest.approx(0.0504233, abs=2e-7)
    # At and below the critical angle the exit wave is evanescent: its term is 0, never NaN.
    for exit_deg in (0.15, 0.10, 0.0, -0.05):
        value = float(refracted_qz(math.sin(math.radians(exit_deg)), incidence, critical, K))
        assert value == pytest.approx(K * math.sqrt(incidence ** 2 - math.sin(critical) ** 2), rel=1e-12)


def test_the_solid_angle_ratio_of_ring_orientation_is_pyfai_s():
    """A pixel's solid angle ∝ L/|t|³ (pyFAI's rays, L its perpendicular distance), over that of a detector
    perpendicular to the beam at the direct-beam distance D and the same 2θ, cos³2θ/D², is cos τ (D/t_∥)³."""
    tilt, geometry = _tilted()
    t1, t2, t3 = tilted_rays(tilt, np.arange(SHAPE[0], dtype=float)[:, None], np.arange(SHAPE[1], dtype=float)[None, :])
    length = np.sqrt(t1 ** 2 + t2 ** 2 + t3 ** 2)
    cos_two_theta = t3 / length
    D = tilt.beam_distance_m
    pyfai = (tilt.distance_m / length ** 3) / (cos_two_theta ** 3 / D ** 2)
    along, _, _ = geometry_rays(geometry, (0, SHAPE[0]), (0, SHAPE[1]))
    ours = math.cos(geometry.rot1_rad) * math.cos(geometry.rot2_rad) * (geometry.distance_m / along) ** 3
    np.testing.assert_allclose(ours, pyfai, rtol=1e-9)
    assert geometry.distance_m == pytest.approx(D) and tilt.distance_m == pytest.approx(D * math.cos(tilt.rot1_rad)
                                                                                         * math.cos(tilt.rot2_rad))

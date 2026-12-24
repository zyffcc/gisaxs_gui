"""GIWAXS: the reflection of edge-on layers on the surface normal sits on the specular axis like the reflected beam,
but its ring goes on around the detector; it gives no incidence angle, and a real reflected beam still does."""

import math

import numpy as np
import pytest

from src.gimap.features.analyze.domain.frame_incidence import _on_ring, measure_incidence
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry
from src.gimap.shared.geometry.q_mapping import lab_rays

WAVELENGTH, DISTANCE, PIXEL = 1.0, 0.22, 172e-6


def _frame(incidence_deg: float, beam: bool, seed: int = 68):
    g = DetectorGeometry(PIXEL, PIXEL, DISTANCE, 480.0, 960.0, WAVELENGTH, incidence_deg)
    row, col = np.ogrid[:1000, :960]
    along, right, up = lab_rays(g, (col + .5 - g.beam_center_x_px) * PIXEL, (g.beam_center_y_px - row - .5) * PIXEL)
    radius = np.sqrt(along ** 2 + right ** 2 + up ** 2)
    k = 2 * math.pi / WAVELENGTH
    inc = math.radians(incidence_deg)
    # q in the sample frame: exit direction minus the incident direction (along the beam, tilted down by αi)
    qx = k * (along / radius - math.cos(inc))
    qy = k * right / radius
    qz = k * (up / radius + math.sin(inc))
    q = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)
    chi = np.degrees(np.arctan2(np.hypot(qx, qy), np.abs(qz)))
    sigma = 16.0 / 2.3548
    radial = np.exp(-4 * math.log(2) * ((q - 0.38) / 0.035) ** 2)
    light = 10.0 + 400.0 * radial * (0.15 + 0.85 * np.exp(-0.5 * (chi / sigma) ** 2))  # (edge-on layers, 15 % random)
    exit_sine = (up * math.cos(inc) - along * math.sin(inc)) / radius
    light = np.where(exit_sine > 0, light, 0.5)
    if beam:  # the reflected beam at αf = αi: 2αi above the direct beam
        angle = np.arctan2(up, along)
        light = light + 3000.0 * np.exp(-.5 * ((angle - 2 * inc) / .0008) ** 2 - .5 * (right / radius / .0008) ** 2)
    data = np.random.default_rng(seed).poisson(light).astype(float)
    return data, g


@pytest.mark.parametrize("incidence", [0.15, 0.30])
def test_a_film_reflection_on_the_specular_axis_gives_no_incidence_angle(incidence) -> None:
    data, g = _frame(incidence, beam=False)
    result = measure_incidence(data, g, valid=np.ones(data.shape, dtype=bool), roll_deg=0.)
    assert result.specular is None


def test_the_reflected_beam_beside_a_ring_still_gives_the_incidence_angle() -> None:
    # (13 pixels above the direct beam: closer, a spot this wide is not told from the direct beam's tail)
    data, g = _frame(0.30, beam=True)
    result = measure_incidence(data, g, valid=np.ones(data.shape, dtype=bool), roll_deg=0.)
    assert result.specular is not None and abs(result.specular.deg - 0.30) < 0.02


def _cone(ring: bool, keep_inner: bool):
    """A background falling steeply with the scattering angle 2θ around 2θ₀ = 0.06 rad, with or without a ring there,
    and the pixels inside 2θ₀ − 1 radial width masked unless ``keep_inner``."""
    g = DetectorGeometry(PIXEL, PIXEL, DISTANCE, 480.0, 960.0, WAVELENGTH, 0.3)
    row, col = np.ogrid[:1000, :960]
    along, right, up = lab_rays(g, (col + .5 - g.beam_center_x_px) * PIXEL, (g.beam_center_y_px - row - .5) * PIXEL)
    two_theta = np.arccos(along / np.sqrt(along ** 2 + right ** 2 + up ** 2))
    centre, width = 0.06, 0.003
    light = 10.0 + 40000.0 * np.exp(-two_theta / 0.01)
    if ring:
        light = light + 30.0 * np.exp(-4 * math.log(2) * ((two_theta - centre) / width) ** 2)
    data = np.random.default_rng(7).poisson(light).astype(float)
    valid = np.ones(data.shape, dtype=bool) if keep_inner else two_theta > centre - width
    return data, valid, g, centre, width


@pytest.mark.parametrize("keep_inner", [True, False])
def test_a_background_falling_across_the_spot_is_no_ring(keep_inner) -> None:
    """Measured on its outer side only, a background that falls with 2θ stands lower than at the spot's radius; it
    must not pass for a ring going on around the detector."""
    data, valid, g, centre, width = _cone(ring=False, keep_inner=keep_inner)
    assert not _on_ring(data, valid, g, centre, width, PIXEL / DISTANCE)


def test_a_ring_on_a_falling_background_is_a_ring() -> None:
    data, valid, g, centre, width = _cone(ring=True, keep_inner=True)
    assert _on_ring(data, valid, g, centre, width, PIXEL / DISTANCE)

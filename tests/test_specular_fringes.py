"""A thin film shows its thickness fringes along the rod at q_y = 0. With the reflected beam behind a stop, the
brightest fringe is an isolated maximum on the specular axis, and it must not pass for the reflected beam: a fringe
has neighbours of a similar strength at nearly even distances, while the reflected beam outshines the diffuse
scattering around it by orders of magnitude. Invented frames, laid out as in test_frame_incidence_measurement."""

import numpy as np

from src.gimap.features.analyze.domain.frame_incidence import measure_incidence
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry
from src.gimap.shared.geometry.q_mapping import lab_rays


def _frame(spots, seed=35):
    """``spots``: (αi in degrees whose specular position the maximum takes, its height in counts)."""
    g = DetectorGeometry(.00018, .00020, .55, 203.6, 272.2, 1.05, 1.89, .035, -.016, .008, orientation=3)
    row, col = np.ogrid[:390, :430]
    x = (col + .5 - g.beam_center_x_px) * g.pixel_size_x_m
    y = (g.beam_center_y_px - row - .5) * g.pixel_size_y_m
    along, right, up = lab_rays(g, x, y)
    radius = np.sqrt(along ** 2 + right ** 2 + up ** 2)
    angle = np.arctan2(up, along)
    light = np.full((390, 430), 6.)
    for degrees, height in spots:
        light += height * np.exp(-.5 * ((angle - 2 * np.radians(degrees)) / .00076) ** 2
                                 - .5 * (right / radius / .00061) ** 2)
    data = np.random.default_rng(seed).poisson(light)
    return data, np.ones_like(data, dtype=bool), g


FRINGES = ((.42, 1000.), (.54, 600.), (.66, 380.), (.78, 240.))
"""A film's fringes above a reflected beam hidden at 0.30°: evenly spaced, each a little weaker than the one below."""


def test_the_brightest_fringe_of_a_film_is_not_taken_for_the_reflected_beam() -> None:
    data, valid, g = _frame(FRINGES)
    assert measure_incidence(data, g, valid=valid, roll_deg=0.).specular is None
    shaded = ((.42, 450.), (.54, 1000.), (.66, 600.))  # the lowest fringe half behind a stop: one on each side
    data, valid, g = _frame(shaded)
    assert measure_incidence(data, g, valid=valid, roll_deg=0.).specular is None
    data, valid, g = _frame(FRINGES[:1] + FRINGES[2:3])  # two maxima are not a series: the brighter is a spot
    assert measure_incidence(data, g, valid=valid, roll_deg=0.).specular is not None


def test_a_weak_fringe_alone_between_detector_gaps_is_not_taken_for_the_reflected_beam() -> None:
    """The comb's top fringe alone in a module of its own: no neighbours there, but weaker than the fringes below."""
    data, valid, g = _frame(FRINGES + ((.98, 150.),))
    spot = measure_incidence(data, g, valid=valid, roll_deg=0.).specular
    lone = spot is None or abs(spot.deg - .98) > .05
    valid[:, :] = True
    row = int(round(g.beam_center_y_px - .55 * np.tan(np.radians(2 * .90)) / g.pixel_size_y_m))
    valid[row - 3:row + 3] = False  # a module gap between the comb and its top fringe
    data, _valid, _g = _frame(FRINGES + ((.98, 150.),))
    assert lone and measure_incidence(data, g, valid=valid, roll_deg=0.).specular is None


def test_the_reflected_beam_among_weak_fringes_is_still_found() -> None:
    weak = tuple((degrees, height / 25.) for degrees, height in FRINGES)
    data, valid, g = _frame(((.30, 4000.),) + weak)
    spot = measure_incidence(data, g, valid=valid, roll_deg=0.).specular
    assert spot is not None and abs(spot.deg - .30) < 2 * spot.error_deg + .005


def test_a_reflected_beam_four_times_brighter_than_the_fringes_beside_it_is_found() -> None:
    data, valid, g = _frame(((.42, 250.), (.54, 1000.), (.66, 250.)))
    spot = measure_incidence(data, g, valid=valid, roll_deg=0.).specular
    assert spot is not None and abs(spot.deg - .54) < .02


def test_a_reflected_beam_weakened_by_a_stop_above_bright_fringes_is_found() -> None:
    """Fringes fade towards larger angles: the bar is the nearest fringe below, not the brightest one near the band."""
    data, valid, g = _frame(((.30, 1000.), (.42, 600.), (.54, 380.), (.95, 500.)))
    spot = measure_incidence(data, g, valid=valid, roll_deg=0.).specular
    assert spot is not None and abs(spot.deg - .95) < .02

"""Depth from a scan of the incidence angle (Physics and Methods 11.16): the penetration depth, the error of a peak
area from the noise of its row, and when the ratio of two peaks says which lies nearer the surface."""

import math

import numpy as np
import pytest

from src.gimap.features.analyze.domain.depth_scan import (
    DEEPER, NO_CHANGE, SURFACE, area_errors, critical_angle_deg, depth_trend, penetration_depth_nm, ratio, row_noise,
)
from src.gimap.features.analyze.domain.series_map import SeriesMap, track_peak

X = np.linspace(0.5, 2.5, 400)
SHAPE = 50 * np.exp(-0.5 * ((X - 1.0) / 0.02) ** 2) + 30 * np.exp(-0.5 * ((X - 1.8) / 0.03) ** 2) + 10 + 3 * X


def _map(image):
    return SeriesMap(x=X, image=image, labels=tuple(str(i) for i in range(len(image))), x_label="q (Å⁻¹)",
                     curve="I(q)")


def test_the_depth_is_a_few_nanometres_below_the_critical_angle_and_grows_above_it():
    delta, beta, wavelength = 6.0e-6, 3.0e-7, 0.1  # a perovskite-like film at 12.4 keV
    alpha_c = critical_angle_deg(delta)
    below, above = penetration_depth_nm([0.5 * alpha_c, 2.0 * alpha_c], delta, beta, wavelength)
    assert 1.0 < below < 20.0 and above > 20 * below
    # Far above αc it is the absorption length along the path: sin αi / (2 k β).
    far = penetration_depth_nm(1.0, delta, beta, wavelength)
    assert far == pytest.approx(math.sin(math.radians(1.0)) / (2 * 2 * math.pi / wavelength * beta), rel=0.02)
    assert np.isinf(penetration_depth_nm(1.0, delta, 0.0, wavelength))


@pytest.mark.parametrize("background, peak, pixels", [(50, 400, 1), (20, 2000, 10), (500, 100, 5), (5, 30, 1)])
def test_the_error_of_a_peak_area_is_what_counting_noise_makes_it(background, peak, pixels):
    x = np.linspace(0.5, 2.0, 300)
    mean = background + 300 * np.exp(-x / 0.25) + peak * np.exp(-0.5 * ((x - 1.1) / 0.012) ** 2)
    image = np.random.default_rng(0).poisson(mean[None, :] * pixels, size=(3000, x.size)) / pixels
    series = SeriesMap(x=x, image=image.astype(float), labels=tuple(str(i) for i in range(3000)), x_label="q (Å⁻¹)",
                       curve="I(q)")
    track = track_peak(series, 1.04, 1.16)
    spread, predicted = np.std(track.area), np.median(area_errors(series, track))
    assert 0.97 * spread < predicted < 1.2 * spread  # (never much too small: a depth is claimed on it)


def test_with_noise_that_does_not_grow_with_the_intensity_the_error_is_larger_never_smaller():
    rng = np.random.default_rng(1)
    image = SHAPE[None, :] + 2.0 * rng.normal(size=(3000, X.size))
    series = _map(image)
    assert row_noise(image[0]) == pytest.approx(2.0, rel=0.1)
    for low, high in ((0.9, 1.1), (1.65, 1.95)):
        track = track_peak(series, low, high)
        spread, predicted = np.std(track.area), np.median(area_errors(series, track))
        assert spread < predicted < 2.5 * spread


def test_a_ratio_that_falls_with_depth_puts_the_first_peak_nearer_the_surface():
    alpha = np.array([0.08, 0.12, 0.16, 0.2, 0.3])
    value = np.array([2.0, 1.7, 1.3, 1.1, 1.0])
    trend = depth_trend(alpha, value, np.full(5, 0.05))
    assert trend.verdict == SURFACE and (trend.shallow, trend.deep) == (0, 4) and trend.change == pytest.approx(-0.5)
    assert depth_trend(alpha, value[::-1], np.full(5, 0.05)).verdict == DEEPER


@pytest.mark.parametrize("value, sigma", [
    ([1.0, 1.05, 0.98, 1.02, 1.04], [0.05] * 5),       # flat
    ([2.0, 1.7, 1.3, 1.1, 1.0], [0.4] * 5),            # within the errors
    ([1.0, 0.95, 0.92, 0.9, 0.9], [0.001] * 5),        # beyond the errors, but less than 15 %
    ([2.0, 1.0, 2.5, 0.8, 1.2], [0.01] * 5),           # up and down
])
def test_no_trend_without_a_large_steady_change_beyond_the_errors(value, sigma):
    assert depth_trend([0.08, 0.12, 0.16, 0.2, 0.3], value, sigma).verdict == NO_CHANGE


def test_fewer_than_three_angles_give_no_trend():
    assert depth_trend([0.1, 0.1, 0.2], [2.0, 2.0, 1.0], [0.01] * 3).verdict is None


def test_the_ratio_carries_both_errors():
    value, sigma = ratio(np.array([10.0]), np.array([1.0]), np.array([5.0]), np.array([0.5]))
    assert value[0] == pytest.approx(2.0) and sigma[0] == pytest.approx(2.0 * math.hypot(0.1, 0.1))
    assert np.isnan(ratio(np.array([1.0]), np.array([0.1]), np.array([0.0]), np.array([0.1]))[0][0])


def test_no_ratio_where_the_second_peak_is_not_measured():
    value, _sigma = ratio(np.array([10.0, 10.0]), np.array([1.0, 1.0]), np.array([5.0, 0.9]), np.array([0.5, 0.5]))
    assert np.isfinite(value[0]) and np.isnan(value[1])


def test_a_plateau_once_the_wave_passes_the_film_still_counts_as_a_steady_fall():
    alpha = [0.06, 0.1, 0.14, 0.2, 0.25, 0.3]
    value = [3.0, 2.8, 1.52, 1.49, 1.53, 1.50]  # (ρ ≈ −0.77)
    assert depth_trend(alpha, value, [0.03] * 6).verdict == SURFACE
    assert depth_trend(alpha[:3], [3.0, 3.1, 1.5], [0.03] * 3).verdict == NO_CHANGE  # three angles: strictly steady


def test_a_row_with_a_background_subtracted_keeps_a_finite_error():
    from src.gimap.features.analyze.domain.depth_scan import point_noise

    rng = np.random.default_rng(3)
    x = np.linspace(0.5, 2.0, 300)
    image = 40 * np.exp(-0.5 * ((x - 1.1) / 0.012) ** 2)[None, :] + rng.normal(0, 1.0, size=(2000, x.size))
    series = SeriesMap(x=x, image=image, labels=tuple(str(i) for i in range(2000)), x_label="q (Å⁻¹)", curve="I(q)")
    track = track_peak(series, 1.04, 1.16)
    spread, predicted = np.std(track.area), np.median(area_errors(series, track))
    assert spread < predicted < 3.0 * spread
    assert np.all(np.isfinite(point_noise(image[0], image[0])))


def test_where_the_angles_lie_against_the_critical_angle():
    from src.gimap.features.analyze.application.series_depth import critical_side, film_from_critical_angle

    film = film_from_critical_angle(0.15)
    assert critical_side([0.08, 0.2, 0.3], film) == "across"
    assert critical_side([0.2, 0.3], film) == "above"
    assert critical_side([0.05, 0.1], film) == "below"
    assert critical_side([0.05, 0.3], None) is None

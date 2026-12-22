"""A broad small-angle correlation peak that moves through a series (invented: q* from 0.060 to 0.020 1/A over the
run, relative width 0.15, on a central diffuse decay): the trace's first window covers the peak and its path, so the
position follows it; its path is steady, and stages cut in such a map say that the peak drifts through them."""
from __future__ import annotations

import numpy as np
import pytest

from src.gimap.features.analyze.domain.series_map import peak_rows, series_map, track_peak

Q = np.arange(30, 515) * 1.18e-4
"""|qy| beside the beam stop up to the edge of the detector (1/A)."""


def _map(rows: int = 200, *, stop: float = 1.0, seed: int = 1, steps: bool = False):
    """``stop``: the share of the run after which the peak stops moving; ``steps``: a peak that stays put and doubles
    its height halfway."""
    rng = np.random.default_rng(seed)
    curves = []
    for k in range(rows):
        t = k / (rows - 1)
        q_star = 0.040 if steps else 0.060 - 0.040 * min(t, stop) / stop
        amplitude = (20.0 if t < 0.5 else 40.0) if steps else 2.0 + 48.0 * t
        peak = np.exp(-0.5 * ((Q - q_star) / (0.15 * q_star)) ** 2)
        mean = 0.5 + amplitude * 2.0 * (peak + 0.2 / (1 + (Q / 0.01) ** 2))
        curves.append((Q, rng.poisson(mean * 20) / 20.0))
    return series_map(curves, [f"f{k}" for k in range(rows)], x_label="|qy| (Å⁻¹)", curve="horizontal")


def test_the_first_window_of_a_broad_moving_peak_covers_its_path_and_the_position_follows_it() -> None:
    series = _map()
    low, high = series.first_peak_window()
    assert low < 0.020 and high > 0.059  # (an 11-point window on the flank held the position flat)
    track = track_peak(series, low, high)
    assert peak_rows(series, track).mean() > 0.9
    for row in (50, 100, 150, 199):  # (the first rows: the peak runs off the detector, its centroid lies low)
        truth = 0.060 - 0.040 * row / 199
        assert track.position[row] == pytest.approx(truth, abs=0.0015), row


def test_the_path_of_a_steady_drift_is_steady_and_one_that_stops_is_not() -> None:
    path = _map().peak_path()
    assert path.followed().all() and path.span() > 2.0 and path.steady_move()
    stopping = _map(stop=0.5, seed=2).peak_path()
    assert stopping.moves() and not stopping.steady_move()
    still = _map(steps=True, seed=3).peak_path()
    assert not still.moves() and not still.steady_move()


def test_stages_of_a_map_with_a_drifting_peak_say_so_and_others_do_not() -> None:
    from src.gimap.features.analyze.application.series_stages import DRIFT_NOTE, peak_drift, stages_of

    series = _map()
    stages = stages_of(series)
    drift = peak_drift(series, stages)
    assert stages.count >= 2 and drift is not None
    text = DRIFT_NOTE.format(**drift)
    assert "moves steadily from about 0.05" in text and "to 0.0206 Å⁻¹" in text and "fixed |qy|" in text
    still = _map(steps=True, seed=3)
    assert peak_drift(still, stages_of(still)) is None  # (a step of the height: a stage of its own)


def test_the_path_passes_over_a_block_without_data_and_an_empty_map_has_none() -> None:
    from dataclasses import replace

    from src.gimap.features.analyze.domain.peak_ridge import follow_peak, strongest_peak

    series = _map(seed=4)
    image = np.array(series.image, dtype=float)
    image[90:105] = np.nan  # (a beam loss: frames without data)
    path = replace(series, image=image).peak_path()
    assert path is not None and path.followed().sum() >= 22 and path.steady_move()
    start = strongest_peak(np.nanmean(image[:50], axis=0), keep_from_ends=2)
    assert follow_peak(np.zeros((0, series.x.size)), np.asarray(series.x, dtype=float), start) is None
    gappy = np.asarray(image[10], dtype=float).copy()
    gappy[100:400] = np.nan  # (most of the curve missing: its noise comes from the data, not from the line across)
    found = strongest_peak(gappy)
    assert found is None or found.prominence > 0


@pytest.mark.parametrize("move", [True, False])
def test_a_strong_central_decay_is_no_peak_and_a_broad_peak_that_stays_does_not_drift(move: bool) -> None:
    from src.gimap.features.analyze.application.series_stages import peak_drift, stages_of

    rng, curves = np.random.default_rng(5), []
    for k in range(200):
        t = k / 199
        q_star, amplitude = (0.060 - 0.040 * t, 2.0 + 48.0 * t) if move else (0.040, 25.0)
        decay = 10.0 / (1 + (Q / 0.004) ** 2)  # (the diffuse decay beside the beam stop, far above the peak)
        mean = 0.5 + amplitude * 2.0 * (np.exp(-0.5 * ((Q - q_star) / (0.15 * q_star)) ** 2) + decay)
        curves.append((Q, rng.poisson(mean * 20) / 20.0))
    series = series_map(curves, [f"f{k}" for k in range(200)], x_label="|qy| (Å⁻¹)", curve="horizontal")
    low, high = series.first_peak_window()
    track = track_peak(series, low, high)
    for row in (100, 199):
        truth = 0.060 - 0.040 * row / 199 if move else 0.040
        assert track.position[row] == pytest.approx(truth, abs=0.0015), row
    assert (peak_drift(series, stages_of(series)) is not None) is move


def test_a_flat_stretch_beside_the_beam_stop_is_no_broad_peak_and_a_real_peak_beside_it_is_found() -> None:
    """The ends of a curve count at its lowest value (a peak cut by the detector edge is measured from its free
    side); a noise wiggle on a Guinier plateau at the low-q end must not take that prominence."""
    from src.gimap.features.analyze.domain.peak_ridge import strongest_peak

    for seed in range(20):
        rng = np.random.default_rng(seed)
        plateau = 50 / (1 + (Q / 0.02) ** 2)
        found = strongest_peak(plateau + rng.normal(0, 1, Q.size), keep_from_ends=2)
        assert found is None or found.width <= 11, seed  # (a narrow wiggle keeps the window of 11 points)
        real = strongest_peak(plateau + 20 * np.exp(-0.5 * ((Q - 0.04) / 0.006) ** 2) + rng.normal(0, 1, Q.size),
                              keep_from_ends=2)
        assert real is not None and np.interp(real.centre, np.arange(Q.size), Q) == pytest.approx(0.04, abs=0.003)


def test_a_peak_beyond_a_deep_trough_is_kept_though_the_tail_beside_the_beam_stop_is_nearly_as_high() -> None:
    """The ends count at the curve's lowest value; the check that a peak rises above the level at an end applies only
    when the data on that side never fall well below it (the peak needs the end): here a deep trough lies between."""
    from src.gimap.features.analyze.domain.peak_ridge import strongest_peak

    points = np.arange(400, dtype=float)
    tail = 96.0 * np.exp(-points / 12.0)
    curve = 5.0 + tail + 95.0 * np.exp(-0.5 * ((points - 150) / 25.0) ** 2)
    curve[:5] = 96.0  # (the tail beside the beam stop, 4 counts below the peak)
    found = strongest_peak(curve + np.random.default_rng(0).normal(0, 0.5, points.size), keep_from_ends=2)
    assert found is not None and found.centre == pytest.approx(150, abs=3)

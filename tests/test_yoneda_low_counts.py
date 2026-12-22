"""The Yoneda band in frames of few counts (Physics and Methods 8.1, 11.17).

In a frame of one or two counts per pixel the median of a row is a whole number shared by many rows: the brightest
row was then the first of them, far above the band. The band's row is found from the median of grouped data instead,
and a cut held for a series is said to miss the band only when the running median of the band's row leaves it or one
frame's band lies beyond the scatter of the others.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.series_drift import yoneda_drift
from src.gimap.features.analyze.domain.gisaxs import locate_yoneda
from src.gimap.features.analyze.domain.series_map import RowFacts
from src.gimap.features.analyze.domain.yoneda_bands import row_level
from src.gimap.shared.geometry import DetectorGeometry


def test_the_row_level_of_whole_counts_is_the_median_of_grouped_data() -> None:
    window = np.array([[0, 1, 1, 1, 2, 2], [0, 1, 1, 2, 2, 2], [1, 1, 1, 1, 1, 1], [np.nan] * 6], dtype=float)
    level = row_level(window)
    assert level[0] == pytest.approx(1 - 0.5 + (3 - 1) / 3)  # 1.17: more ones below the middle than twos
    assert level[1] == pytest.approx(1.5)  # (median between 1 and 2: no value equals it)
    assert level[2] == pytest.approx(1.0) and math.isnan(level[3])
    assert row_level(np.array([[1.0, 1.0, np.inf, np.inf, np.inf]]))[0] == pytest.approx(1.0)  # (finite values only)
    assert level[0] < level[1]  # a plain median gives both rows 1 and 1.5 with no order inside a whole count
    floats = np.array([[0.2, 0.5, 0.9], [1.1, 1.3, 1e6]])
    assert row_level(floats).tolist() == pytest.approx([0.5, 1.3])  # (not whole counts: the plain median)
    hot = np.ones((1, 9)); hot[0, ::3] = 1e6  # a third of a row hot along a module edge
    assert row_level(hot)[0] < 2


def _frame(rng, amplitude):
    geometry = DetectorGeometry(75e-6, 75e-6, 4.0, 150.0, 880.0, 1.0, 0.4)
    rows, columns = np.indices((900, 300))
    x, z = (columns + 0.5 - 150.0) * 75e-6, (880.0 - (rows + 0.5)) * 75e-6
    exit_angle = np.arctan2(z, np.hypot(x, 4.0)) - math.radians(0.4)
    band = np.where(exit_angle > 0, 1 + 3 * np.exp(-((exit_angle - math.radians(0.2)) / math.radians(0.03)) ** 2), 0.02)
    mean = 0.5 + amplitude * band / (1 + (x / 0.004) ** 2)
    return geometry, mean, rng.poisson(mean).astype(float)


def test_the_band_of_a_frame_of_few_counts_is_found_where_the_band_is() -> None:
    rng = np.random.default_rng(7)
    geometry, mean, _ = _frame(rng, 2.0)
    valid = np.ones(mean.shape, bool)
    truth = locate_yoneda(mean, valid, geometry).row
    found = np.array([locate_yoneda(_frame(rng, 2.0)[2], valid, geometry).row for _ in range(12)])
    assert abs(float(np.median(found)) - truth) <= 2  # (a plain median put it 2–9 rows up, every time)
    assert float(np.max(np.abs(found - truth))) <= 8


def _map(rows, held):
    facts = tuple(RowFacts(number=i + 1, yoneda=(row, 0.2 - 0.001 * (row - 345)), held_rows=held)
                  for i, row in enumerate(rows))
    return SimpleNamespace(facts=facts, curve="horizontal")


def test_scatter_of_the_band_about_a_cut_it_stays_in_is_no_miss() -> None:
    rows = 345.5 + np.random.default_rng(3).normal(0, 3, 200).round()
    assert yoneda_drift(_map(rows, (343.0, 348.0))) is None
    stepped = np.r_[rows[:100], rows[100:] + 20]  # the band of the second half lies 20 rows lower
    drift = yoneda_drift(_map(stepped, (343.0, 348.0)))
    assert drift.misses and len(drift.outside) >= 90 and set(drift.outside) <= set(range(95, 201))
    odd = rows.copy(); odd[120] += 40  # one frame taken at another αi
    assert yoneda_drift(_map(odd, (343.0, 348.0))).outside == (121,)


def test_a_short_noisy_series_of_a_band_that_stays_put_says_nothing() -> None:
    for seed in range(20):  # (15 frames: medians of 3, whose own row is often the median)
        rows = 345.5 + np.random.default_rng(seed).normal(0, 3, 15).round()
        assert yoneda_drift(_map(rows, (343.0, 348.0))) is None, seed

"""The background under a ring window without a line fitted in it (Physics and Methods 7.7), and the error of b in
rDoC (7.13)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.gimap.features.analyze.application.batch_orientation import OrientationSetup, frame_orientation
from src.gimap.features.analyze.domain.crystal.pole_figure import PoleProfile, crystallinity
from src.gimap.features.analyze.domain.ring_background import (
    BACKGROUND_FLANKS,
    BACKGROUND_FLANKS_CURVED,
    BACKGROUND_FLANKS_LINE,
    local_background,
)
from tests.test_batch_orientation import LAMELLAR, _analysis

LOW, HIGH = 0.37, 0.43


def _tail(q):
    return 30.0 + 300.0 * np.exp(-q / 0.25)


def _radial(curve, seed: int):
    """I(q) over three window widths in steps of 0.002 Å⁻¹ with errors of 0.3 counts."""
    x = np.arange(LOW - 0.06 + 0.001, HIGH + 0.06, 0.002)
    sigma = np.full(x.shape, 0.3)
    return x, curve(x) + np.random.default_rng(seed).normal(0.0, 0.3, x.shape), sigma


@pytest.mark.parametrize("seed", range(3))
def test_a_parabola_beside_the_window_gives_the_mean_of_a_convex_tail_under_it(seed: int) -> None:
    """On the steep small-angle tail the mean beside the window lies well above the mean under it; the parabola's
    window mean holds the true one within its error."""
    x, y, sigma = _radial(_tail, seed)
    found = local_background(x, y, sigma, LOW, HIGH)
    inside = x[(x >= LOW) & (x <= HIGH)]
    truth = float(np.mean(_tail(inside)))
    assert found.source == BACKGROUND_FLANKS_CURVED and found.sigma is not None and found.sigma > 0
    assert abs(found.value - truth) < 3 * found.sigma
    assert found.baseline is not None and float(np.mean(found.baseline(inside))) == pytest.approx(found.value)
    beside = ((x >= LOW - 0.03) & (x < LOW)) | ((x > HIGH) & (x <= HIGH + 0.03))
    assert float(np.mean(y[beside])) - truth > 5 * found.sigma  # (the mean beside it: what a parabola corrects)


@pytest.mark.parametrize("seed", range(3))
def test_a_straight_background_beside_the_window_gives_its_line_with_an_error(seed: int) -> None:
    """Counts falling straight through the window keep a straight line, read over the window, with its error."""
    x, y, sigma = _radial(lambda q: 200.0 - 150.0 * q, seed)
    found = local_background(x, y, sigma, LOW, HIGH)
    truth = 200.0 - 150.0 * float(np.mean(x[(x >= LOW) & (x <= HIGH)]))
    assert found.source == BACKGROUND_FLANKS_LINE and found.sigma is not None and found.baseline is not None
    assert abs(found.value - truth) < 3 * found.sigma
    assert found.baseline.coefficients[1] == pytest.approx(-150.0, abs=5 * found.sigma / 0.03)


def test_a_line_beside_the_window_is_not_pulled_toward_the_fuller_side() -> None:
    """With most of one side missing (a gap), the plain mean of what is left beside the window lies off the line;
    the line read over the window does not."""
    x, y, sigma = _radial(lambda q: 200.0 - 800.0 * (q - 0.40), 6)
    keep = (x < HIGH) | (x > HIGH + 0.024)  # (a gap above the window: three points left beside it, at its far end)
    found = local_background(x[keep], y[keep], sigma[keep], LOW, HIGH)
    truth = 200.0 - 800.0 * (float(np.mean(x[(x >= LOW) & (x <= HIGH)])) - 0.40)
    beside = keep & (((x >= LOW - 0.03) & (x < LOW)) | ((x > HIGH) & (x <= HIGH + 0.03)))
    assert found.source == BACKGROUND_FLANKS_LINE and abs(found.value - truth) < 3 * found.sigma
    assert abs(float(np.mean(y[beside])) - truth) > 5 * found.sigma


def test_too_few_points_on_one_side_keep_the_mean_beside_the_window() -> None:
    x, y, sigma = _radial(_tail, 5)
    keep = x < HIGH + 0.004  # one point above the window
    found = local_background(x[keep], y[keep], sigma[keep], LOW, HIGH)
    assert found.source == BACKGROUND_FLANKS and found.sigma is None


def test_a_frame_without_a_ring_on_a_steep_tail_has_rdoc_within_its_error_of_zero() -> None:
    """Six amorphous frames: the background is the parabola's, and rDoC/σ scatters about 0 (with the mean beside the
    window, about four standard errors below it)."""
    setup = OrientationSetup(LAMELLAR)
    rows = [frame_orientation(_analysis(0.0, seed=seed, polarised=True), setup, "f")["row"] for seed in range(6)]
    z = np.array([row["rDoC"] / row["rDoC err"] for row in rows])
    assert all(row["background source"] == BACKGROUND_FLANKS_CURVED for row in rows)
    assert np.all(np.abs(z) < 3) and abs(float(np.mean(z))) < 1.5


def test_the_error_of_b_moves_every_bin_of_rdoc_together() -> None:
    chi = np.arange(0.5, 90.0, 1.0)
    value = np.exp(-chi**2 / 450.0) * np.sin(np.radians(chi))
    profile = PoleProfile(chi, value, np.full(chi.shape, 0.01), np.ones(chi.shape, bool), 10.0, False)
    keep = chi <= 80.0
    plain = crystallinity(profile, keep, 80.0)
    with_b = crystallinity(replace(profile, background_sigma=0.05), keep, 80.0)
    step = math.radians(1.0)
    shared = 0.05 * float(np.sum(np.sin(np.radians(chi[keep]))))
    assert with_b["measured"] == plain["measured"]
    assert with_b["measured_err"] ** 2 == pytest.approx(plain["measured_err"] ** 2 + (shared * step) ** 2)

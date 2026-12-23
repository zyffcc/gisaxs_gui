"""A ring that grows at a steady rate while a broad halo under the whole compared range fades is one stage: relative
to each frame's geometric mean the ring's intensity bends, in absolute intensity nothing changes its course
(Physics and Methods 11.11, steady change)."""
from __future__ import annotations

import numpy as np

from src.gimap.shared.series_stages import find_stages


def _series(frames: int = 12, *, jump: int | None = None, seed: int = 4) -> tuple[np.ndarray, np.ndarray]:
    q = np.linspace(0.3, 2.2, 700)
    rows = []
    for index in range(frames):
        t = index / (frames - 1)
        ring = (60.0 + 100.0 * t) * np.exp(-0.5 * ((q - 1.0) / 0.012) ** 2)
        halo = 12.0 * (1.1 - t) * np.exp(-0.5 * ((q - 1.5) / 0.35) ** 2)
        curve = ring + halo + 4.0 * np.exp(-q / 0.6) + 1.0
        if jump is not None and index >= jump:
            curve = curve + 40.0 * np.exp(-0.5 * ((q - 1.42) / 0.012) ** 2)  # a second phase appears at once
        rows.append(curve)
    image = np.array(rows) * 50.0
    noisy = np.random.default_rng(seed).poisson(image) / 50.0
    return q, noisy


def test_a_steady_ring_under_a_fading_halo_is_one_stage_and_a_new_phase_still_starts_one() -> None:
    q, image = _series()
    stages = find_stages(q, image)
    assert stages.count == 1, (stages.boundaries, stages.steady)
    q, image = _series(jump=6)
    assert find_stages(q, image).count >= 2


def test_one_phase_turning_into_another_at_constant_total_intensity_keeps_its_boundary() -> None:
    q = np.linspace(0.3, 2.2, 700)
    rows = []
    for index in range(14):
        turned = min(1.0, max(0.0, (index - 6) / 6.0))  # A until frame 6, then A → B at a steady rate
        a = 100.0 * (1.0 - turned) * np.exp(-0.5 * ((q - 1.0) / 0.012) ** 2)
        b = 100.0 * turned * np.exp(-0.5 * ((q - 1.42) / 0.012) ** 2)
        rows.append(a + b + 4.0 * np.exp(-q / 0.6) + 1.0)
    image = np.random.default_rng(9).poisson(np.array(rows) * 50.0) / 50.0
    stages = find_stages(q, image)
    assert stages.count >= 2 and any(5 <= cut <= 8 for cut in stages.boundaries[stages.count]), stages.boundaries

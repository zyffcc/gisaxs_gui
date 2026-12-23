"""A frame that differs from both its neighbours only in intensity (a beam drop, an attenuator, a shorter exposure)
is an odd frame with that reason, in Analyze ▸ Series, Fitting's in-situ series and Compare; a series that brightens
or dims by small steps, or jumps once and stays, has none (invented curves)."""
from __future__ import annotations

import numpy as np
import pytest

from src.gimap.shared.series_stages import find_stages, step_frames

Q = np.linspace(0.01, 0.2, 200)


def _series(factors, frames=12):
    rng = np.random.default_rng(5)
    rows = []
    for index in range(frames):
        centre = 0.05 - 0.002 * index  # a peak that moves on
        curve = 50.0 / (1 + (Q / 0.03) ** 2) + 30.0 * np.exp(-0.5 * ((Q - centre) / 0.006) ** 2) + 2.0
        rows.append(curve * factors[index] * rng.normal(1.0, 0.01, Q.size))
    return np.array(rows)


def test_a_frame_dimmer_than_both_neighbours_is_odd_for_its_intensity() -> None:
    factors = np.ones(12)
    factors[6] = 0.2
    stages = find_stages(Q, _series(factors))
    (odd,) = stages.odd
    assert odd.row == 6 and odd.step == pytest.approx(0.2, rel=0.05) and odd.dim is None
    assert odd.reason == ("20 % of the intensity of the frames beside it, with their shape: a shorter exposure, an "
                          "attenuator or a drop of the beam; check the frame's exposure time and the beam monitor")
    factors[6] = 3.0  # brighter alone: an attenuator left out, a longer exposure
    (odd,) = find_stages(Q, _series(factors)).odd
    assert odd.row == 6 and odd.step == pytest.approx(3.0, rel=0.05)
    assert odd.reason == ("300 % of the intensity of the frames beside it, with their shape: a longer exposure, an "
                          "attenuator taken out or a stronger beam; check the frame's exposure time and the beam "
                          "monitor")
    dimming = 0.97 ** np.arange(12)
    dimming[4] *= 2.0  # counted twice as long on a series that dims: a little less than 2× its neighbours' mean
    (odd,) = find_stages(Q, _series(dimming)).odd
    assert odd.row == 4 and odd.step == pytest.approx(2.0, rel=0.05)


def test_growth_and_a_lasting_jump_are_no_odd_frame() -> None:
    assert find_stages(Q, _series(1.3 ** np.arange(12))).odd == ()  # brighter by 30 % a frame
    assert find_stages(Q, _series(np.r_[np.ones(6), 3 * np.ones(6)])).odd == ()  # a jump that stays: no single frame
    level = np.log10([10, 10, 2, 10, 10])
    assert [frame.row for frame in step_frames(level)] == [2]
    assert step_frames(level, scale=[1, 1, 5, 1, 1]) == ()  # a fifth of the exposure, divided out: as expected
    assert step_frames(level, skip={1}) == ()  # beside an odd frame: not tested


def test_the_reason_reads_in_chinese(qt_application) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.app.presentation.stage_text import odd_reason

    factors = np.ones(12)
    factors[6] = 0.2
    (odd,) = find_stages(Q, _series(factors)).odd
    apply_language("zh")
    try:
        assert odd_reason(odd).startswith("强度只有两侧帧的 20 %，形状与它们相同")
    finally:
        apply_language("en")

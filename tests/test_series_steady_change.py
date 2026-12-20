"""Stages of a series: a change that keeps one steady rate in intensity is one stage (it bends only in log I), a
step, an onset or a change that turns back stays a boundary, and the 90 % frame waits for the change to level off."""
from __future__ import annotations

import numpy as np

from src.gimap.app.presentation.stage_text import pace_text, stages_summary, steady_detail
from src.gimap.shared.series_stages.stages import TRACE_GAP, changes_course, find_stages, levelled, progress

Q = np.linspace(0.1, 3.0, 1500)
GROWING, FADING = 0.9, (1.0, 1.4, 2.0, 2.2)


def _peak(q0: float, width: float = 0.01) -> np.ndarray:
    return np.exp(-0.5 * ((Q - q0) / width) ** 2)


BASE = 50 * Q ** -2 + 5 + sum(a * _peak(q0) for q0, a in zip(FADING, (40, 25, 15, 12))) + 3 * _peak(GROWING, 0.008)


def _series(course, frames: int = 12, noise: float = 0.05, seed: int = 3) -> np.ndarray:
    """One invented film: a peak grows by up to 2× and four fade by up to 60 %, along ``course(t)`` in intensity."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(frames):
        t = course(k / (frames - 1))
        intensity = BASE * (1 + 2.0 * t * _peak(GROWING, 0.008) - 0.6 * t * sum(_peak(q0) for q0 in FADING))
        rows.append(intensity + rng.normal(0, 1, Q.size) * np.sqrt(intensity) * noise)
    return np.array(rows)


def test_a_change_steady_in_intensity_is_one_stage_and_says_so():
    for frames in (12, 40):
        stages = find_stages(Q, _series(lambda t: t, frames))
        assert stages.suggested == 1 and stages.steady and stages.half_row is None and stages.ninety_row is None
        assert stages_summary(stages) == ("One stage: a steady change, without a jump, a delayed start or a change "
                                          "of pace by 1.5 times or more.")
        assert steady_detail(stages).startswith("Near frame ") and "no new stage" in steady_detail(stages)
        assert steady_detail(stages.with_count(2)) == ""  # (another number of stages chosen: no such sentence)
    shifted = np.array([np.interp(Q, Q * (1 + 0.01 * k / 11), BASE) for k in range(12)])  # a steady drift of every peak
    assert find_stages(Q, shifted).suggested == 1


def test_steps_onsets_and_turns_stay_boundaries():
    step = find_stages(Q, _series(lambda t: float(t >= 0.5)))
    assert step.suggested == 2 and step.boundaries[2] == (6,) and not step.steady
    assert (step.half_row, step.ninety_row) == (6, 6)
    onset = find_stages(Q, _series(lambda t: max(0.0, 2 * (t - 0.5))))
    assert onset.suggested == 2 and onset.ninety_row is None  # still rising at the last frame
    assert pace_text(onset) == f"Half of the change by frame {onset.half_row + 1}; still changing at the last frame " \
                               "(not levelled off)."
    turn = find_stages(Q, _series(lambda t: 1 - abs(2 * t - 1)))
    assert turn.suggested == 2
    saturating = find_stages(Q, _series(lambda t: (1 - np.exp(-5 * t)) / (1 - np.exp(-5))))
    assert saturating.suggested >= 2 and saturating.ninety_row is not None


def _second_process(frames: int = 12, noise: float = 0.05, seed: int = 3) -> np.ndarray:
    """The growing peak and two fading ones change linearly; the other two fade by 20 % from the middle on."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(frames):
        t = k / (frames - 1)
        late = 0.2 * max(0.0, 2 * (t - 0.5))
        intensity = BASE * (1 + 2.0 * t * _peak(GROWING, 0.008) - 0.6 * t * sum(_peak(q0) for q0 in FADING[:2])
                            - late * sum(_peak(q0) for q0 in FADING[2:]))
        rows.append(intensity + rng.normal(0, 1, Q.size) * np.sqrt(intensity) * noise)
    return np.array(rows)


def test_a_change_of_pace_an_induction_period_or_a_second_process_is_no_steady_change():
    """A pace that halves or doubles, a delayed start or a second process that starts while the first runs on keeps
    its boundary: "without a change of pace" would be wrong."""
    for frames in (12, 30):
        for course in (lambda t: t if t < 0.5 else 0.5 + 0.4 * (t - 0.5),  # 2.5 times slower from the middle
                       lambda t: t if t < 0.5 else 0.5 + 2.0 * (t - 0.5),  # twice as fast
                       lambda t: max(0.0, (t - 0.15) / 0.85),  # nothing for the first 15 %
                       lambda t: t if t < 0.5 else 0.5 + (t - 0.5) / 1.5):  # 1.5 times slower
            stages = find_stages(Q, _series(course, frames))
            assert stages.suggested >= 2 and not stages_summary(stages).startswith("One stage")
        assert find_stages(Q, _second_process(frames)).suggested >= 2


def test_the_steady_test_and_the_levelling_off():
    t = np.arange(12.0)
    rng = np.random.default_rng(1)
    assert not changes_course(t, 3.0 + 0.5 * t + rng.normal(0, 0.05, t.size))
    assert changes_course(t, np.where(t >= 6, 2.0, 0.0) + rng.normal(0, 0.05, t.size))
    assert changes_course(t, np.maximum(0.0, t - 6.0))
    assert not changes_course(t, rng.normal(0, 1.0, t.size))  # noise alone is no change of course
    assert changes_course(t[:5], t[:5])  # too few frames to call it steady
    assert not changes_course(t, np.zeros(12)) and not changes_course(t, np.ones(12))  # a flat trace keeps its course
    assert changes_course(t, np.where(t >= 6, 1.0, 0.0), TRACE_GAP)  # a step at mid-series, even on one trace
    gaps = np.r_[0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 13, 14.0]  # frames left out as odd: a straight trend stays straight
    assert not changes_course(gaps, 1.0 + 0.3 * gaps + rng.normal(0, 0.02, gaps.size))
    assert changes_course(gaps, np.minimum(gaps, 7.0) + rng.normal(0, 0.02, gaps.size))
    rows = np.arange(20)
    assert levelled(1 - np.exp(-rows / 3.0), rows) and not levelled(rows * 1.0, rows)
    half, ninety = progress(rows * 1.0, rows)  # a ramp of 20 frames: half way at frame 10, no 90 % frame
    assert half in (9, 10) and ninety is None
    ramp = np.r_[np.arange(12.0), np.full(8, 11.0)]
    assert progress(ramp, rows)[1] is not None


def _weak_peak(course, frames: int = 12, noise: float = 0.05, seed: int = 3) -> np.ndarray:
    """The four strong peaks fade by 20 % linearly; the weak one grows up to 5× along ``course``."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(frames):
        t = k / (frames - 1)
        intensity = BASE * (1 + 4.0 * course(t) * _peak(GROWING, 0.008) - 0.2 * t * sum(_peak(q0) for q0 in FADING))
        rows.append(intensity + rng.normal(0, 1, Q.size) * np.sqrt(intensity) * noise)
    return np.array(rows)


def test_a_weak_peak_that_changes_course_beside_strong_steady_ones_keeps_its_boundary():
    """A weak new phase that starts late, steps or speeds up beside strong peaks fading steadily is seen: in
    intensities relative to the frame's mean, its 5-fold growth weighs as much in the common course as their fading."""
    for frames in (12, 30):
        assert find_stages(Q, _weak_peak(lambda t: t, frames)).suggested == 1
        for course in (lambda t: max(0.0, (t - 0.25) / 0.75), lambda t: float(t >= 0.5),
                       lambda t: t if t < 0.5 else 0.5 + 2.0 * (t - 0.5)):
            assert find_stages(Q, _weak_peak(course, frames)).suggested >= 2

"""Stages and odd frames of a series of curves (``shared/series_stages``), on series with a known truth."""

from __future__ import annotations

import time

import numpy as np
import pytest

from src.gimap.shared.series_stages import comparable, find_stages, odd_frames, progress

Q = np.linspace(0.1, 3.0, 400)


def _peak(centre: float, width: float = 0.04) -> np.ndarray:
    return np.exp(-0.5 * ((Q - centre) / width) ** 2)


def _series(rows: int = 120, seed: int = 3, kinks=(40, 80)) -> np.ndarray:
    """In log I (what is compared): a peak at 1.0 grows fast until the first kink, then slowly; a peak at
    2.0 grows from the second kink on."""
    t = np.arange(rows, dtype=float)
    first, second = kinks
    growth_a = np.where(t < first, t / first, 1.0 + (t - first) / (10.0 * first))
    growth_b = np.where(t < second, 0.0, (t - second) / first)
    log = np.log10(50.0 * Q ** -2)[None, :] + growth_a[:, None] * _peak(1.0) + growth_b[:, None] * _peak(2.0)
    return 10 ** log * (1.0 + 0.01 * np.random.default_rng(seed).normal(size=log.shape))


def test_the_stages_are_where_the_change_turns_and_say_what_grows() -> None:
    stages = find_stages(Q, _series())
    assert stages.suggested == 3 and stages.count == 3
    first, second = stages.boundaries[3]
    assert abs(first - 40) <= 3 and abs(second - 80) <= 3
    assert stages.unexplained[3] < 0.05 < stages.unexplained[2]
    change = stages.stage_changes()[1]  # stage 2 → 3: the new peak
    assert change.stage == 3 and abs(change.rises[0][0] - 2.0) < 0.05 and change.rises[0][1] > 50
    assert "Stage 2 → 3" in change.text()
    assert [stages.stage_of(row) for row in (0, 39, 45, 79, 85, 119)] == [1, 1, 2, 2, 3, 3]
    assert stages.ranges() == [(0, first - 1), (first, second - 1), (second, 119)]
    representatives = stages.stage_representatives()
    assert len(representatives) == 3 and all(a <= r <= b for r, (a, b) in zip(representatives, stages.ranges()))
    two = stages.with_count(2)
    assert two.count == 2 and len(two.edges) == 3 and stages.count == 3  # a copy, the original unchanged
    with pytest.raises(ValueError):
        stages.with_count(42)


def test_odd_frames_are_found_first_and_a_narrow_difference_is_the_detector() -> None:
    image = _series()
    image[25, 300:303] *= 30.0  # a hot spot for one frame: three bins
    image[100] *= np.exp(-Q)  # a frame whose whole curve is different
    stages = find_stages(Q, image)
    odd = {frame.row: frame for frame in stages.odd}
    assert set(odd) == {25, 100}
    assert odd[25].narrow and "detector" in odd[25].reason and abs(odd[25].q - Q[301]) < 0.02
    assert not odd[100].narrow and "before and after" in odd[100].reason
    assert stages.suggested == 3  # the odd frames make no stage of their own
    assert stages.stage_of(100) == 3 and 100 not in stages.stage_representatives()


def test_an_overall_intensity_change_is_not_a_new_structure() -> None:
    t = np.arange(60, dtype=float)
    shape = 50.0 * Q ** -2 + 300.0 * _peak(1.2)
    image = (1.0 + t / 6.0)[:, None] * shape[None, :]
    image *= 1.0 + 0.01 * np.random.default_rng(1).normal(size=image.shape)
    stages = find_stages(Q, image)
    assert stages.suggested == 1 and not stages.odd
    tenfold = np.log10(1.0 + 59 / 6.0)  # ×10.8 over the series: kept as the level, not as stages
    assert stages.level[-1] - stages.level[0] == pytest.approx(tenfold, abs=0.02)
    assert stages.half_row is None  # no change of shape: nothing to be half done
    with_level = comparable(Q, image, shape_only=False)
    assert with_level.x.mean(axis=1)[-1] - with_level.x.mean(axis=1)[0] == pytest.approx(tenfold, abs=0.02)


def test_the_q_range_and_missing_data_decide_the_bins_compared() -> None:
    image = _series()
    image[:, :20] = np.nan  # no frame has data at the lowest q
    image[::2, 390:] = np.nan  # half of the frames lack the highest q
    data = comparable(Q, image)
    assert data.q.min() >= Q[20] and data.q.max() < Q[390]
    narrow = comparable(Q, image, q_range=(1.5, 0.5))
    assert narrow.q.min() >= 0.5 and narrow.q.max() <= 1.5
    with pytest.raises(ValueError, match="q range"):
        comparable(Q, image, q_range=(3.5, 4.0))
    with pytest.raises(ValueError, match="three frames"):
        find_stages(Q, image[:2])
    assert odd_frames(comparable(Q, image[:3])) == ()


def test_progress_finds_half_and_ninety_percent_of_a_saturating_change() -> None:
    t = np.arange(400, dtype=float)
    values = 1.0 - np.exp(-t / 60.0)
    half, ninety = progress(values, t.astype(int))
    assert abs(half - 60.0 * np.log(2)) <= 3 and abs(ninety - 60.0 * np.log(10)) <= 5  # start: first 5 frames
    assert progress(np.ones(20), np.arange(20)) == (None, None)


def test_a_long_series_is_cut_quickly() -> None:
    image = _series(3200, seed=5, kinks=(1000, 2400))
    tick = time.perf_counter()
    stages = find_stages(Q, image)
    assert time.perf_counter() - tick < 20
    assert stages.suggested == 3
    assert abs(stages.boundaries[3][0] - 1000) <= 20 and abs(stages.boundaries[3][1] - 2400) <= 20


def test_single_precision_map_does_not_report_roundoff_as_an_odd_frame():
    from types import SimpleNamespace
    from src.gimap.features.compare.application.use_cases import CompareService
    from src.gimap.features.compare.domain.comparison import compare

    y, x = np.indices((5, 320))
    q = np.arange(320) * 0.001
    band = 14 + 170 * np.exp(-0.5 * ((y - 2) / 5) ** 2) * (
        1 + 2 * np.exp(-0.5 * ((np.abs(x - 159.75) - 52) / 10) ** 2))
    image = np.outer([1, 2, 3, 7, 5, 4], np.rint(band).mean(axis=0)).astype(np.float32)
    original = image.copy()
    assert not find_stages(q, image).odd
    frame_map = SimpleNamespace(x=q, image=image, labels=tuple(map(str, range(6))), x_label="q")
    transferred = CompareService.series_from_map(frame_map, "run")
    assert not compare([transferred]).results[0].odd
    assert np.array_equal(image, original)
    image[2, 70:73] *= 1.00001
    assert [o.row for o in find_stages(q, image).odd] == [2]
    assert np.array_equal(transferred.image, original)


@pytest.mark.parametrize("wide", [False, True])
def test_double_precision_differences_are_not_limited_by_map_roundoff(wide):
    image = np.ones((8, 320), dtype=float)
    image[3, :160 if wide else 3] += 1.e-8
    q = np.arange(image.shape[1])
    assert [o.row for o in odd_frames(comparable(q, image))] == [3]
    assert not odd_frames(comparable(q, image.astype(np.float32)))


def test_a_stage_gives_its_span_on_a_frame_axis_of_seconds_or_of_a_logged_quantity() -> None:
    """The frame axis in seconds: each stage says its frames and its seconds (the map and the timeline are drawn in
    seconds; frames alone had to be converted by hand); a logged quantity likewise; the frame number alone else."""
    from types import SimpleNamespace

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.presentation.bindings.series_stages import SeriesStagesMixin, axis_span

    stages = SimpleNamespace(stage_representatives=lambda: [2, 7], ranges=lambda: [(0, 4), (5, 9)],
                             stage_changes=lambda: [], half_row=None, count=2, ninety_row=None,
                             q=np.linspace(0.01, 0.06, 50), odd=[])
    series = SimpleNamespace(x_label="qy (Å⁻¹)", labels=[f"f{n}" for n in range(10)], peak_path=lambda: None)
    times = np.arange(10) * 1.5
    text = SeriesStagesMixin._stages_text(None, series, stages, along=(times, "time (s)"))
    assert "Stage 1: frames 1–5 (time 0–6 s; typical: frame 3)" in text
    assert "Stage 2: frames 6–10 (time 7.5–13.5 s; typical: frame 8)" in text
    plain = SeriesStagesMixin._stages_text(None, series, stages)
    assert "Stage 1: frames 1–5 (typical: frame 3)" in plain
    logged = np.array([20.0, 21.0, np.nan, 23.0, 24.0, np.nan, np.nan, np.nan, np.nan, np.nan])
    assert axis_span((logged, "T (°C)"), 0, 4) == "T 20–24 °C" and axis_span((logged, "T (°C)"), 5, 9) == ""
    assert axis_span((np.array([1000.1, 1000.2]), "time (s)"), 0, 1) == "time 1000 s"  # (rounded alike: one)
    apply_language("zh")
    try:
        assert axis_span((times, "time (s)"), 0, 4) == "时间 0–6 s"
        text = SeriesStagesMixin._stages_text(None, series, stages, along=(times, "time (s)"))
        assert "阶段 1：帧 1–5（时间 0–6 s；典型：帧 3）" in text
    finally:
        apply_language("en")

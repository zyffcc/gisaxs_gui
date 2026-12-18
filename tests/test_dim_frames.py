"""Frames with nearly no intensity — a beam lost, a shutter closed — are odd frames, whatever their shape; a sample
that grows from nothing, or frames of a shorter exposure, are not."""

from __future__ import annotations

import numpy as np

from src.gimap.shared.series_stages import dim_frames, find_stages

Q = np.linspace(0.01, 0.2, 120)


def _run(levels, seed: int = 3) -> np.ndarray:
    shape = 1e3 * np.exp(-Q / 0.04) + 50.0 * np.exp(-0.5 * ((Q - 0.1) / 0.006) ** 2) + 5.0
    rng = np.random.default_rng(seed)
    return np.array([level * shape * (1.0 + 0.02 * rng.standard_normal(Q.size)) for level in levels])


def test_a_run_of_frames_without_beam_is_odd_and_says_why() -> None:
    levels = np.ones(40)
    levels[[10, 11, 12]] = 0.004
    stages = find_stages(Q, _run(levels))
    dim = [frame for frame in stages.odd if frame.dim is not None]
    assert [frame.row for frame in dim] == [10, 11, 12]
    assert dim[0].reason == "0.4 % of the series' median intensity: probably no beam (shutter closed or beam lost)"


def test_a_closed_shutter_at_the_start_is_found_with_one_side() -> None:
    levels = np.ones(30)
    levels[:3] = 0.001
    assert [frame.row for frame in dim_frames(_run(levels))] == [0, 1, 2]


def test_a_sample_that_grows_from_nothing_is_not_taken_for_a_lost_beam() -> None:
    levels = 0.01 * 1.15 ** np.arange(40)  # (from 1 % to over 2 × the end of a step of 15 % per frame)
    assert dim_frames(_run(levels)) == ()


def test_a_shorter_exposure_is_compared_per_second() -> None:
    exposures = np.r_[np.full(15, 0.01), np.ones(25)]
    image = _run(exposures)  # (counts grow with the exposure: the same sample)
    assert [frame.row for frame in dim_frames(image)] == list(range(15))  # (per frame: dark …)
    assert dim_frames(image, 1.0 / exposures) == ()  # (… per second: as bright as the rest)


def test_a_map_with_its_background_taken_off_is_not_tested() -> None:
    image = _run(np.ones(20)) - 1e4
    assert dim_frames(image) == ()


def test_the_series_map_divides_by_the_exposure_only_when_the_map_does_not() -> None:
    from src.gimap.features.analyze.application.series_stages import exposure_scale
    from src.gimap.features.analyze.domain.series_map import RowFacts, SeriesMap

    facts = tuple(RowFacts(number=row + 1, exposure_s=0.1 if row < 3 else 1.0) for row in range(6))
    series = SeriesMap(Q, _run(np.ones(6)), tuple(map(str, range(6))), "q (Å⁻¹)", "radial", facts=facts,
                       built_with={"settings": {"corrections": {"normalisation": {"exposure": "off"}}}})
    assert np.allclose(exposure_scale(series), [10, 10, 10, 1, 1, 1])
    series.built_with["settings"]["corrections"]["normalisation"]["exposure"] = "header"
    assert exposure_scale(series) is None


def test_the_reason_is_said_in_the_interface_language() -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.app.presentation.stage_text import odd_reason

    frame = dim_frames(_run(np.r_[np.ones(10), [0.004], np.ones(10)]))[0]
    apply_language("zh", [])
    try:
        assert odd_reason(frame) == "只有整个序列强度中位数的 0.4 %：很可能没有光束（快门关闭或束流中断）"
    finally:
        apply_language("en", [])


def test_compare_leaves_frames_without_beam_out_of_the_end_state() -> None:
    from src.gimap.features.compare.domain.comparison import compare
    from tests.test_compare import _run, _series

    dark = _run(60, seed=1)
    dark[-3:] = 0.05 * (1.0 + 0.3 * np.random.default_rng(5).standard_normal(dark[-3:].shape))  # (shutter closed:
    # dark counts and noise, no curve)
    comparison = compare([_series("A", dark), _series("B", _run(60, seed=2))])
    odd = {frame.row: frame for frame in comparison.results[0].odd}
    assert {57, 58, 59} <= set(odd) and all(odd[row].dim is not None for row in (57, 58, 59))
    assert max(comparison.results[0].end_frame_numbers) <= 57


def test_a_partly_blocked_beam_and_a_frame_half_lit_as_the_shutter_closes_are_found() -> None:
    levels = np.ones(40)
    levels[[8, 9]], levels[[7, 10]] = 0.03, 0.2  # (a beam partly blocked: 3 % beside 20 %)
    levels[25:29] = [0.04, 0.001, 0.001, 0.001]  # (the shutter closes during frame 26: stray counts after it)
    levels[24] = 0.3
    rows = [frame.row for frame in dim_frames(_run(levels))]
    assert rows == [8, 9, 25, 26, 27, 28]


def test_a_frame_of_unknown_exposure_among_different_ones_is_not_tested() -> None:
    from src.gimap.features.analyze.application.series_stages import exposure_scale
    from src.gimap.features.analyze.domain.series_map import RowFacts, SeriesMap

    exposures = [0.01] * 3 + [None] + [1.0] * 16
    facts = tuple(RowFacts(number=row + 1, exposure_s=value) for row, value in enumerate(exposures))
    image = _run(np.r_[np.full(3, 0.01), [0.01], np.ones(16)])
    series = SeriesMap(Q, image, tuple(map(str, range(20))), "q (Å⁻¹)", "radial", facts=facts,
                       built_with={"settings": {"corrections": {"normalisation": {"exposure": "off"}}}})
    scale = exposure_scale(series)
    assert np.isnan(scale[3]) and np.allclose(scale[:3], 100.0)
    assert dim_frames(image, scale) == ()


def test_compare_does_not_call_a_dimmer_copy_of_the_curve_a_lost_beam() -> None:
    from src.gimap.features.compare.domain.comparison import compare
    from tests.test_compare import _run, _series

    weaker = _run(60, seed=1)
    weaker[30:33] *= 0.01  # (an attenuator, or a shorter exposure: the same curve, dimmer)
    comparison = compare([_series("A", weaker), _series("B", _run(60, seed=2))])
    assert not any(frame.dim is not None for frame in comparison.results[0].odd)


def test_a_blank_frame_keeps_its_own_reason() -> None:
    levels = np.ones(20)
    image = _run(levels)
    image[7] = 0.0  # (a missing file)
    assert all(frame.row != 7 for frame in dim_frames(image))

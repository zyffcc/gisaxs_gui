"""Which other solutions of the reported composition the automatic analysis compares with the reported one
(``gisaxs_choice.compare_same_model``): every one the curve does not strongly reject, by the BIC at its own optimum
or by its weight relative to the reported solution's, not by an absolute weight. Invented solutions."""

from __future__ import annotations

import math

from src.gimap.features.assistant.application.gisaxs_choice import (
    SAME_MODEL_DELTA_BIC, SAME_MODEL_RATIO, compare_same_model, undecided_values,
)


def _solution(radius: float, weight, bic=None, *, model="cylinder + sphere (S)", key="bic_weight") -> dict:
    row = {"model": model, "components": [{"R": 5.0}, {"R": radius}],
           "intervals": {"R_1": {"low68": 4.9, "high68": 5.1},
                         "R_2": {"low68": 0.95 * radius, "high68": 1.05 * radius}}}
    if weight is not None:
        row[key] = weight
    if bic is not None:
        row["diagnostics"] = {"mode_bic": bic}
    return row


def test_the_threshold_is_delta_bic_six() -> None:
    assert SAME_MODEL_DELTA_BIC == 6.0 and math.isclose(SAME_MODEL_RATIO, math.exp(-3.0))


def test_a_second_mode_with_a_small_weight_but_a_close_bic_is_compared() -> None:
    """Two modes 4.3 apart in BIC (weights 0.49 and 0.06): the curve does not decide R (2)."""
    reported, other = _solution(9.1, 0.49, 530.6), _solution(29.7, 0.06, 534.9)
    overlap, differences = compare_same_model([reported, other], reported)
    assert overlap == 1 and [name for name, *_ in differences] == ["R (2)"]
    assert undecided_values([reported, other], reported) == {("R", 2): [29.7]}


def test_a_mode_with_a_lower_bic_is_compared_whatever_its_share() -> None:
    """A posterior share can starve a mode that fits better (few effective samples)."""
    reported, other = _solution(30.0, 0.87, 534.9, key="probability"), _solution(6.5, 0.01, 530.6, key="probability")
    assert undecided_values([reported, other], reported) == {("R", 2): [6.5]}


def test_a_share_above_the_ratio_is_compared_unless_its_bic_is_far_worse() -> None:
    reported = _solution(9.0, 0.5, 500.0)
    near = _solution(20.0, 0.04, None)  # ratio 0.08, no BIC recorded
    poor = _solution(40.0, 0.04, 512.0)  # ratio 0.08, BIC 12 above
    small = _solution(60.0, 0.02, None)  # ratio 0.04
    assert undecided_values([reported, near, poor, small], reported) == {("R", 2): [20.0]}


def test_overlapping_intervals_are_one_mode_found_twice() -> None:
    reported, again = _solution(9.0, 0.5, 500.0), _solution(9.2, 0.3, 501.0)
    assert compare_same_model([reported, again], reported) == (2, [])
    assert undecided_values([reported, again], reported) == {}


def test_another_model_is_not_compared_here() -> None:
    reported, other = _solution(9.0, 0.5, 500.0), _solution(30.0, 0.5, 500.0, model="sphere (S)")
    assert compare_same_model([reported, other], reported) == (1, [])


def test_a_record_without_weights_keeps_the_absolute_weight() -> None:
    reported = _solution(9.0, None)
    assert compare_same_model([reported, _solution(30.0, None)], reported) == (1, [])

"""The row of a radius the curve does not determine says how to settle it: with no particle shape given, choose the
shape you know and run again. The distance of those particles stays not determined even when the fits whose radii
differ agree on it (on the public GALAXI frame such a D stayed near one value far from the reference). Invented
solutions."""

from __future__ import annotations

from src.gimap.features.assistant.presentation.guided_glance import SHAPE_NEXT, gisaxs_rows


def _row(weight, r, d):
    return {"model": "sphere (S)", "probability": weight, "converged": True, "chi2": 1.1,
            "components": [{"type": "sphere", "R": r, "D": d}], "least_squares_values": {"R_1": r, "D_1": d},
            "intervals": {"R_1": {"low68": r - 0.1, "high68": r + 0.1}, "D_1": {"low68": d - 0.1, "high68": d + 0.1}}}


def _glance(solutions, **fit):
    return {row.name: row for row in gisaxs_rows({"gisaxs": {"fit": {"solutions": solutions, **fit}}})}


def test_an_open_radius_says_to_give_the_shape_and_its_distance_stays_not_determined():
    # Invented: two modes of one model whose radii differ (4 and 6 nm) and whose D (10.8, 10.7 nm) overlap.
    solutions = [_row(0.6, 4.0, 10.8), _row(0.35, 6.0, 10.7)]
    rows = _glance(solutions)
    assert rows["R"].value.startswith("not determined") and rows["R"].value.endswith(SHAPE_NEXT)
    assert rows["D"].value.startswith("not determined: it needs R, which is not determined")
    assert SHAPE_NEXT not in rows["D"].value  # (said once, on the radius's row)
    assert SHAPE_NEXT not in _glance(solutions, shape="sphere")["R"].value  # the shape was given: Fitting is next
    assert SHAPE_NEXT not in _glance([_row(1.0, 4.0, 10.8)])["R"].value  # a determined radius needs nothing

"""The stage sentences of a map of I(χ) do not speak of q, and the compared range carries its axis and unit: “the
shape of log I over -86.5–86.5” read as a number without a quantity."""
from __future__ import annotations

from src.gimap.app.presentation.stage_text import STEADY_DETAIL, curve_span


def test_the_compared_range_has_its_axis_and_unit() -> None:
    assert curve_span("χ (°)", -86.5, 86.5) == "χ = −86.5 to 86.5°"
    assert curve_span("q (Å⁻¹)", 0.1, 2.0) == "q = 0.1 to 2 Å⁻¹"
    assert curve_span("frame", 1, 12) == "frame = 1 to 12"


def test_the_steady_detail_does_not_name_q() -> None:
    assert " q " not in STEADY_DETAIL and "where they vary most" in STEADY_DETAIL

"""A long y label of a trend panel is wrapped, so that a short panel does not cut it off at both ends."""
from __future__ import annotations

from src.gimap.features.analyze.infrastructure.adapters.figures import panel_label


def test_a_long_label_is_wrapped_after_its_comma_or_at_a_space_and_a_short_one_is_kept() -> None:
    assert panel_label("≈ 2π/q* (nm), no error") == "≈ 2π/q* (nm),\nno error"
    assert panel_label("Lateral coherence length (nm)") == "Lateral coherence\nlength (nm)"
    assert panel_label("Yoneda αf (°)") == "Yoneda αf (°)"
    assert panel_label("abcdefghijklmnopqrstuvwxyz") == "abcdefghijklmnopqrstuvwxyz"  # (no place to wrap)

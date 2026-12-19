"""Curves shifted apart for display, so that several on one plot do not overlap (Analyze's pinned frames, Compare's
curves): a factor of 10 between neighbours on a log intensity axis, a step on a linear one. Only the drawing moves;
copied and saved data keep the measured values."""

from __future__ import annotations

import numpy as np

from src.gimap.shared.numbers import format_number

LOG_FACTOR = 10.0
"""The factor between neighbouring curves offset on a log intensity axis (decades read off the grid)."""
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def offset_curves(curves: list, *, log: bool) -> list[tuple[np.ndarray, str]]:
    """``curves`` (intensities, from the bottom up) shifted apart, each with the words its name gets: × 10ᵏ on a log
    axis; on a linear one + k × the largest span of a curve, so that none overlaps the next."""
    if log:
        return [(np.asarray(y, dtype=float) * LOG_FACTOR ** k, f" (× {_power(k)})" if k else "")
                for k, y in enumerate(curves)]
    spans = [float(np.nanmax(y) - np.nanmin(y)) for y in curves if np.isfinite(y).any()]
    step = max(spans, default=0.0)
    return [(np.asarray(y, dtype=float) + k * step, f" (+ {format_number(k * step)})" if k and step else "")
            for k, y in enumerate(curves)]


def _power(k: int) -> str:
    """10ᵏ as a legend says it: 10 and 100 in full, 10³ and above as a power."""
    return f"{LOG_FACTOR ** k:g}" if k < 3 else "10" + str(k).translate(_SUPERSCRIPT)


__all__ = ["LOG_FACTOR", "offset_curves"]

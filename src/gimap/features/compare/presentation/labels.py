"""Short series names, difference precision and frame ranges in Compare."""
from __future__ import annotations

import re
from typing import Sequence

_COPY = re.compile(r"(.*?)( \(\d+\))?", re.DOTALL)
"""A name and the “ (2)” that made it unique (a pasted line break is part of the name)."""


def display_names(names: Sequence[str]) -> list[str]:
    """Short names: each name split on ``_`` without the parts every name shares (“runA_012” from
    “abc_xy_runA_10s_5hz_012_00001”); a copy's “ (2)” is kept. The full names when a short one would be
    empty (one series) or two would be the same."""
    names = [str(name) for name in names]
    split = []
    for name in names:
        match = _COPY.fullmatch(name)
        base, copy = (match.group(1), match.group(2) or "") if match else (name, "")
        split.append((base.split("_"), copy))
    if not split:
        return []
    shared = set.intersection(*(set(parts) for parts, _copy in split))
    bases = ["_".join(part for part in parts if part not in shared) for parts, _copy in split]
    short = [base + copy for base, (_parts, copy) in zip(bases, split)]
    if not all(bases) or len(set(short)) < len(short):
        return names
    return short


def difference_text(value: float) -> str:
    """Use the table export precision for sub-percent differences."""
    if value < .001:
        return "<0.001"
    if value < 1:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.0f}"


def _same_text(low: float, high: float) -> bool:
    return difference_text(low) == difference_text(high)


def _frame_ranges(numbers):
    spans = []
    first = last = numbers[0]
    for n in numbers[1:]:
        if n != last + 1:
            spans.append(str(first) if first == last else f"{first}–{last}")
            first = n
        last = n
    spans.append(str(first) if first == last else f"{first}–{last}")
    return ", ".join(spans)

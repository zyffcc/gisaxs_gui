"""The largest step of a series: did it change suddenly between two frames, or gradually (Physics and Methods 11.8)?

The step from one kept frame to the next is measured in the space of the main components (all of them, not the first
alone: a jump may lie along the second). It is called sudden only when it stands out three ways: from the noise (the
step that noise alone makes, from second differences, where a steady drift cancels), from the series' usual step (a
fast but even drift is not a step), and from the series' overall change (the larger of start → end and its widest
excursion, so that a series that comes back to where it began is not divided by almost nothing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

NOISE_STEPS = 5.0
"""A sudden step is more than this many times the step that noise alone makes (safe over 40–200 frames) …"""
USUAL_STEPS = 4.0
"""… at least this many times the median step …"""
OVERALL_SHARE = 0.30
"""… and at least this share of the series' overall change."""
FEWEST = 6
"""Fewest kept frames for a largest step."""


@dataclass(frozen=True)
class Step:
    before: int
    """Row (from 0) of the last kept frame before the step."""
    after: int
    """Row of the first kept frame after it (``after − before > 1``: odd frames between them were left out)."""
    share: float
    """The step over the overall change (may exceed 1 when the frames on either side are noisy)."""
    sudden: bool
    noise_ratio: float
    """The step over the step noise alone makes (``inf`` for noise-free data)."""
    usual_ratio: float
    """The step over the median step (``inf`` when most frames do not move)."""

    @property
    def percent(self) -> float:
        """The share in percent, at most 100."""
        return 100.0 * min(self.share, 1.0)


def largest_step(scores, rows, *, start, end) -> Optional[Step]:
    """``scores``: ``(kept frames, k)`` component scores in frame order; ``rows``: their rows in the series;
    ``start``, ``end``: the mean scores of the start and end states. ``None`` below ``FEWEST`` frames or when the
    series does not change at all."""
    scores = np.asarray(scores, dtype=float)
    rows = np.asarray(rows, dtype=int)
    n = scores.shape[0]
    if n < FEWEST:
        return None
    steps = np.linalg.norm(np.diff(scores, axis=0), axis=1)
    second = np.linalg.norm(scores[2:] - 2.0 * scores[1:-1] + scores[:-2], axis=1)
    noise = float(np.median(second)) / math.sqrt(3.0)  # pure noise: |second difference| = √3 × |step|
    smooth = np.array([np.median(scores[max(0, i - 2):i + 3], axis=0) for i in range(n)])
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    net = float(np.linalg.norm(end - start))
    span = max(float(np.max(np.linalg.norm(smooth - start, axis=1))), float(np.max(np.linalg.norm(smooth - end, axis=1))))
    overall = max(net, span)
    at = int(np.argmax(steps))
    size = float(steps[at])
    if overall <= 0.0 or size <= 0.0:
        return None
    usual = float(np.median(steps))
    noise_ratio = size / noise if noise > 0.0 else math.inf
    usual_ratio = size / usual if usual > 0.0 else math.inf
    share = size / overall
    sudden = noise_ratio > NOISE_STEPS and usual_ratio >= USUAL_STEPS and share >= OVERALL_SHARE
    return Step(before=int(rows[at]), after=int(rows[at + 1]), share=share, sudden=sudden, noise_ratio=noise_ratio,
                usual_ratio=usual_ratio)


__all__ = ["FEWEST", "NOISE_STEPS", "OVERALL_SHARE", "USUAL_STEPS", "Step", "largest_step"]

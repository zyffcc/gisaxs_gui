"""Stages and odd frames of a series of curves, shared by Analyze (Series), Fitting (In-situ series)
and Compare: pure NumPy, no Qt. See ``comparable.py`` and ``stages.py``."""

from .comparable import (
    COVERAGE, Comparable, Components, OddFrame, comparable, dim_frames, odd_frames, principal, with_dim,
)
from .stages import GAIN, MOST, SHORTEST, SeriesStages, StageChange, choose, find_stages, oriented, progress, segment
from .steps import Step, largest_step

__all__ = [
    "COVERAGE", "GAIN", "MOST", "SHORTEST", "Comparable", "Components", "OddFrame", "SeriesStages", "StageChange", "Step",
    "choose", "comparable", "dim_frames", "find_stages", "largest_step", "odd_frames", "oriented", "principal",
    "progress", "segment", "with_dim",
]
